"""set_climate_mode: switch a thermostat's operating mode or preset.

Home Assistant's MCP server offers HassClimateSetTemperature but nothing
that changes the HVAC mode, so "put the heating back to auto" had no tool
to land on. The model improvised: it set the temperature to 0 (refused by
HA's range check), then "turned on" the thermostat, which was already
heating, and confirmed a switch to auto that never happened (2026-10-29).
"""

from __future__ import annotations

import asyncio
import logging
import re

from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er

from .formatting import _s, not_done, unknown_area
from .lights import _SWEEP_ALL_KEYWORDS, _USER_SAID_ALL_RE

_LOGGER = logging.getLogger(__name__)

# HA's HVACMode values, which is what climate.set_hvac_mode accepts.
_HVAC_MODES = ("off", "heat", "cool", "heat_cool", "auto", "dry", "fan_only")

# What people say for a mode, in the languages the plugin speaks. "auto" is
# the thermostat following its own schedule; "manual" is the fixed-target
# mode, which HA calls heat on a heating-only thermostat.
_MODE_ALIASES = {
    "automatic": "auto", "schedule": "auto", "program": "auto",
    "automatik": "auto", "zeitplan": "auto", "programm": "auto",
    "heating": "heat", "manual": "heat", "heizen": "heat", "manuell": "heat",
    "cooling": "cool", "kühlen": "cool",
    "aus": "off",
}


def _hvac_mode(mode: str) -> str | None:
    """The HVACMode or preset a spoken mode word means, or None."""
    m = mode.strip().lower().replace("-", "_").replace(" ", "_")
    m = _MODE_ALIASES.get(m, m)
    if m in _HVAC_MODES:
        return m
    return next((p for p, names in _PRESET_NAMES.items() if m in names), None)


# Presets that mean "follow the schedule", for thermostats that keep their
# schedule in a preset instead of an "auto" HVAC mode (Netatmo calls it
# "schedule"). Checked in this order before falling back to "none".
_SCHEDULE_PRESETS = ("schedule", "program", "programm", "zeitplan", "auto", "automatic")


def _schedule_preset(presets: list[str]) -> str | None:
    """The preset that hands a thermostat back to its schedule, or None.

    A thermostat without an "auto" HVAC mode may still follow a schedule:
    RoomMind's room thermostats offer only off and heat, and their preset
    "none" ends a manual target so the schedule applies again. Asked for
    "back to the schedule", the plugin said there was no schedule mode
    (2026-12-15).
    """
    by_lower = {p.lower(): p for p in presets}
    for name in _SCHEDULE_PRESETS:
        if name in by_lower:
            return by_lower[name]
    return by_lower.get("none")


# The warm and the saving setting most room thermostats keep as presets, by the
# names integrations give them.
_PRESET_NAMES = {
    "comfort": ("comfort", "komfort", "confort", "conforto"),
    "eco": ("eco", "öko", "economy", "energy saving", "energy_saving"),
}
CLIMATE_PRESETS = tuple(_PRESET_NAMES)
_PRESET_SAID = {
    "comfort": re.compile(
        r"\b(?:[ck]omfort(?:[ -]?(?:mod(?:e|us)|temperatur|stand|betrieb))?|confort|conforto|"
        r"komfortow\w+)\b", re.IGNORECASE,
    ),
    "eco": re.compile(
        r"\b(?:eco|öko)(?:[ -]?(?:mod(?:e|us|o)|stand|betrieb))?\b|"
        r"\b(?:economy|energy[ -]sav\w+|(?:energie)?sparmodus)\b", re.IGNORECASE,
    ),
}
# "The rooms", "at home": the whole home without the word "all".
_WHOLE_HOME_RE = re.compile(
    r"\b(?:rooms|at home|räumen?|zu ?hause|daheim|pièces|toutes|todas|wszystkie|kamers|"
    r"(?:the|my|die|meine) (?:flat|apartment|house|home|wohnung))\b", re.IGNORECASE,
)


def preset_said(message: str) -> str | None:
    """"comfort" or "eco" when the user said exactly one of them."""
    said = [name for name, rx in _PRESET_SAID.items() if rx.search(message or "")]
    return said[0] if len(said) == 1 else None


def _is_idle(st) -> bool:
    """On, and not heating because the room has reached its target."""
    now, target = st.attributes.get("current_temperature"), st.attributes.get("temperature")
    return (
        _s(st.attributes.get("hvac_action")) == "idle"
        and isinstance(now, (int, float)) and isinstance(target, (int, float))
        and now >= target
    )


def _with_temperatures(eid: str, st) -> str:
    now, target = st.attributes.get("current_temperature"), st.attributes.get("temperature")
    return f"{eid} (now {now} degrees, target {target})"


class ClimateToolsMixin:
    """set_climate_mode."""

    async def _set_climate_mode(
        self,
        mode: str,
        name: str | None = None,
        area: str | None = None,
        exposed_only: bool = True,
        device_id: str | None = None,
        user_message: str = "",
        skip_text: str = "",
    ) -> str:
        """Set the mode or preset of one named thermostat, a room's, the home's
        only one, or all of them. ``skip_text`` is what the user said after
        "except": the rooms named there are left out of "all"."""
        hvac_mode = _hvac_mode(mode)
        # "Set the heating to comfort in all rooms" came as mode heat, which
        # the rooms were in already, and was confirmed (2026-12-28).
        if hvac_mode in (None, "heat") and (said := preset_said(user_message)):
            hvac_mode = said
        if hvac_mode is None:
            return (
                f"set_climate_mode: unknown mode {mode!r}. Use one of "
                f"{', '.join((*_HVAC_MODES, *CLIMATE_PRESETS))}."
            )
        if not name and not area:
            # The model leaves the room out although one was said, or "all".
            before_except = user_message[: len(user_message) - len(skip_text)]
            area = self._area_named_in_message(before_except)
            if not area and (
                _USER_SAID_ALL_RE.search(user_message) or _WHOLE_HOME_RE.search(user_message)
            ):
                area = "all"
        everywhere = not name and (area or "").strip().lower() in (*_SWEEP_ALL_KEYWORDS, "all rooms")

        hass = self._hass
        ent_reg = er.async_get(hass)
        dev_reg = dr.async_get(hass)
        area_reg = ar.async_get(hass)

        def _area_id(entry) -> str | None:
            if entry.area_id:
                return entry.area_id
            dev = dev_reg.async_get(entry.device_id) if entry.device_id else None
            return dev.area_id if dev else None

        climates = [
            entry for eid, entry in ent_reg.entities.items()
            if eid.startswith("climate.")
            and (not exposed_only or self._is_exposed(eid))
        ]
        if not climates:
            return not_done("No exposed thermostat in this home.")

        if everywhere:
            targets = climates
        elif name:
            needle = name.strip().lower()
            targets = []
            for entry in climates:
                st = hass.states.get(entry.entity_id)
                names = [
                    _s(st.attributes.get("friendly_name")) if st else "",
                    _s(getattr(entry, "name", None)),
                    _s(getattr(entry, "original_name", None)),
                    *(_s(a) for a in (getattr(entry, "aliases", None) or ()) if a),
                ]
                if needle == entry.entity_id.lower() or any(
                    n and needle in n.lower() for n in names
                ):
                    targets.append(entry)
            # With one thermostat in the home, "the heating" or "Heizung"
            # can only mean that one.
            if not targets and len(climates) == 1:
                targets = climates
            if not targets:
                return not_done(f"No exposed thermostat matches {name!r}. Try search_entities.")
        elif area:
            needle = area.strip().lower()
            target_area = next(
                (
                    a for a in area_reg.async_list_areas()
                    if _s(a.name).lower() == needle
                    or any(_s(al).lower() == needle for al in (a.aliases or ()))
                ),
                None,
            )
            if target_area is None:
                return unknown_area(area, area_reg)
            targets = [e for e in climates if _area_id(e) == target_area.id]
            # The model often passes the caller's room as the area; with
            # one thermostat in the home that is still the heating meant.
            if not targets and len(climates) == 1:
                targets = climates
            if not targets:
                return not_done(f"No exposed thermostat in {target_area.name}.")
        else:
            # "The heating" means the caller's room when it has a
            # thermostat, else the home's only one. Several thermostats
            # and none here: ask rather than switch them all.
            targets = []
            dev = dev_reg.async_get(device_id) if device_id else None
            here = dev.area_id if dev else None
            if here:
                targets = [e for e in climates if _area_id(e) == here]
            if not targets:
                if len(climates) > 1:
                    names = ", ".join(sorted(e.entity_id for e in climates))
                    return not_done(
                        f"Several thermostats ({names}). Ask the user which "
                        "one, then pass name or area."
                    )
                targets = climates

        if everywhere and skip_text:
            left_out = self._area_ids_named_in(skip_text)
            targets = [e for e in targets if _area_id(e) not in left_out]
            if not targets:
                return not_done("No thermostat is left when those rooms are left out.")

        ids = sorted(e.entity_id for e in targets)
        outcomes = await asyncio.gather(*(self._set_one_climate(eid, hvac_mode) for eid in ids))
        if len(ids) > 1:
            # An error from Home Assistant does not say which one it was.
            outcomes = [
                (kind, text if text.startswith(eid) else f"{eid}: {text}")
                for eid, (kind, text) in zip(ids, outcomes, strict=True)
            ]

        def _of(kind: str) -> list[str]:
            return [text for k, text in outcomes if k == kind]

        parts = []
        if changed := _of("changed"):
            parts.append(f"set {', '.join(changed)} to {hvac_mode}")
        if already := _of("already"):
            parts.append(f"{', '.join(already)} already {hvac_mode}")
        if scheduled := _of("scheduled"):
            parts.append(f"{', '.join(scheduled)} back on its schedule, the manual target is cleared")
        if scheduled_already := _of("scheduled_already"):
            parts.append(f"{', '.join(scheduled_already)} already follows its schedule")
        idle, failed = _of("idle"), _of("failed")
        if not parts:
            if idle:
                return self._on_but_idle(ids, idle, failed)
            return f"[set_climate_mode failed: {'; '.join(failed)}]"
        if idle:
            parts.append(f"{', '.join(idle)} on already but not heating, the room is warm enough for its target")
        if failed:
            parts.append(f"NOT changed: {'; '.join(failed)}")
        out = "OK — " + "; ".join(parts)
        _LOGGER.debug("set_climate_mode -> %s", out)
        return out

    async def _set_one_climate(self, eid: str, wanted: str) -> tuple[str, str]:
        """Set one thermostat; what came of it, and the words for it."""
        st = self._hass.states.get(eid)
        if st is None or st.state in ("unavailable", "unknown"):
            return "failed", f"{eid} is unavailable"
        modes = [_s(m) for m in st.attributes.get("hvac_modes") or ()]
        presets = [_s(p) for p in st.attributes.get("preset_modes") or ()]
        preset_now = _s(st.attributes.get("preset_mode"))

        async def _call(service: str, data: dict[str, str]) -> str | None:
            try:
                await self._hass.services.async_call(
                    "climate", service, data, target={"entity_id": eid}, blocking=True,
                )
            except Exception as exc:  # noqa: BLE001
                _LOGGER.exception("AI Plugin set_climate_mode failed for %s", eid)
                return _s(exc) or type(exc).__name__
            return None

        if wanted in _PRESET_NAMES:
            preset = next((p for p in presets if p.strip().lower() in _PRESET_NAMES[wanted]), None)
            if preset is None:
                has = f"it has {', '.join(presets)}" if presets else "it has no presets"
                return "failed", f"{eid} has no {wanted!r} setting; {has}"
            if st.state == "off":
                # A preset does not switch a thermostat on.
                on = next((m for m in ("heat", "heat_cool", "auto") if m in modes), None)
                if on and (error := await _call("set_hvac_mode", {"hvac_mode": on})):
                    return "failed", error
            elif preset_now == preset:
                return "already", eid
            if error := await _call("set_preset_mode", {"preset_mode": preset}):
                return "failed", error
            return "changed", eid
        if modes and wanted == "auto" and "auto" not in modes:
            preset = _schedule_preset(presets)
            if preset is not None:
                if preset_now == preset:
                    return "scheduled_already", eid
                if error := await _call("set_preset_mode", {"preset_mode": preset}):
                    return "failed", error
                return "scheduled", eid
        if modes and wanted not in modes:
            return "failed", f"{eid} has no {wanted!r} mode; it supports {', '.join(modes)}"
        if st.state == wanted:
            if wanted == "heat" and _is_idle(st):
                return "idle", _with_temperatures(eid, st)
            return "already", eid
        if error := await _call("set_hvac_mode", {"hvac_mode": wanted}):
            return "failed", error
        return "changed", f"{eid} (was {st.state})"

    def _on_but_idle(
        self, entity_ids: list[str], described: list[str], failed: list[str] | None = None
    ) -> str:
        """The answer when "turn the heating on" changes nothing: it is on, and
        does not heat because the rooms are as warm as they are set to be.

        It used to be "OK — already heat", which became "I have set the heating
        to heat in all rooms" while the flat stayed cold (2026-12-28).
        """
        comfort = any(
            _s(p).strip().lower() in _PRESET_NAMES["comfort"]
            for eid in entity_ids
            if (st := self._hass.states.get(eid)) is not None
            for p in st.attributes.get("preset_modes") or ()
        )
        ask = "whether to set it to comfort" if comfort else "how warm it should be"
        broken = f" Not working: {'; '.join(failed)}." if failed else ""
        return not_done(
            f"Nothing was changed.{broken} On already, but not heating, because the room is as "
            f"warm as its target: {', '.join(described)}. Tell the user that, and ask {ask}."
        )

    def _all_climates_on(self, entity_ids: list[str]) -> str | None:
        """For set_area_state: the same answer when every one is on and idle."""
        states = [self._hass.states.get(eid) for eid in entity_ids]
        if not states or any(st is None or st.state == "off" or not _is_idle(st) for st in states):
            return None
        return self._on_but_idle(
            entity_ids, [_with_temperatures(e, st) for e, st in zip(entity_ids, states, strict=True)]
        )

    def _area_ids_named_in(self, text: str) -> set[str]:
        """Every area whose name or alias is said in ``text``."""
        lowered = text.lower()
        return {
            a.id for a in ar.async_get(self._hass).async_list_areas()
            for cand in (_s(a.name), *(_s(al) for al in (a.aliases or ())))
            if cand.strip() and re.search(rf"\b{re.escape(cand.strip().lower())}\b", lowered)
        }
