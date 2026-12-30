"""Local HA discovery and area-action tools for AI Plugin (mcp-assist-style).

Small LLMs drown in a dumped YAML inventory of all exposed devices. This
module provides five on-demand tools that execute inside the HA process
against entity/area/device registries directly:

    list_areas()                          → every area name
    list_entities(area?, domain?)         → entities, optionally filtered
    get_entity(name_or_id)                → one entity: id, name, area, state, attrs
    search_entities(query)                → substring match across names/aliases
    set_area_state(area, domain, action)  → bulk action on all entities in an area
    set_climate_mode(mode, name?, area?)  → thermostat mode or preset (auto, heat, comfort, off…)

Discovery responses are capped at ~1500 characters so they fit comfortably in
the model's context; overflow reports a truncation count so the model can
narrow the filter and retry.

Single-device actions (set brightness, set temperature, etc.) still flow
through HA's built-in MCP server tools (HassTurnOn, HassClimateSetTemperature, etc.).
"""

from __future__ import annotations

import logging
import re
from typing import Any

from homeassistant.core import HomeAssistant

from . import exposure
from .climate import ClimateToolsMixin
from .climate import preset_said
from .entities import EntityToolsMixin
from .formatting import _MAX_RESPONSE_CHARS, _cap, _s  # noqa: F401
from .lights import (
    _BRIGHTER_RE,
    _DEVICE_NOUN_RE,
    _DIMMER_RE,
    _SWEEP_ALL_KEYWORDS,
    _USER_SAID_ALL_RE,
    LightToolsMixin,
)
from .media import MediaToolsMixin
from .schemas import TOOL_NAMES, TOOL_SCHEMAS
from .timers import TimerToolsMixin
from .timers import _TIMER_INTENTS

_LOGGER = logging.getLogger(__name__)





# Words that leave a room out: "all blinds except (in) the bedroom".
_EXCEPT_RE = re.compile(
    r"\b(?:except|apart\s+from|other\s+than|but\s+not|aside\s+from|"
    r"au(?:ß|ss)er|bis\s+auf|sauf|excepto|salvo|menos|exceto|behalve|"
    r"opr[óo]cz|poza|z\s+wyj[aą]tkiem)\b(.*)$",
    re.IGNORECASE | re.DOTALL,
)

class HALocalToolRegistry(
    EntityToolsMixin, LightToolsMixin, ClimateToolsMixin, MediaToolsMixin,
    TimerToolsMixin,
):
    """Registry of discovery tools running against HA's in-process registries."""

    def __init__(self, hass: HomeAssistant) -> None:
        self._hass = hass
        if not exposure._EXPOSURE_API_AVAILABLE:
            _LOGGER.warning(
                "AI Plugin: exposed_entities API unavailable on this HA version — "
                "exposed_only filter disabled, all registry entities will be shown"
            )

    @property
    def tool_names(self) -> set[str]:
        return TOOL_NAMES

    def get_schemas(self) -> list[dict[str, Any]]:
        return TOOL_SCHEMAS

    def _is_exposed(self, entity_id: str) -> bool:
        """Return True if entity is exposed to the conversation assistant."""
        if not exposure._EXPOSURE_API_AVAILABLE:
            return True  # Fallback: treat all as exposed on older HA.
        try:
            return exposure._ha_should_expose(self._hass, "conversation", entity_id)
        except Exception:  # noqa: BLE001
            return True  # Fail open — never silently hide entities on error.

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        device_id: str | None = None,
        language: str | None = None,
        user_message: str = "",
        available_tools: set[str] | None = None,
        announce_agent_id: str | None = None,
    ) -> str:
        """Dispatch one tool call. Never raises; errors become string replies.

        available_tools is the full tool-name set the model can call this
        request (ha_local + MCP + built-ins). Recovery messages use it to
        avoid directing the model at HassTurnOn/HassTurnOff when HA's MCP
        server is not connected — those directives were a dead end. None
        means unknown; assume the Hass tools exist (pre-0.9.26 behaviour).
        """
        has_hass_actuators = (
            available_tools is None or "HassTurnOn" in available_tools
        )
        try:
            exposed_only = arguments.get("exposed_only", True)
            if not isinstance(exposed_only, bool):
                exposed_only = True

            if name in _TIMER_INTENTS:
                return await self._call_timer_intent(
                    name, arguments, device_id=device_id, language=language,
                    user_message=user_message,
                    announce_agent_id=announce_agent_id,
                )

            if name == "list_areas":
                return self._list_areas()
            if name == "list_entities":
                # "Are all doors and windows closed?" came as one call with
                # domain ['door', 'window']: answer each domain.
                raw_domain = arguments.get("domain")
                domains = (
                    [_s(d).strip() for d in raw_domain if _s(d).strip()]
                    if isinstance(raw_domain, list)
                    else [_s(raw_domain).strip()]
                ) or [""]
                return "\n\n".join(
                    self._list_entities(
                        area=_s(arguments.get("area")).strip() or None,
                        domain=one or None,
                        state=_s(arguments.get("state")).strip() or None,
                        exposed_only=exposed_only,
                    )
                    for one in domains
                )
            if name == "get_entity":
                return await self._get_entity(
                    _s(arguments.get("name_or_id")).strip(),
                    exposed_only=exposed_only,
                )
            if name == "search_entities":
                limit = arguments.get("limit")
                try:
                    limit = int(limit) if limit is not None else 10
                except (TypeError, ValueError):
                    limit = 10
                return self._search_entities(
                    query=_s(arguments.get("query")).strip(),
                    limit=max(1, min(50, limit)),
                    exposed_only=exposed_only,
                )
            if name == "set_brightness":
                lvl = arguments.get("level")
                try:
                    lvl = int(lvl) if lvl is not None else None
                except (TypeError, ValueError):
                    lvl = None
                raw_area = arguments.get("area")
                area_b = _s(raw_area).strip() if raw_area is not None else ""
                said_all_b = bool(_USER_SAID_ALL_RE.search(user_message or ""))
                if not area_b:
                    named = self._area_named_in_message(user_message or "")
                    if named:
                        area_b = named
                    elif said_all_b:
                        area_b = "all"
                cmd_b = _s(arguments.get("command")).strip().lower()
                colour_b = _s(arguments.get("color")).strip() or None
                if cmd_b not in ("brighter", "dimmer", "set") and not colour_b:
                    msg_b = user_message or ""
                    if _DIMMER_RE.search(msg_b):
                        cmd_b = "dimmer"
                    elif _BRIGHTER_RE.search(msg_b):
                        cmd_b = "brighter"
                    elif lvl is not None:
                        cmd_b = "set"
                    if cmd_b:
                        _LOGGER.debug(
                            "set_brightness: command omitted/invalid, inferred "
                            "%r from message %r", cmd_b, msg_b[:60],
                        )
                return await self._set_brightness(
                    command=cmd_b,
                    level=lvl,
                    area=area_b or None,
                    name=_s(arguments.get("name")).strip() or None,
                    exposed_only=exposed_only,
                    device_id=device_id,
                    allow_sweep=said_all_b,
                    color=colour_b,
                    user_message=user_message or "",
                )

            if name == "set_area_state":
                raw_area = arguments.get("area")
                area_val = _s(raw_area).strip() if raw_area is not None else ""
                said_all = bool(_USER_SAID_ALL_RE.search(user_message or ""))
                # "... except (in) the bedroom": that room is left out, and is
                # never the target, also when the model drops except_area.
                raw_except = arguments.get("except_area")
                excepts = [
                    _s(x).strip()
                    for x in (raw_except if isinstance(raw_except, list) else [raw_except])
                    if x is not None and _s(x).strip()
                ]
                said = _EXCEPT_RE.search(user_message or "")
                domain_arg = _s(arguments.get("domain")).strip().lower().strip(".")
                # "Set the rooms all to comfort" came as "turn on" for every
                # thermostat; they were on, nothing changed, and it was
                # confirmed (2026-12-28).
                if (
                    domain_arg == "climate"
                    and _s(arguments.get("action")).strip().lower() == "turn_on"
                    and (preset := preset_said(user_message or ""))
                ):
                    return await self._set_climate_mode(
                        mode=preset, area=area_val or None, exposed_only=exposed_only,
                        device_id=device_id, user_message=user_message or "",
                        skip_text=said.group(1) if said else ", ".join(excepts),
                    )
                # "... except the entrance light": a device the user named after
                # "except" is left out by itself. Its name is taken out before a
                # room is looked for, because a word of it can be a room's alias
                # ("entrance" for the aisle): that room was left out instead and
                # the entrance light, in the living room, went on (2026-11-23).
                skip_devices, rest = self._devices_named_in(
                    said.group(1) if said else "", domain_arg, exposed_only
                )
                said_except = self._area_named_in_message(rest) if said else None
                before_except = (user_message or "")[: said.start()] if said else (user_message or "")
                user_named_devices = bool(skip_devices)
                kept_excepts = []
                for e in excepts:
                    room = self._area_by_name(e)
                    if room is None:
                        # The model put a device in except_area.
                        named, _ = self._devices_named_in(e, domain_arg, exposed_only)
                        if named:
                            skip_devices.update(named)
                            continue
                    elif user_named_devices and not (
                        said_except and (self._area_by_name(said_except) or room).id == room.id
                    ):
                        # A room the user did not name after "except" is the
                        # model's reading of a device name: drop it.
                        continue
                    kept_excepts.append(e)
                excepts = kept_excepts
                if said_except:
                    if not any(e.lower() == said_except.lower() for e in excepts):
                        excepts.append(said_except)
                    left = self._area_by_name(said_except)
                    asked = self._area_by_name(area_val) if area_val else None
                    if left is not None and asked is not None and asked.id == left.id:
                        return (
                            f"[Not done: the user asked to leave {left.name} out. "
                            "Nothing is to change there; do not undo a sweep "
                            "room by room.]"
                        )
                # "Turn off the lights except bed left": the model sends "all",
                # but nobody said "all". Leaving something out means a sweep,
                # and without "all" that is the room named before "except",
                # else the caller's room. The whole-home guard below refused
                # it and nothing was switched (2026-11-30).
                if (
                    said and not said_all and device_id
                    and area_val.lower() in _SWEEP_ALL_KEYWORDS
                ):
                    area_val = self._area_named_in_message(before_except) or ""
                    _LOGGER.debug(
                        "set_area_state: 'all' without 'all' said, before an "
                        "except: using %r (empty is the caller's room)", area_val,
                    )
                # Scope ladder for an OMITTED area. Small models drop the
                # argument constantly, and defaulting straight to the
                # calling satellite's room silently shrank whole-home
                # commands to one room: "switch all lights off" spoken in
                # the bedroom left the rest of the flat lit. Precedence:
                #   1. a room the user actually named  → that room
                #   2. an explicit 'all'/'whole house' → sweep everything
                #   3. neither                        → caller's room
                #      (resolved in _set_area_state from device_id)
                if not area_val:
                    named_area = self._area_named_in_message(before_except)
                    if named_area:
                        area_val = named_area
                        _LOGGER.debug(
                            "set_area_state: area omitted, using room named in "
                            "message %r", named_area,
                        )
                    elif said_all:
                        area_val = "all"
                        _LOGGER.debug(
                            "set_area_state: area omitted but user said 'all' "
                            "— sweeping every area instead of caller's room",
                        )
                # Safety guard: when the user message names a specific
                # physical device ('air purifier', 'kettle', 'TV',
                # 'luftreiniger', etc.) the user does NOT mean a
                # domain-wide sweep — but small models often fall back
                # to set_area_state when their first HassTurnOff attempt
                # fails. Refuse and auto-recover with search_entities.
                # A device named only after "except" is the one left out, not
                # the target: "all switches off except the printer".
                if _DEVICE_NOUN_RE.search(before_except):
                    _LOGGER.warning(
                        "AI Plugin: rejected set_area_state(area=%r, domain=%r) — "
                        "user message %r names a specific device. Auto-running "
                        "search_entities for recovery.",
                        area_val, _s(arguments.get("domain")),
                        (user_message or "")[:80],
                    )
                    recovery = self._auto_search_recovery(
                        user_message or "",
                        device_id=device_id,
                        exposed_only=exposed_only,
                        has_hass_actuators=has_hass_actuators,
                    )
                    if has_hass_actuators:
                        return (
                            "[set_area_state refused — user named a SPECIFIC "
                            "device, not a domain category. CALL HassTurnOn/"
                            "HassTurnOff with the matching entity_id below, "
                            "preferring the one in the caller's area.]\n" + recovery
                        )
                    return (
                        "[set_area_state refused — user named a SPECIFIC "
                        "device, not a domain category. Direct single-device "
                        "tools are NOT available in this setup. Tell the user "
                        "which device you found (below) and that you cannot "
                        "switch it directly; controlling single devices needs "
                        "the Home Assistant MCP server connected in AI Plugin "
                        "settings.]\n" + recovery
                    )
                # Safety guard: model often falls back to area='all' after a
                # failed HassTurnOff for a specific device, which then turns
                # off everything in the flat (lights + thermostats + fans).
                # Reject area='all' / sweep keywords unless the user
                # explicitly said 'all'/'every'/'whole house'/etc.
                # An OMITTED area with no satellite device to fall back to
                # (text Assist / REST) would sweep the whole home through the
                # same code path — hold it to the same explicit-phrase bar.
                if area_val.lower() in _SWEEP_ALL_KEYWORDS or (
                    not area_val and not device_id
                ):
                    if not said_all:
                        _LOGGER.warning(
                            "AI Plugin: rejected set_area_state(area=%r) — "
                            "user message %r does not contain explicit sweep "
                            "keyword. Auto-running search_entities to surface "
                            "the actual specific device.",
                            area_val, (user_message or "")[:80],
                        )
                        # Auto-recover: run search_entities with the user
                        # message as query, biased toward the calling
                        # satellite's area when possible. Return hits so the
                        # model can call HassTurnOn/Off in the next loop
                        # iteration. Without this the model often gives up
                        # after rejection.
                        recovery = self._auto_search_recovery(
                            user_message or "",
                            device_id=device_id,
                            exposed_only=exposed_only,
                            has_hass_actuators=has_hass_actuators,
                        )
                        if has_hass_actuators:
                            return (
                                "[set_area_state whole-home sweep refused — "
                                "user did not say 'all', 'everything', or "
                                "'whole house', and no room could be inferred. "
                                "Specific-device recovery results below. CALL "
                                "HassTurnOn/HassTurnOff with the matching "
                                "entity_id, preferring the one in the caller's "
                                "area — or pass the room the user named.]\n"
                                + recovery
                            )
                        return (
                            "[set_area_state whole-home sweep refused — user "
                            "did not say 'all', 'everything', or 'whole "
                            "house', and no room could be inferred. Direct "
                            "single-device tools are NOT available in this "
                            "setup. Tell the user which device you found "
                            "(below) and that you cannot switch it directly.]\n"
                            + recovery
                        )
                return await self._set_area_state(
                    area=area_val or None,
                    domain=_s(arguments.get("domain")).strip(),
                    action=_s(arguments.get("action")).strip(),
                    exposed_only=exposed_only,
                    device_id=device_id,
                    except_areas=excepts or None,
                    except_entities=skip_devices or None,
                    # "All lights" means all of them, whatever else is said.
                    named_text="" if said_all else before_except,
                )
            if name == "set_climate_mode":
                return await self._set_climate_mode(
                    mode=_s(arguments.get("mode")).strip(),
                    name=_s(arguments.get("name")).strip() or None,
                    area=_s(arguments.get("area")).strip() or None,
                    exposed_only=exposed_only,
                    device_id=device_id,
                    user_message=user_message or "",
                    skip_text=said.group(1) if (said := _EXCEPT_RE.search(user_message or "")) else "",
                )
            if name == "play_music":
                return await self._play_music(
                    query=_s(arguments.get("query")).strip(),
                    area=_s(arguments.get("area")).strip() or None,
                    media_type=_s(arguments.get("media_type")).strip() or "track",
                    radio_mode=arguments.get("radio_mode"),
                    exposed_only=exposed_only,
                    device_id=device_id,
                    from_taste=str(arguments.get("from_taste")).lower() == "true",
                )
            if name == "media_command":
                return await self._media_command(
                    command=_s(arguments.get("command")).strip().lower(),
                    area=_s(arguments.get("area")).strip() or None,
                    exposed_only=exposed_only,
                    level=arguments.get("level"),
                    device_id=device_id,
                    name=_s(arguments.get("name")).strip() or None,
                )
            return f"[Unknown local tool: {name!r}]"
        except Exception as exc:  # noqa: BLE001
            _LOGGER.exception("AI Plugin local tool %r failed", name)
            return f"[Local tool error: {exc}]"
