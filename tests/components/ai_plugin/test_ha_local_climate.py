"""Tests for set_climate_mode — the thermostat mode HA's MCP server lacks.

HA 2026.7 offers HassClimateSetTemperature but nothing that changes the
HVAC mode. Asked to put the heating "back to auto", the voice model set
the temperature to 0 (refused by HA), then "turned on" the already
heating thermostat and confirmed a switch to auto that never happened.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.ai_plugin.tools.ha_local import (
    HALocalToolRegistry,
    TOOL_NAMES,
    TOOL_SCHEMAS,
)

_MODES = ["heat", "off", "auto"]


def _area(area_id: str, name: str, aliases: tuple[str, ...] = ()) -> SimpleNamespace:
    return SimpleNamespace(id=area_id, name=name, aliases=set(aliases))


def _entity(entity_id: str, *, area_id: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(entity_id=entity_id, area_id=area_id, device_id=None)


def _state(state: str, name: str, modes=_MODES) -> SimpleNamespace:
    return SimpleNamespace(
        state=state, attributes={"friendly_name": name, "hvac_modes": list(modes)}
    )


def _make_hass(areas, entities, states: dict, caller_area: str | None = None):
    hass = MagicMock()
    area_reg = MagicMock()
    area_reg.async_list_areas.return_value = list(areas)
    ent_reg = MagicMock()
    ent_reg.entities = {e.entity_id: e for e in entities}
    dev_reg = MagicMock()
    dev_reg.async_get.side_effect = lambda did: (
        SimpleNamespace(area_id=caller_area) if did == "sat" else None
    )
    hass.services = MagicMock()
    hass.services.async_call = AsyncMock()
    hass.states = MagicMock()
    hass.states.get.side_effect = lambda eid: states.get(eid)
    return hass, area_reg, ent_reg, dev_reg


@pytest.fixture
def registries():
    started: list = []

    def start(area_reg, ent_reg, dev_reg):
        for target, val in (
            ("ar.async_get", area_reg),
            ("er.async_get", ent_reg),
            ("dr.async_get", dev_reg),
        ):
            p = patch(
                f"custom_components.ai_plugin.tools.ha_local.climate.{target}",
                return_value=val,
            )
            p.start()
            started.append(p)

    yield start
    # Last first: a test that starts them twice would leave one behind.
    for p in reversed(started):
        p.stop()


def _mode_calls(hass) -> list[tuple[str, str]]:
    out = []
    for args, kwargs in hass.services.async_call.await_args_list:
        assert args[:2] == ("climate", "set_hvac_mode")
        out.append((kwargs["target"]["entity_id"], args[2]["hvac_mode"]))
    return out


def _one_thermostat(state: str = "heat", caller_area: str | None = "bath"):
    areas = [_area("living", "Wohnzimmer", ("living room",)), _area("bath", "Badezimmer")]
    ents = [_entity("climate.thermostat", area_id="living")]
    states = {"climate.thermostat": _state(state, "Thermostat")}
    return _make_hass(areas, ents, states, caller_area)


def test_set_climate_mode_registered_in_both_places() -> None:
    """In TOOL_SCHEMAS but not TOOL_NAMES, the call would be routed past
    ha_local to MCP and fail; that shipped once for set_brightness."""
    assert "set_climate_mode" in TOOL_NAMES
    schema = next(
        s for s in TOOL_SCHEMAS if s["function"]["name"] == "set_climate_mode"
    )
    params = schema["function"]["parameters"]
    assert "auto" in params["properties"]["mode"]["enum"]
    assert params["required"] == ["mode"]


async def test_back_to_auto_from_the_bathroom(registries) -> None:
    """The live turn: asked from a room without a thermostat, 'the
    heating' is the home's only one."""
    hass, *regs = _one_thermostat()
    registries(*regs)
    out = await HALocalToolRegistry(hass).call_tool(
        "set_climate_mode", {"mode": "auto"}, device_id="sat"
    )
    assert out.startswith("OK")
    assert "was heat" in out
    assert _mode_calls(hass) == [("climate.thermostat", "auto")]


@pytest.mark.parametrize("spoken", ["schedule", "Automatik", "Zeitplan", "automatic"])
async def test_schedule_words_mean_auto(registries, spoken) -> None:
    hass, *regs = _one_thermostat()
    registries(*regs)
    await HALocalToolRegistry(hass)._set_climate_mode(mode=spoken)
    assert _mode_calls(hass) == [("climate.thermostat", "auto")]


async def test_unsupported_mode_is_refused_without_a_call(registries) -> None:
    hass, *regs = _one_thermostat()
    registries(*regs)
    out = await HALocalToolRegistry(hass)._set_climate_mode(mode="cool")
    assert out.startswith("[")
    assert "heat, off, auto" in out
    assert _mode_calls(hass) == []


async def test_unknown_mode_word_is_refused(registries) -> None:
    hass, *regs = _one_thermostat()
    registries(*regs)
    out = await HALocalToolRegistry(hass)._set_climate_mode(mode="turbo")
    assert "unknown mode" in out
    assert _mode_calls(hass) == []


async def test_already_in_mode_reports_it_without_a_call(registries) -> None:
    hass, *regs = _one_thermostat(state="auto")
    registries(*regs)
    out = await HALocalToolRegistry(hass)._set_climate_mode(mode="auto")
    assert out == "OK — climate.thermostat already auto"
    assert _mode_calls(hass) == []


async def test_name_that_matches_nothing_means_the_only_thermostat(registries) -> None:
    hass, *regs = _one_thermostat()
    registries(*regs)
    await HALocalToolRegistry(hass)._set_climate_mode(mode="off", name="heating")
    assert _mode_calls(hass) == [("climate.thermostat", "off")]


async def test_room_alias_selects_its_thermostat(registries) -> None:
    hass, *regs = _one_thermostat()
    registries(*regs)
    await HALocalToolRegistry(hass)._set_climate_mode(mode="auto", area="living room")
    assert _mode_calls(hass) == [("climate.thermostat", "auto")]


def _two_thermostats(caller_area: str | None):
    areas = [_area("living", "Living room"), _area("bed", "Bedroom"), _area("bath", "Bathroom")]
    ents = [
        _entity("climate.living", area_id="living"),
        _entity("climate.bedroom", area_id="bed"),
    ]
    states = {
        "climate.living": _state("heat", "Living Thermostat"),
        "climate.bedroom": _state("heat", "Bedroom Thermostat"),
    }
    return _make_hass(areas, ents, states, caller_area)


async def test_several_thermostats_none_here_asks_instead_of_switching_all(
    registries,
) -> None:
    hass, *regs = _two_thermostats(caller_area="bath")
    registries(*regs)
    out = await HALocalToolRegistry(hass)._set_climate_mode(
        mode="off", device_id="sat"
    )
    assert "Several thermostats" in out
    assert _mode_calls(hass) == []


async def test_several_thermostats_uses_the_callers_room(registries) -> None:
    hass, *regs = _two_thermostats(caller_area="bed")
    registries(*regs)
    await HALocalToolRegistry(hass)._set_climate_mode(mode="off", device_id="sat")
    assert _mode_calls(hass) == [("climate.bedroom", "off")]


async def test_several_thermostats_named_room_without_one_is_refused(
    registries,
) -> None:
    hass, *regs = _two_thermostats(caller_area=None)
    registries(*regs)
    out = await HALocalToolRegistry(hass)._set_climate_mode(mode="off", area="Bathroom")
    assert out == "No exposed thermostat in Bathroom."
    assert _mode_calls(hass) == []


async def test_service_error_is_reported_as_a_failure(registries) -> None:
    hass, *regs = _one_thermostat()
    registries(*regs)
    hass.services.async_call.side_effect = RuntimeError("cloud timeout")
    out = await HALocalToolRegistry(hass)._set_climate_mode(mode="auto")
    assert out == "[set_climate_mode failed: cloud timeout]"


# --- Schedule kept in a preset (RoomMind, Netatmo) --------------------------


def _preset_thermostat(preset: str, presets: list[str], modes=("off", "heat")):
    areas = [_area("office", "office", ("Büro",))]
    ents = [_entity("climate.roommind_office", area_id="office")]
    st = _state("heat", "office", modes)
    st.attributes["preset_modes"] = list(presets)
    st.attributes["preset_mode"] = preset
    return _make_hass(areas, ents, {"climate.roommind_office": st})


def _calls(hass) -> list[tuple]:
    return [
        (args[1], kwargs["target"]["entity_id"], args[2])
        for args, kwargs in hass.services.async_call.await_args_list
    ]


async def test_back_to_schedule_clears_a_roommind_hold(registries) -> None:
    """RoomMind rooms offer only off and heat; preset none ends the
    manual target. Asked 'set the office back to the schedule', the
    plugin said there was no schedule mode (2026-12-15)."""
    hass, *regs = _preset_thermostat("manual", ["none", "comfort", "eco", "manual"])
    registries(*regs)
    out = await HALocalToolRegistry(hass)._set_climate_mode(mode="schedule", area="office")
    assert out.startswith("OK")
    assert "back on its schedule" in out
    assert _calls(hass) == [
        ("set_preset_mode", "climate.roommind_office", {"preset_mode": "none"})
    ]


async def test_back_to_schedule_when_already_on_it_makes_no_call(registries) -> None:
    hass, *regs = _preset_thermostat("none", ["none", "comfort", "eco", "manual"])
    registries(*regs)
    out = await HALocalToolRegistry(hass)._set_climate_mode(mode="auto", name="office")
    assert out.startswith("OK")
    assert "already follows its schedule" in out
    assert _calls(hass) == []


async def test_a_named_schedule_preset_wins_over_none(registries) -> None:
    hass, *regs = _preset_thermostat("away", ["none", "away", "Schedule", "Frost Guard"])
    registries(*regs)
    await HALocalToolRegistry(hass)._set_climate_mode(mode="Zeitplan", name="office")
    assert _calls(hass) == [
        ("set_preset_mode", "climate.roommind_office", {"preset_mode": "Schedule"})
    ]


async def test_no_auto_mode_and_no_schedule_preset_is_still_refused(registries) -> None:
    hass, *regs = _preset_thermostat("eco", ["eco", "comfort"])
    registries(*regs)
    out = await HALocalToolRegistry(hass)._set_climate_mode(mode="auto", name="office")
    assert out.startswith("[")
    assert _calls(hass) == []


async def test_a_thermostat_with_an_auto_mode_keeps_using_it(registries) -> None:
    hass, *regs = _preset_thermostat("none", ["none", "away"], modes=("off", "heat", "auto"))
    registries(*regs)
    await HALocalToolRegistry(hass)._set_climate_mode(mode="auto", name="office")
    assert _calls(hass) == [
        ("set_hvac_mode", "climate.roommind_office", {"hvac_mode": "auto"})
    ]


# --- Comfort and eco, and all rooms at once ----------------------------------
# "Set the heating to comfort in all rooms" switched every room to "heat",
# which they were on already, and was confirmed; the flat stayed cold
# (2026-12-28).

_ROOMS = ("bathroom", "bedroom", "kitchen")
_PRESETS = ["none", "comfort", "eco", "manual"]


def _rooms(preset="none", state="heat", action="idle", now=19.1, target=18.5, presets=_PRESETS):
    areas = [_area(r, r) for r in _ROOMS] + [_area("aisle", "aisle")]
    ents = [_entity(f"climate.{r}", area_id=r) for r in _ROOMS]
    states = {}
    for r in _ROOMS:
        st = _state(state, r, ("off", "heat"))
        st.attributes.update(
            preset_modes=list(presets), preset_mode=preset, hvac_action=action,
            current_temperature=now, temperature=target,
        )
        states[f"climate.{r}"] = st
    return _make_hass(areas, ents, states)


async def _say(registries, message, arguments, tool="set_climate_mode", home=None):
    hass, *regs = home or _rooms()
    registries(*regs)
    registry = HALocalToolRegistry(hass)
    with patch.object(registry, "_is_exposed", return_value=True):
        out = await registry.call_tool(tool, arguments, user_message=message)
    return out, _calls(hass)


def _preset_calls(preset, rooms=_ROOMS):
    return [("set_preset_mode", f"climate.{r}", {"preset_mode": preset}) for r in rooms]


@pytest.mark.parametrize(("message", "arguments", "preset"), [
    ("Set the heating to comfort in all rooms.", {"mode": "comfort", "area": "all"}, "comfort"),
    # What the model sent that morning.
    ("Set the heating to comfort in all rooms.", {"mode": "heat", "area": "all"}, "comfort"),
    ("Set the heating to comfort in all rooms.", {"mode": "heat"}, "comfort"),
    ("Stell die Heizung überall auf Komfort", {"mode": "heat"}, "comfort"),
    ("Heizung in allen Räumen auf Eco", {"mode": "eco"}, "eco"),
    ("Put the rooms on eco mode", {"mode": "eco"}, "eco"),
    ("Yes.", {"mode": "comfort", "area": "all"}, "comfort"),
])
async def test_every_room_is_set_at_once(registries, message, arguments, preset) -> None:
    out, calls = await _say(registries, message, arguments)
    assert out == f"OK — set climate.bathroom, climate.bedroom, climate.kitchen to {preset}"
    assert calls == _preset_calls(preset)


async def test_all_thermostats_turned_on_to_comfort(registries) -> None:
    out, calls = await _say(
        registries, "Set the rooms all to comfort.",
        {"action": "turn_on", "area": "all", "domain": "climate"}, tool="set_area_state",
    )
    assert out.startswith("OK — set climate.bathroom")
    assert calls == _preset_calls("comfort")


@pytest.mark.parametrize("arguments", [{"mode": "comfort", "area": "all"}, {"mode": "comfort"}])
async def test_a_room_after_except_is_left_out(registries, arguments) -> None:
    _, calls = await _say(registries, "All rooms on comfort except the bedroom", arguments)
    assert calls == _preset_calls("comfort", ("bathroom", "kitchen"))


async def test_a_named_room_alone(registries) -> None:
    for arguments in ({"mode": "comfort", "area": "bedroom"}, {"mode": "comfort"}):
        _, calls = await _say(registries, "Set the bedroom to comfort", arguments)
        assert calls == _preset_calls("comfort", ("bedroom",))


async def test_back_to_the_schedule_is_not_taken_for_comfort(registries) -> None:
    _, calls = await _say(
        registries, "End comfort in all rooms, back to the schedule",
        {"mode": "auto", "area": "all"}, home=_rooms(preset="comfort"),
    )
    assert calls == _preset_calls("none")


async def test_already_on_comfort(registries) -> None:
    out, calls = await _say(
        registries, "Bedroom to comfort", {"mode": "comfort", "area": "bedroom"},
        home=_rooms(preset="comfort"),
    )
    assert out == "OK — climate.bedroom already comfort" and calls == []


async def test_a_thermostat_that_is_off_is_switched_on_for_comfort(registries) -> None:
    _, calls = await _say(
        registries, "Bedroom to comfort", {"mode": "comfort", "area": "bedroom"},
        home=_rooms(state="off", action="off"),
    )
    assert calls == [
        ("set_hvac_mode", "climate.bedroom", {"hvac_mode": "heat"}),
        *_preset_calls("comfort", ("bedroom",)),
    ]


async def test_no_such_preset_is_refused(registries) -> None:
    out, calls = await _say(
        registries, "Bedroom to comfort", {"mode": "comfort", "area": "bedroom"},
        home=_rooms(presets=["none", "away"]),
    )
    assert out == (
        "[set_climate_mode failed: climate.bedroom has no 'comfort' setting; it has none, away]"
    )
    assert calls == []


async def test_one_room_that_fails_does_not_hide_the_others(registries) -> None:
    home = _rooms()
    states = home[0].states.get.side_effect
    home[0].states.get.side_effect = lambda eid: (
        SimpleNamespace(state="unavailable", attributes={}) if eid == "climate.bedroom" else states(eid)
    )
    out, calls = await _say(
        registries, "All rooms to comfort", {"mode": "comfort", "area": "all"}, home=home
    )
    assert out == (
        "OK — set climate.bathroom, climate.kitchen to comfort; "
        "NOT changed: climate.bedroom is unavailable"
    )
    assert calls == _preset_calls("comfort", ("bathroom", "kitchen"))


@pytest.mark.parametrize(("tool", "arguments"), [
    ("set_climate_mode", {"mode": "heat", "area": "all"}),
    ("set_area_state", {"action": "turn_on", "area": "all", "domain": "climate"}),
])
async def test_heating_that_is_on_but_idle_is_not_reported_as_done(
    registries, tool, arguments
) -> None:
    out, calls = await _say(registries, "Turn on all the heating", arguments, tool=tool)
    assert out.startswith("Nothing was changed.") and out.ok is False
    assert "climate.bedroom (now 19.1 degrees, target 18.5)" in out
    assert out.endswith("ask whether to set it to comfort.")
    assert calls == []


async def test_idle_rooms_do_not_hide_one_that_is_unavailable(registries) -> None:
    home = _rooms()
    home[0].states.get("climate.kitchen").state = "unavailable"
    out, _ = await _say(
        registries, "Turn on all the heating", {"mode": "heat", "area": "all"}, home=home
    )
    assert out.startswith("Nothing was changed. Not working: climate.kitchen is unavailable. On ")
    assert out.ok is False


async def test_heating_that_runs_is_reported_as_on(registries) -> None:
    out, calls = await _say(
        registries, "Turn on all the heating", {"mode": "heat", "area": "all"},
        home=_rooms(action="heating", target=21),
    )
    assert out.startswith("OK — ") and out.endswith("already heat")
    assert calls == []
