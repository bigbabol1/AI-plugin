"""Doors and windows in list_entities; covers: classes, "except", awnings."""
# ruff: noqa: F811  (patched_registries is a fixture imported from test_ha_local)

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from .test_ha_local import _area, _device, _entity, _make_hass, patched_registries  # noqa: F401

from custom_components.ai_plugin.tools.ha_local import HALocalToolRegistry
from custom_components.ai_plugin.tools.ha_local.lights import (
    WINDOW_COVERINGS,
    widen_cover_classes,
)


def _with_class(entity, device_class):
    entity.device_class = device_class
    return entity


def _states(hass, states: dict[str, str]):
    hass.states.get.side_effect = lambda eid: (
        SimpleNamespace(state=states[eid], attributes={"friendly_name": eid.split(".")[1].replace("_", " ").title()})
        if eid in states else None
    )


def _home(patched, states=None):
    areas = [
        _area("a_liv", "Living Room", ("Wohnzimmer",)),
        _area("a_bed", "Bedroom", ("Schlafzimmer",)),
        _area("a_bal", "Balcony", ("Balkon",)),
        _area("a_stu", "Studio"),
    ]
    entities = [
        _with_class(_entity("binary_sensor.front_door", area_id="a_liv"), "door"),
        _with_class(_entity("binary_sensor.bedroom_window", area_id="a_bed"), "window"),
        _with_class(_entity("binary_sensor.motion", area_id="a_liv"), "motion"),
        _with_class(_entity("cover.jalousie", area_id="a_liv"), "blind"),
        _with_class(_entity("cover.rollo_bed", area_id="a_bed"), "shutter"),
        _with_class(_entity("cover.rollo_studio", area_id="a_stu"), None),
        _with_class(_entity("cover.markise", area_id="a_bal"), "awning"),
    ]
    hass, ar_r, er_r, dr_r = _make_hass(areas=areas, entities=entities)
    patched(hass, ar_r, er_r, dr_r)
    _states(hass, states or {
        "binary_sensor.front_door": "off", "binary_sensor.bedroom_window": "on",
        "binary_sensor.motion": "on", "cover.jalousie": "open", "cover.rollo_bed": "open",
        "cover.rollo_studio": "open", "cover.markise": "closed",
    })
    reg = HALocalToolRegistry(hass)
    reg._is_exposed = lambda eid: True
    return hass, reg


async def test_an_open_window_is_found_by_asking_for_windows(patched_registries) -> None:
    """ "Are all doors and windows closed?" said yes with a window open."""
    _, reg = _home(patched_registries)
    out = await reg.call_tool("list_entities", {"domain": "window", "state": "open"})
    assert "binary_sensor.bedroom_window" in out and "[open]" in out
    out = await reg.call_tool("list_entities", {"domain": "door", "state": "open"})
    assert out.startswith("None of the 1 door sensor(s) is open")
    out = await reg.call_tool("list_entities", {"domain": "door"})
    assert "binary_sensor.front_door" in out and "[closed]" in out
    assert "motion" not in out


async def test_without_any_sensor_closed_is_never_implied(patched_registries) -> None:
    _, reg = _home(patched_registries)
    reg._is_exposed = lambda eid: not eid.startswith("binary_sensor.")
    out = await reg.call_tool("list_entities", {"domain": "window", "state": "open"})
    assert "UNKNOWN" in out and "never say they are closed" in out


async def test_other_binary_sensors_keep_on_and_off(patched_registries) -> None:
    _, reg = _home(patched_registries)
    out = await reg.call_tool("list_entities", {"domain": "binary_sensor"})
    assert "binary_sensor.motion" in out and "[on]" in out
    assert "binary_sensor.bedroom_window" in out and "[open]" in out


async def test_all_blinds_leave_the_awning_alone(patched_registries) -> None:
    hass, reg = _home(patched_registries)
    out = await reg.call_tool(
        "set_area_state", {"area": "all", "domain": "cover", "action": "turn_off"},
        user_message="Close all the blinds.",
    )
    ids = hass.services.async_call.call_args.kwargs["target"]["entity_id"]
    assert ids == ["cover.jalousie", "cover.rollo_bed", "cover.rollo_studio"]
    assert "Left as they are" in out and "Markise" in out


@pytest.mark.parametrize("message", [
    "Close all blinds except in the bedroom.",
    "Mach alle Rollos zu außer im Schlafzimmer.",
])
async def test_except_leaves_the_room_out_in_one_call(patched_registries, message) -> None:
    hass, reg = _home(patched_registries)
    out = await reg.call_tool(
        "set_area_state", {"area": "all", "domain": "cover", "action": "turn_off"},
        user_message=message,
    )
    ids = hass.services.async_call.call_args.kwargs["target"]["entity_id"]
    assert ids == ["cover.jalousie", "cover.rollo_studio"]
    assert "except Bedroom" in out


async def test_except_area_from_the_model_counts_too(patched_registries) -> None:
    hass, reg = _home(patched_registries)
    await reg.call_tool(
        "set_area_state",
        {"area": "all", "domain": "cover", "action": "turn_off", "except_area": "Studio"},
        user_message="Close all the blinds but leave the studio.",
    )
    ids = hass.services.async_call.call_args.kwargs["target"]["entity_id"]
    assert ids == ["cover.jalousie", "cover.rollo_bed"]


async def test_the_excluded_room_is_never_undone_afterwards(patched_registries) -> None:
    """The model closed everything, then opened the bedroom again."""
    hass, reg = _home(patched_registries)
    out = await reg.call_tool(
        "set_area_state", {"area": "Bedroom", "domain": "cover", "action": "turn_on"},
        user_message="Close all blinds except in the bedroom.",
    )
    assert out.startswith("[Not done: the user asked to leave Bedroom out.")
    hass.services.async_call.assert_not_awaited()


async def test_an_omitted_area_is_not_the_excluded_room(patched_registries) -> None:
    hass, reg = _home(patched_registries)
    await reg.call_tool(
        "set_area_state", {"domain": "cover", "action": "turn_off"},
        user_message="Close all blinds except in the bedroom.",
    )
    ids = hass.services.async_call.call_args.kwargs["target"]["entity_id"]
    assert "cover.rollo_bed" not in ids and ids


async def test_a_position_fallback_moves_window_coverings_of_the_room(patched_registries) -> None:
    hass, reg = _home(patched_registries)
    out = await reg._set_cover_position("Wohnzimmer", 50)
    assert out.startswith("OK — 1 cover(s) in Living Room to 50%")
    args, kwargs = hass.services.async_call.call_args
    assert args[:3] == ("cover", "set_cover_position", {"position": 50})
    assert kwargs["target"] == {"entity_id": ["cover.jalousie"]}
    assert (await reg._set_cover_position("Balkon", 20)) == "No window covering in Balcony."


@pytest.mark.parametrize(("name", "classes", "widened"), [
    ("HassTurnOff", ["blind"], True),
    ("HassSetPosition", ["shade"], True),
    ("HassTurnOn", "shutter", True),
    ("HassTurnOn", ["awning"], False),
    ("HassTurnOn", None, False),
    ("HassLightSet", ["blind"], False),
])
def test_one_window_covering_class_stands_for_all(name, classes, widened) -> None:
    args = {"area": "Studio"} if classes is None else {"area": "Studio", "device_class": classes}
    out = widen_cover_classes(name, args)
    if widened:
        assert set(out["device_class"]) == WINDOW_COVERINGS
    else:
        assert out == args


async def test_when_home_assistant_matches_nothing_the_plugin_moves_them() -> None:
    from .test_conversation import _baseline_orch
    from custom_components.ai_plugin.orchestrator import core

    orch = _baseline_orch()
    orch._mcp = MagicMock()
    orch._mcp.is_home_assistant_tool = MagicMock(return_value=True)
    orch._mcp.call_tool = AsyncMock(return_value="[Tool 'HassTurnOff' failed: no entities matched]")
    orch._ha_local = MagicMock()
    orch._ha_local.tool_names = set()
    orch._ha_local._set_area_state = AsyncMock(return_value="OK — turn_off 1 cover(s) in Studio")
    orch._hass = None
    out = await orch._dispatch_tool("HassTurnOff", {"area": "Studio", "device_class": ["blind"]}, None)
    sent = orch._mcp.call_tool.await_args.args[1]
    assert set(sent["device_class"]) == WINDOW_COVERINGS
    assert out == "OK — turn_off 1 cover(s) in Studio"
    orch._ha_local._set_area_state.assert_awaited_once_with("Studio", "cover", "turn_off", device_id=None)
    # No room and no satellite: never every cover in the home.
    orch._ha_local._set_area_state.reset_mock()
    out = await orch._dispatch_tool("HassTurnOff", {"device_class": ["blind"]}, None)
    assert out.startswith("[Tool")
    orch._ha_local._set_area_state.assert_not_awaited()
    assert core.WINDOW_COVERINGS == WINDOW_COVERINGS


async def test_doors_and_windows_in_one_call(patched_registries) -> None:
    _, reg = _home(patched_registries)
    out = await reg.call_tool("list_entities", {"domain": ["door", "window"], "state": "open"})
    assert out.startswith("None of the 1 door sensor(s) is open")
    assert "binary_sensor.bedroom_window" in out


# ── leaving one device out ───────────────────────────────────────────────────


def _lights_home(patched):
    """The aisle answers to "entrance", the Entrance Light is in the living room."""
    areas = [
        _area("a_liv", "Living Room", ("Wohnzimmer",)),
        _area("a_ais", "Aisle", ("entrance", "Flur")),
        _area("a_kit", "Kitchen"),
    ]
    entities = [
        _entity("light.entrance_light", area_id="a_liv"),
        _entity("light.table_lamp", area_id="a_liv"),
        _entity("light.flurlicht", area_id="a_ais"),
        _entity("light.kitchen", area_id="a_kit"),
        _entity("light.ceiling", area_id="a_kit"),
    ]
    hass, ar_r, er_r, dr_r = _make_hass(areas=areas, entities=entities)
    patched(hass, ar_r, er_r, dr_r)
    _states(hass, {e.entity_id: "off" for e in entities})
    reg = HALocalToolRegistry(hass)
    reg._is_exposed = lambda eid: True
    return hass, reg


def _switched(hass):
    return hass.services.async_call.call_args.kwargs["target"]["entity_id"]


@pytest.mark.parametrize("args", [
    {"area": "all", "domain": "light", "action": "turn_on"},
    {"area": "all", "domain": "light", "action": "turn_on", "except_area": "entrance"},
    {"area": "all", "domain": "light", "action": "turn_on", "except_area": "entrance light"},
])
async def test_a_device_named_after_except_is_left_out_not_its_namesake_room(
    patched_registries, args,
) -> None:
    """2026-11-23: "Switch on all lights except for entrance light." left the
    aisle (alias "entrance") out and switched the Entrance Light on."""
    hass, reg = _lights_home(patched_registries)
    out = await reg.call_tool(
        "set_area_state", args, user_message="Switch on all lights except for entrance light.",
    )
    assert _switched(hass) == [
        "light.ceiling", "light.flurlicht", "light.kitchen", "light.table_lamp",
    ]
    assert "except Entrance Light" in out


async def test_lamp_and_light_are_the_same_word(patched_registries) -> None:
    hass, reg = _lights_home(patched_registries)
    await reg.call_tool(
        "set_area_state", {"area": "all", "domain": "light", "action": "turn_off"},
        user_message="Switch off all lamps except for the table light.",
    )
    assert "light.table_lamp" not in _switched(hass)
    assert len(_switched(hass)) == 4


async def test_two_devices_can_be_left_out(patched_registries) -> None:
    hass, reg = _lights_home(patched_registries)
    await reg.call_tool(
        "set_area_state", {"area": "all", "domain": "light", "action": "turn_on"},
        user_message="Turn on all lights except the table lamp and the entrance light.",
    )
    assert _switched(hass) == ["light.ceiling", "light.flurlicht", "light.kitchen"]


async def test_a_name_that_is_also_a_room_means_the_room(patched_registries) -> None:
    hass, reg = _lights_home(patched_registries)
    await reg.call_tool(
        "set_area_state", {"area": "all", "domain": "light", "action": "turn_on"},
        user_message="Turn on all lights except the kitchen.",
    )
    assert _switched(hass) == ["light.entrance_light", "light.flurlicht", "light.table_lamp"]


async def test_a_room_after_except_still_leaves_the_room_out(patched_registries) -> None:
    hass, reg = _lights_home(patched_registries)
    await reg.call_tool(
        "set_area_state",
        {"area": "all", "domain": "light", "action": "turn_on", "except_area": "Aisle"},
        user_message="Turn on all lights except in the entrance.",
    )
    assert "light.flurlicht" not in _switched(hass)
    assert "light.entrance_light" in _switched(hass)


# ── "the bed lights": the room's lights that the words name ──────────────────


def _bed_lights_home(patched):
    areas = [_area("a_bed", "Bedroom", ("Schlafzimmer",))]
    entities = [
        _entity("light.lamp_l", area_id="a_bed", name="Nachttisch Links", aliases=("bed left",)),
        _entity("light.lamp_r", area_id="a_bed", name="Nachttisch Rechts", aliases=("bed right",)),
        _entity("light.main", area_id="a_bed", name="Hugo", aliases=("ceiling light",)),
    ]
    hass, ar_r, er_r, dr_r = _make_hass(areas=areas, entities=entities)
    patched(hass, ar_r, er_r, dr_r)
    _states(hass, {e.entity_id: "on" for e in entities})
    reg = HALocalToolRegistry(hass)
    reg._is_exposed = lambda eid: True
    return hass, reg



async def test_the_lights_the_words_name_are_switched_not_the_room(patched_registries) -> None:
    """set_area_state(bedroom) for "Turn off the bed lights" switched off the
    room's main light too (2026-11-28)."""
    hass, reg = _bed_lights_home(patched_registries)
    out = await reg._set_area_state(
        area="Bedroom", domain="light", action="turn_off",
        named_text="Turn off the bed lights in the bedroom.",
    )
    assert out.startswith("OK"), out
    assert _switched(hass) == ["light.lamp_l", "light.lamp_r"]


async def test_the_room_alone_still_means_all_its_lights(patched_registries) -> None:
    hass, reg = _bed_lights_home(patched_registries)
    for said in ("Turn off the lights in the bedroom.", "Schlafzimmer aus.", ""):
        hass.services.async_call.reset_mock()
        out = await reg._set_area_state(
            area="Bedroom", domain="light", action="turn_off", named_text=said,
        )
        assert out.startswith("OK"), out
        assert _switched(hass) == ["light.lamp_l", "light.lamp_r", "light.main"], said


async def test_all_lights_through_the_dispatcher_ignores_the_words(patched_registries) -> None:
    hass, reg = _bed_lights_home(patched_registries)
    out = await reg.call_tool(
        "set_area_state", {"area": "Bedroom", "domain": "light", "action": "turn_off"},
        user_message="Turn off all the bed lights in the bedroom.",
    )
    assert out.startswith("OK"), out
    assert _switched(hass) == ["light.lamp_l", "light.lamp_r", "light.main"]


async def test_a_room_alias_takes_out_the_phrase_not_its_words(patched_registries) -> None:
    """The live bedroom has the alias "bed room": taking its words one by one
    took the "bed" out of "the bed lights" and the room went dark (2026-11-28)."""
    areas = [_area("a_bed", "bedroom", ("bed room", "Schlafzimmer"))]
    entities = [
        _entity("light.lamp_l", area_id="a_bed", name="Nachttisch Links", aliases=("bed left",)),
        _entity("light.lamp_r", area_id="a_bed", name="Nachttisch Rechts", aliases=("bed right",)),
        _entity("light.main", area_id="a_bed", name="Hugo", aliases=("bedroom main light",)),
    ]
    hass, ar_r, er_r, dr_r = _make_hass(areas=areas, entities=entities)
    patched_registries(hass, ar_r, er_r, dr_r)
    _states(hass, {e.entity_id: "on" for e in entities})
    reg = HALocalToolRegistry(hass)
    reg._is_exposed = lambda eid: True
    out = await reg._set_area_state(
        area="bedroom", domain="light", action="turn_off",
        named_text="Turn off the bed lights in the bedroom.",
    )
    assert out.startswith("OK"), out
    assert _switched(hass) == ["light.lamp_l", "light.lamp_r"]
    # "the bed room lights" is the room.
    hass.services.async_call.reset_mock()
    await reg._set_area_state(
        area="bedroom", domain="light", action="turn_off",
        named_text="Turn off the bed room lights.",
    )
    assert _switched(hass) == ["light.lamp_l", "light.lamp_r", "light.main"]


# ── "except" with what speech recognition makes of a lamp's name ─────────────


def _two_room_home(patched):
    """A bedroom satellite; the bed lamps answer to "bed left"/"bed right"."""
    areas = [
        _area("a_bed", "Bedroom", ("Schlafzimmer",)),
        _area("a_liv", "Living Room", ("Wohnzimmer",)),
    ]
    entities = [
        _entity("light.lamp_l", area_id="a_bed", name="Nachttisch Links", aliases=("bed left",)),
        _entity("light.lamp_r", area_id="a_bed", name="Nachttisch Rechts", aliases=("bed right",)),
        _entity("light.main", area_id="a_bed", name="Hugo", aliases=("ceiling light",)),
        _entity("light.sofa", area_id="a_liv", name="Sofa Lamp"),
    ]
    devices = [_device("sat_bed", "a_bed")]
    hass, ar_r, er_r, dr_r = _make_hass(areas=areas, entities=entities, devices=devices)
    patched(hass, ar_r, er_r, dr_r)
    _states(hass, {e.entity_id: "on" for e in entities})
    reg = HALocalToolRegistry(hass)
    reg._is_exposed = lambda eid: True
    return hass, reg


@pytest.mark.parametrize("args", [
    {"area": "all", "domain": "light", "action": "turn_off"},
    {"area": "all", "domain": "light", "action": "turn_off", "except_area": "beds left"},
])
async def test_a_plural_from_speech_still_names_the_lamp_left_on(patched_registries, args) -> None:
    """2026-11-30: "Switch off all lights except for beds left." The plural
    matched no name, the model sent "beds left" as a room, and nothing was
    switched: "I couldn't find a room called beds left"."""
    hass, reg = _two_room_home(patched_registries)
    out = await reg.call_tool(
        "set_area_state", args, device_id="sat_bed",
        user_message="Switch off all lights except for beds left.",
    )
    assert out.startswith("OK"), out
    assert _switched(hass) == ["light.lamp_r", "light.main", "light.sofa"]


async def test_except_without_all_switches_the_callers_room(patched_registries) -> None:
    """2026-11-30: "Turn off the lights except for a bed left." The model sent
    area "all", the whole-home guard refused it (no "all" was said), and
    nothing was switched. Without "all" it is the room the user is in."""
    hass, reg = _two_room_home(patched_registries)
    out = await reg.call_tool(
        "set_area_state", {"area": "all", "domain": "light", "action": "turn_off"},
        device_id="sat_bed", user_message="Turn off the lights except for a bed left.",
    )
    assert out.startswith("OK"), out
    assert _switched(hass) == ["light.lamp_r", "light.main"]


async def test_without_except_or_all_the_whole_home_is_still_refused(patched_registries) -> None:
    hass, reg = _two_room_home(patched_registries)
    out = await reg.call_tool(
        "set_area_state", {"area": "all", "domain": "light", "action": "turn_off"},
        device_id="sat_bed", user_message="Turn off the bed left.",
    )
    assert "refused" in out
    hass.services.async_call.assert_not_called()


async def test_a_word_no_lamp_shares_leaves_no_lamp_out(patched_registries) -> None:
    """What follows "except" can be another kind of device ("all lights
    except the TV"): no light is left out then."""
    hass, reg = _two_room_home(patched_registries)
    await reg.call_tool(
        "set_area_state", {"area": "all", "domain": "light", "action": "turn_off"},
        device_id="sat_bed", user_message="Switch off all lights except for the garage.",
    )
    assert _switched(hass) == ["light.lamp_l", "light.lamp_r", "light.main", "light.sofa"]


async def test_a_loose_match_never_takes_a_named_room(patched_registries) -> None:
    hass, reg = _two_room_home(patched_registries)
    await reg.call_tool(
        "set_area_state", {"area": "all", "domain": "light", "action": "turn_off"},
        device_id="sat_bed", user_message="Switch off all lights except the left one in the bedroom.",
    )
    assert _switched(hass) == ["light.sofa"]
