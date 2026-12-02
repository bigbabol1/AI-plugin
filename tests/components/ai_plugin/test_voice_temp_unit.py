"""Opt-in: speak a room temperature without its °C/°F scale on a satellite.

Only the deterministic "temperature in <area>" shortcut is affected, and only
for a plain, current reading of one clearly named room. A question that names a
scale, asks for a conversion or another time, or whose room isn't one clear
match goes to the model before any state is read. Nothing is converted. Typed
Assist, the compact-prompt override, other languages, model replies and the
stored history are all left as they are.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.ai_plugin.const import (
    CONF_VOICE_MODE,
    CONF_VOICE_OMIT_TEMP_UNIT,
    DEFAULT_VOICE_OMIT_TEMP_UNIT,
)
from custom_components.ai_plugin.shortcuts import registry as shortcut_registry
from custom_components.ai_plugin.shortcuts import sensors
from custom_components.ai_plugin.shortcuts.sensors import try_shortcut

from .test_conversation import _baseline_orch, _make_mock_entry  # isort: skip (stubs HA first)

import custom_components.ai_plugin as integration

SENSORS = "custom_components.ai_plugin.shortcuts.sensors"
CORE = "custom_components.ai_plugin.orchestrator.core"


def _state(value, unit="°C", device_class="temperature", **attrs):
    return SimpleNamespace(
        entity_id="sensor.room_temp",
        state=str(value),
        attributes={"unit_of_measurement": unit, "device_class": device_class, **attrs},
    )


def _area(area_id, name, aliases=()):
    return SimpleNamespace(id=area_id, name=name, aliases=set(aliases))


KITCHEN = _area("kitchen", "Kitchen")
GUEST = _area("guest", "Guest Bedroom")
MAIN = _area("main", "Main Bedroom")
AREAS = (KITCHEN, _area("fblock", "F Block"), _area("living", "Wohnzimmer"), GUEST, MAIN)


def _registry(areas=AREAS):
    return patch.object(
        shortcut_registry.ar,
        "async_get",
        return_value=SimpleNamespace(async_list_areas=lambda: list(areas)),
    )


def _ask(message, state, *, lang="en", areas=AREAS, resolved=None, **kwargs):
    """Run the shortcut through the real area resolver.

    ``resolved`` (a list) collects the id of each area whose entities were
    read, and ``state_reads`` on the hass mock shows whether a state was read.
    """
    hass = MagicMock()
    hass.states.get.return_value = state
    entry = SimpleNamespace(entity_id="sensor.room_temp", device_class="temperature")

    def entities(_hass, area_id):
        if resolved is not None:
            resolved.append(area_id)
        return [entry]

    with (
        _registry(areas),
        patch(f"{SENSORS}._entities_in_area", side_effect=entities),
    ):
        reply = try_shortcut(hass, message, lang=lang, **kwargs)
    _ask.state_reads = hass.states.get.call_count
    return reply


Q = "what is the temperature in the kitchen"


def test_default_option_is_off() -> None:
    assert DEFAULT_VOICE_OMIT_TEMP_UNIT is False


def test_shortcut_keeps_the_unit_by_default() -> None:
    assert _ask(Q, _state(22)) == "The temperature is 22°C."
    assert _ask(Q, _state(72, "°F")) == "The temperature is 72°F."


@pytest.mark.parametrize(
    ("value", "unit", "spoken"),
    [
        (22, "°C", "The temperature is 22 degrees."),
        ("21.54", "°C", "The temperature is 21.5 degrees."),
        (72, "°F", "The temperature is 72 degrees."),
        (1, "°C", "The temperature is 1 degree."),
        ("1.0", "°F", "The temperature is 1 degree."),
        (-1, "°C", "The temperature is -1 degree."),
        (-5, "°C", "The temperature is -5 degrees."),
        (0, "°C", "The temperature is 0 degrees."),
        ("-0.04", "°C", "The temperature is 0 degrees."),
        (11, "°F", "The temperature is 11 degrees."),
    ],
)
def test_option_drops_the_scale_from_a_plain_numeric_reading(value, unit, spoken) -> None:
    assert _ask(Q, _state(value, unit), omit_temp_unit=True) == spoken


@pytest.mark.parametrize(
    "message",
    [
        "how warm is the kitchen",
        "what's the temperature in the kitchen right now",
        "what is the current temperature in the kitchen",
        "temperature in the kitchen please",
        "What is the temperature in the kitchen?",
        "temperature of the kitchen",
        "temperature for the kitchen",
        "what's the temperature in the kitchen currently",
        "how hot is the kitchen",
        "how cold is the kitchen at the moment",
        "temperature in F Block",  # a registered room, however it is spelled
    ],
)
def test_plain_current_phrasings_still_answer(message) -> None:
    assert _ask(message, _state(22), omit_temp_unit=True) == "The temperature is 22 degrees."


@pytest.mark.parametrize(
    "message",
    [
        # A scale, or a conversion.
        "what is the temperature in fahrenheit in the kitchen",
        "what is the temperature in the kitchen in celsius",
        "temperature in the kitchen in F",
        "temperature in the kitchen in degrees C",
        "temperature in the kitchen in kelvin",
        "temperature in the kitchen in K",
        "temperature in °C in the kitchen",
        "convert the kitchen temperature",
        "temperature in c and f in the kitchen",
        # Another time than now: history, forecast, a specific time.
        "what was the temperature in the kitchen",
        "temperature in the kitchen yesterday",
        "temperature in the kitchen last night",
        "temperature in the kitchen at 3",
        "temperature in the kitchen at 3 pm",
        "what will the temperature be in the kitchen",
        "temperature in the kitchen tomorrow",
        "average temperature in the kitchen",
        "highest temperature in the kitchen",
        "temperature in the kitchen this morning",
        "temperature in the kitchen two hours ago",
        "temperature in the kitchen today",
        # Not a plain present-tense question: change, trend, state, yes/no.
        "Did temperature drop in kitchen?",
        "did the temperature in the kitchen drop",
        "has the temperature in the kitchen dropped",
        "has the kitchen temperature risen",
        "is the kitchen getting warmer",
        "is the temperature in the kitchen rising",
        "is the temperature in the kitchen above 20",
        "is it hot in the kitchen",
        "does the kitchen feel cold",
        "temperature in the kitchen compared to the bedroom",
        "temperature in the kitchen and the bedroom",
        # No named room, or a pronoun for one.
        "how warm is it",
        "what is the temperature",
        "temperature in it",
        # Not the room's own name.
        "temperature in the kitchen area",
        "temperature in kit",
        "what is the temperature in the garage",
    ],
)
def test_anything_but_a_plain_current_question_declines_before_any_state_is_read(message) -> None:
    resolved: list[str] = []
    assert _ask(message, _state(22), omit_temp_unit=True, resolved=resolved) is None
    assert resolved == []
    assert _ask.state_reads == 0


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        # Upstream never matched a room for these (the trailing words stay in
        # the room name), so the option adds nothing to decline.
        ("temperature in the kitchen in F", None),
        ("temperature in the kitchen yesterday", None),
        # Upstream answers these, partly by a partial room match; the option
        # path changes nothing for them when it is off.
        ("temperature in F Block", "The temperature is 22°C."),
        # Upstream already answers a "did it drop" question with the plain
        # reading. Out of scope here: only the opt-in path is made strict.
        ("Did temperature drop in kitchen?", "The temperature is 22°C."),
        ("how warm is it", "The temperature is 22°C."),  # "it" matches "Kitchen"
    ],
)
def test_with_the_option_off_the_upstream_result_is_unchanged(message, expected) -> None:
    assert _ask(message, _state(22)) == expected


@pytest.mark.parametrize(
    "areas", [(GUEST, MAIN), (MAIN, GUEST)], ids=["guest-first", "main-first"]
)
@pytest.mark.parametrize(
    "message", ["temperature in the bedroom", "how warm is the bedroom"]
)
def test_an_ambiguous_room_declines_in_either_registry_order(message, areas) -> None:
    """"Bedroom" fits Guest and Main Bedroom: never pick one by registry order."""
    resolved: list[str] = []
    assert _ask(message, _state(22), areas=areas, omit_temp_unit=True, resolved=resolved) is None
    assert resolved == []
    assert _ask.state_reads == 0


@pytest.mark.parametrize("areas", [(GUEST, MAIN), (MAIN, GUEST)], ids=["guest-first", "main-first"])
def test_with_the_option_off_the_ambiguous_room_is_left_as_upstream_has_it(areas) -> None:
    resolved: list[str] = []
    assert _ask("temperature in the bedroom", _state(22), areas=areas, resolved=resolved)
    assert resolved == [areas[0].id]


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 2, 0)])
def test_an_exact_room_name_beats_longer_partial_matches(order) -> None:
    rooms = (_area("bed", "Bedroom"), GUEST, MAIN)
    resolved: list[str] = []
    areas = tuple(rooms[i] for i in order)
    assert (
        _ask("temperature in the bedroom", _state(22), areas=areas, omit_temp_unit=True, resolved=resolved)
        == "The temperature is 22 degrees."
    )
    assert resolved == ["bed"]


@pytest.mark.parametrize("flip", [False, True])
def test_a_unique_exact_alias_resolves_beside_a_partial_match(flip) -> None:
    guest = _area("guest", "Guest Bedroom", aliases=("bedroom",))
    areas = (MAIN, guest) if not flip else (guest, MAIN)
    resolved: list[str] = []
    assert (
        _ask("temperature in the bedroom", _state(22), areas=areas, omit_temp_unit=True, resolved=resolved)
        == "The temperature is 22 degrees."
    )
    assert resolved == ["guest"]


@pytest.mark.parametrize("flip", [False, True])
def test_an_alias_shared_by_two_rooms_declines(flip) -> None:
    one = _area("one", "Guest Bedroom", aliases=("bedroom",))
    two = _area("two", "Main Bedroom", aliases=("bedroom",))
    areas = (one, two) if not flip else (two, one)
    resolved: list[str] = []
    assert _ask("temperature in the bedroom", _state(22), areas=areas, omit_temp_unit=True, resolved=resolved) is None
    assert resolved == []


@pytest.mark.parametrize("flip", [False, True])
def test_a_partial_room_name_never_resolves(flip) -> None:
    """"office" or "guest" is only part of a name: decline, even if just one room fits."""
    areas = (GUEST, _area("office", "Home Office"))
    areas = areas if not flip else areas[::-1]
    for message in ("temperature in the guest", "temperature in the office"):
        resolved: list[str] = []
        assert _ask(message, _state(22), areas=areas, omit_temp_unit=True, resolved=resolved) is None
        assert resolved == []
    full = _ask(
        "temperature in the guest bedroom", _state(22), areas=areas, omit_temp_unit=True
    )
    assert full == "The temperature is 22 degrees."


def test_an_unknown_room_declines() -> None:
    assert _ask("temperature in the garage", _state(22), omit_temp_unit=True) is None


def test_the_spoken_reply_keeps_the_full_reading_for_history() -> None:
    reply = _ask(Q, _state(22), omit_temp_unit=True)
    assert reply == "The temperature is 22 degrees."
    assert reply.full == "The temperature is 22°C."


def test_non_english_keeps_the_unit() -> None:
    kept = _ask("wie warm ist das wohnzimmer", _state(22), lang="de")
    assert kept is not None and "22°C" in kept
    assert _ask("wie warm ist das wohnzimmer", _state(22), lang="de", omit_temp_unit=True) == kept


@pytest.mark.parametrize(
    "state",
    [
        _state("unavailable"),
        _state("unknown"),
        _state("warm"),
        _state(22, "K"),
        _state(22, ""),
        _state(22, "°C "),
    ],
)
def test_other_readings_are_never_rewritten(state) -> None:
    kept = _ask(Q, state)
    reply = _ask(Q, state, omit_temp_unit=True)
    assert reply == kept
    assert not isinstance(reply, sensors.SpokenReply)


def test_a_reading_with_no_reported_unit_keeps_the_shortcut_fallback() -> None:
    """No unit on the state: the shortcut's own °C fallback is a guess, so it stays."""
    assert _ask(Q, _state(22, ""), omit_temp_unit=True) == "The temperature is 22°C."


def test_other_attributes_keep_their_unit() -> None:
    humidity = _state(45, "%", device_class="humidity")
    assert (
        _ask("what is the humidity in the kitchen", humidity, omit_temp_unit=True)
        == "The humidity is 45%."
    )


def test_a_command_is_still_not_answered() -> None:
    assert _ask("turn up the heat in the kitchen", _state(22), omit_temp_unit=True) is None


def test_a_thermostat_only_room_keeps_its_unit_and_is_never_rewritten() -> None:
    climate = SimpleNamespace(
        entity_id="climate.kitchen",
        state="heat",
        attributes={"current_temperature": 21, "unit_of_measurement": "°C"},
    )
    hass = MagicMock()
    hass.states.get.return_value = climate
    entry = SimpleNamespace(entity_id="climate.kitchen", device_class=None)
    with _registry(), patch(f"{SENSORS}._entities_in_area", return_value=[entry]):
        off = try_shortcut(hass, Q, lang="en")
        on = try_shortcut(hass, Q, lang="en", omit_temp_unit=True)
    assert off == on == "The temperature is 21°C."
    assert not isinstance(on, sensors.SpokenReply)


# ── orchestrator wiring ───────────────────────────────────────────────────────


def _orch(*, satellite: bool, **options):
    entry = _make_mock_entry(
        {"base_url": "http://x/v1", "model": "m", **options}
    )
    orch = _baseline_orch(entry)
    orch._hass = MagicMock()
    orch._is_voice_device = lambda device_id: satellite
    orch._provider = MagicMock()
    orch._provider.async_chat = AsyncMock(side_effect=AssertionError("LLM must not run"))
    return orch


def _fake_shortcut(hass, message, *, lang="en", omit_temp_unit=False):
    if omit_temp_unit:
        return sensors.SpokenReply("The temperature is 22 degrees.", "The temperature is 22°C.")
    return "The temperature is 22°C."


async def _run(orch, shortcut=None):
    shortcut = shortcut or MagicMock(side_effect=_fake_shortcut)
    with (
        patch(f"{CORE}.try_shortcut", shortcut),
        patch(f"{CORE}.async_try_media_shortcut", AsyncMock(return_value=None)),
        patch(f"{CORE}.async_try_domain_sweep_shortcut", AsyncMock(return_value=None)),
        patch(f"{CORE}.async_try_action_shortcut", AsyncMock(return_value=None)),
    ):
        reply = await orch.async_process(
            message=Q, conversation_id="c1", language="en", device_id="dev1"
        )
    stored = [m for m in orch._context_mgr._history["c1"] if m["role"] == "assistant"]
    return reply, stored[-1]["content"], shortcut


async def test_satellite_with_option_speaks_degrees_but_stores_the_unit() -> None:
    orch = _orch(satellite=True, **{CONF_VOICE_OMIT_TEMP_UNIT: True})
    reply, stored, _ = await _run(orch)
    assert reply == "The temperature is 22 degrees."
    assert type(reply) is str
    assert stored == "The temperature is 22°C."
    assert type(stored) is str


@pytest.mark.parametrize(
    ("satellite", "options", "expected"),
    [
        (True, {CONF_VOICE_OMIT_TEMP_UNIT: True}, True),
        (True, {}, False),
        (False, {CONF_VOICE_OMIT_TEMP_UNIT: True}, False),
        (False, {CONF_VOICE_MODE: True, CONF_VOICE_OMIT_TEMP_UNIT: True}, False),
        (False, {CONF_VOICE_MODE: True}, False),
    ],
)
async def test_the_shortcut_runs_exactly_once_with_the_right_flag(
    satellite, options, expected
) -> None:
    reply, stored, shortcut = await _run(_orch(satellite=satellite, **options))
    assert shortcut.call_count == 1
    assert shortcut.call_args.kwargs["omit_temp_unit"] is expected
    assert stored == "The temperature is 22°C."
    assert reply == ("The temperature is 22 degrees." if expected else stored)


async def test_one_real_shortcut_call_reads_state_and_logs_once(caplog) -> None:
    """Through the real shortcut: one state read, one hit log line."""
    hass = MagicMock()
    hass.states.get.return_value = _state(22)
    entry = SimpleNamespace(entity_id="sensor.room_temp", device_class="temperature")
    orch = _orch(satellite=True, **{CONF_VOICE_OMIT_TEMP_UNIT: True})
    orch._hass = hass
    with (
        _registry(),
        patch(f"{SENSORS}._entities_in_area", return_value=[entry]),
        patch(f"{CORE}.async_try_media_shortcut", AsyncMock(return_value=None)),
        patch(f"{CORE}.async_try_domain_sweep_shortcut", AsyncMock(return_value=None)),
        patch(f"{CORE}.async_try_action_shortcut", AsyncMock(return_value=None)),
        caplog.at_level("INFO"),
    ):
        reply = await orch.async_process(
            message=Q, conversation_id="c1", language="en", device_id="dev1"
        )
    assert reply == "The temperature is 22 degrees."
    assert [m for m in orch._context_mgr._history["c1"] if m["role"] == "assistant"][-1][
        "content"
    ] == "The temperature is 22°C."
    assert hass.states.get.call_count == 1
    hits = [r for r in caplog.records if "shortcut hit: temperature" in r.getMessage()]
    assert len(hits) == 1


# ── option form, strings and panel ────────────────────────────────────────────


def _load_schemas():
    """Import config_flow/schemas.py alone: the package's other modules need
    HA's real flow machinery, absent under the test stubs."""
    helpers = sys.modules["homeassistant.helpers"]
    if not hasattr(helpers, "selector"):
        helpers.selector = MagicMock()
        sys.modules["homeassistant.helpers.selector"] = helpers.selector
    name = "custom_components.ai_plugin._schemas_pkg_temp_unit"
    package = ModuleType(name)
    package.__path__ = []
    sys.modules[name] = package
    path = Path(integration.__file__).parent / "config_flow" / "schemas.py"
    spec = importlib.util.spec_from_file_location(f"{name}.schemas", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _field_default(current):
    schema = _load_schemas()._advanced_schema(current, MagicMock()).schema
    key = next(k for k in schema if str(k) == CONF_VOICE_OMIT_TEMP_UNIT)
    return key.default()


def test_advanced_form_defaults_to_off_and_keeps_the_saved_value() -> None:
    assert _field_default({}) is False
    assert _field_default({CONF_VOICE_OMIT_TEMP_UNIT: True}) is True
    assert _field_default({CONF_VOICE_OMIT_TEMP_UNIT: False}) is False


def test_the_compact_prompt_field_is_unchanged() -> None:
    schema = _load_schemas()._advanced_schema({CONF_VOICE_MODE: True}, MagicMock()).schema
    key = next(k for k in schema if str(k) == CONF_VOICE_MODE)
    assert key.default() is True


@pytest.mark.parametrize("name", ["strings.json", "translations/en.json"])
def test_the_option_has_a_label_and_a_description_in_both_flows(name) -> None:
    path = Path(integration.__file__).parent / name
    strings = json.loads(path.read_text(encoding="utf-8"))
    for flow in ("config", "options"):
        step = strings[flow]["step"]["advanced"]
        assert step["data"][CONF_VOICE_OMIT_TEMP_UNIT]
        assert step["data_description"][CONF_VOICE_OMIT_TEMP_UNIT]


def test_the_panel_lists_the_option_with_the_voice_settings() -> None:
    panel = (
        Path(integration.__file__).parent / "panel" / "frontend" / "ai-plugin-panel.js"
    ).read_text(encoding="utf-8")
    assert '"voice_mode", "voice_omit_temp_unit", "continue_conversation"' in panel


@pytest.mark.parametrize(
    "message",
    [
        "Did temperature drop in kitchen?",
        "has the temperature in the kitchen dropped",
        "is the kitchen getting warmer",
        "how warm is it",
        "is it hot in the kitchen",
    ],
)
def test_repro_only_a_plain_current_question_is_answered(message) -> None:
    resolved: list[str] = []
    assert _ask(message, _state(22), omit_temp_unit=True, resolved=resolved) is None
    assert resolved == [] and _ask.state_reads == 0
