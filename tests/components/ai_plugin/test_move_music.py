"""'Move the music here': without the model, and with no room meaning here."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from .test_conversation import _voice_orch_with_intent  # isort: skip (stubs HA first)
from .test_tell import _move, _registry

from custom_components.ai_plugin.i18n import L
from custom_components.ai_plugin.shortcuts.media import match_move_music
from custom_components.ai_plugin.tools.ha_local.schemas import MOVE_MUSIC_SCHEMA


@pytest.mark.parametrize(
    ("text", "area"),
    [
        ("Move the music here.", ""),
        ("Bring the music over here", ""),
        ("Move the music to the bathroom.", "bathroom"),
        ("Can you move the music to the bathroom?", "bathroom"),
        ("Move the music from the hobby room to the bathroom.", "bathroom"),
        ("Verschieb die Musik hierher.", ""),
        ("Bring die Musik ins Bad.", "bad"),
        ("Verschiebe die Musik aus dem Hobbyraum ins Badezimmer", "badezimmer"),
        ("Déplace la musique dans la cuisine", "cuisine"),
        ("Mueve la música aquí", ""),
        ("Can the music follow me in here?", ""),
        ("Could the music follow me to the bathroom", "bathroom"),
        ("Kann die Musik mir hierher folgen?", ""),
    ],
)
def test_plain_requests_are_recognised(text, area) -> None:
    assert match_move_music(text) == area


@pytest.mark.parametrize(
    "text", ["Move the meeting to Friday", "Play some music", "Take this to the kitchen", ""]
)
def test_other_turns_are_not(text) -> None:
    assert match_move_music(text) is None


async def test_no_room_means_the_satellites_room() -> None:
    registry = _registry(("media_player.kitchen",))
    registry._satellite_area_name = lambda device_id: "Bedroom" if device_id == "sat" else None
    with patch.object(
        __import__("custom_components.ai_plugin.tools.ha_local.media", fromlist=["x"]).er,
        "async_get",
        return_value=MagicMock(entities=registry._entities),
    ):
        result = await registry.move_music("", "sat")
    assert result.startswith("OK")
    registry._music_area.assert_called_with("Bedroom")
    assert registry._hass.services.async_call.await_args.kwargs["target"] == {
        "entity_id": "media_player.bedroom"
    }


async def test_no_room_and_no_satellite_asks_which() -> None:
    registry = _registry(("media_player.kitchen",))
    registry._satellite_area_name = lambda device_id: None
    assert await registry.move_music("", None) == "[Say which room to move it to.]"


async def test_a_named_room_still_works() -> None:
    result = await _move(_registry(("media_player.kitchen",)))
    assert result.startswith("OK")


def test_the_room_is_optional_and_the_tool_always_called() -> None:
    fn = MOVE_MUSIC_SCHEMA["function"]
    assert "required" not in fn["parameters"]
    assert "never answer that nothing is playing" in fn["description"]


# ── the shortcut in a whole turn ─────────────────────────────────────────────


def _orch(move_result: str, satellite: bool = True):
    orch = _voice_orch_with_intent("HassTurnOn", "unused")
    orch._hass = MagicMock()
    orch._is_voice_device = lambda device_id: satellite
    orch._ha_local = MagicMock()
    orch._ha_local.tool_names = set()
    orch._ha_local.move_music = AsyncMock(return_value=move_result)
    orch._ha_local._satellite_area_name = lambda device_id: "Bathroom"
    orch._provider.async_chat = AsyncMock(side_effect=AssertionError("the model was asked"))
    return orch


async def _say(orch, text, device_id="sat"):
    from custom_components.ai_plugin.orchestrator import core

    with patch.object(core, "async_try_media_shortcut", AsyncMock(return_value=None)):
        return await orch.async_process(text, "c1", "en", device_id=device_id)


async def test_here_moves_without_the_model_and_is_silent_on_a_satellite() -> None:
    orch = _orch("OK — moved the music from media_player.hobbyraum to media_player.badezimmer.")
    assert await _say(orch, "Move the music here.") == ""
    orch._ha_local.move_music.assert_awaited_once_with("", "sat")


async def test_typed_it_confirms_the_room() -> None:
    orch = _orch("OK — moved", satellite=False)
    assert await _say(orch, "Move the music to the bathroom.", device_id=None) == (
        L.template("music_moved", "en", label="bathroom")
    )


@pytest.mark.parametrize(
    ("result", "key", "label"),
    [
        ("[Nothing is playing, so there is nothing to move. Ask what to play.]",
         "music_nothing_to_move", None),
        ("[It is already playing in Bathroom. Tell the user.]", "music_already_there", "Bathroom"),
        ("[No speaker in Bathroom. Tell the user.]", "music_no_speaker", "Bathroom"),
    ],
)
async def test_failures_are_said_plainly(result, key, label) -> None:
    orch = _orch(result)
    reply = await _say(orch, "Move the music here.")
    expected = L.template(key, "en", label=label) if label else L.template(key, "en")
    assert reply == expected


async def test_an_unknown_room_goes_to_the_model() -> None:
    from custom_components.ai_plugin.providers import ChatResponse

    orch = _orch("[Unknown area 'atrium'. Try list_areas.]")
    orch._provider.async_chat = AsyncMock(
        return_value=ChatResponse(content="There is no room called atrium.", tool_calls=[])
    )
    reply = await _say(orch, "Move the music to the atrium.")
    assert reply == "There is no room called atrium."


async def test_move_the_music_alone_goes_to_the_model() -> None:
    from custom_components.ai_plugin.providers import ChatResponse

    orch = _orch("OK — moved")
    orch._provider.async_chat = AsyncMock(
        return_value=ChatResponse(content="Where to?", tool_calls=[])
    )
    assert await _say(orch, "Move the music") == "Where to?"
    orch._ha_local.move_music.assert_not_awaited()
