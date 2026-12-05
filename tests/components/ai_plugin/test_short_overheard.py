"""Short talk in the room after a false wake is dropped; short requests are not.

"Little white flowers on it." woke a bedroom satellite on 2026-12-05 and got
"I'm sorry, I'm not sure what you'd like me to do with little white
flowers." The overheard filter only looked at turns of ten words or more.
A few words cannot be told from a short request by their shape ("Kitchen."
got the same "I didn't understand what you'd like me to do" in replay), so
a short turn is only a suspect, and it is dropped only when the model then
calls no tool for it.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.ai_plugin import conversation as conv
from custom_components.ai_plugin.exceptions import TurnOverheard
from custom_components.ai_plugin.shortcuts import registry
from custom_components.ai_plugin.shortcuts.classify import (
    short_talk_candidate,
    sounds_overheard,
)

from .test_music_false_wake import _full_entity, _voice_input

# Made up, shaped like what speech-to-text writes down after a false wake.
OVERHEARD = [
    ("Little white flowers on it.", "en"),
    ("With a bit of lemon on top.", "en"),
    ("And then he just left the room.", "en"),
    ("Two more episodes and then bed.", "en"),
    ("Green ones are cheaper there.", "en"),
    ("Und dann hat er einfach aufgelegt.", "de"),
    ("Mit ein bisschen Zitrone obendrauf.", "de"),
    ("Le petit chat noir dans le jardin.", "fr"),
    ("Y luego se fue sin decir nada.", "es"),
    ("Com um pouco de limão por cima.", "pt"),
    ("A potem po prostu wyszedł.", "pl"),
    ("En toen ging hij gewoon weg.", "nl"),
]

# Said to the assistant: every one shows it by its words.
SAID_TO_IT = [
    # English, among them the voice turns of 2026-12-03 to 2026-12-05.
    ("Turn off the 3D printer.", "en"), ("Turn off Dora.", "en"),
    ("Good morning!", "en"), ("Lights on.", "en"), ("Why is it so dark?", "en"),
    ("The lights in this room.", "en"), ("Make it brighter.", "en"),
    ("Well, I'll make it brighter.", "en"), ("Brighter.", "en"), ("Thanks.", "en"),
    ("Never mind.", "en"), ("I'm home.", "en"), ("Yes.", "en"), ("Stop.", "en"),
    ("Bedroom please.", "en"),
    ("Mach mal heller.", "de"), ("Danke.", "de"), ("Gute Nacht.", "de"),
    ("Ich bin zu Hause.", "de"),
    ("Plus fort.", "fr"), ("Merci.", "fr"), ("Allume la lumière.", "fr"),
    ("Gracias.", "es"), ("Más alto.", "es"), ("Apaga la luz.", "es"), ("Hola.", "es"),
    ("Obrigado.", "pt"), ("Liga a luz.", "pt"), ("Bom dia.", "pt"),
    ("Dziękuję.", "pl"), ("Ciszej.", "pl"), ("Włącz światło.", "pl"),
    ("Dank je wel.", "nl"), ("Zet het licht aan.", "nl"), ("Harder.", "nl"),
    ("Welterusten.", "nl"),
]


@pytest.mark.parametrize(("text", "lang"), OVERHEARD)
def test_short_talk_is_a_suspect(text, lang) -> None:
    assert short_talk_candidate(text, lang) is True


@pytest.mark.parametrize(("text", "lang"), SAID_TO_IT)
def test_short_requests_are_not(text, lang) -> None:
    assert short_talk_candidate(text, lang) is False


def test_another_languages_request_is_kept_on_any_pipeline() -> None:
    """Every language's words count, whatever the pipeline's language."""
    assert short_talk_candidate("Zet het licht aan.", "en") is False
    assert short_talk_candidate("Apaga la luz.", "de") is False
    assert sounds_overheard(
        "Kannst du bitte das Licht im Wohnzimmer ausmachen und die Musik leiser stellen", "en"
    ) is False


@pytest.mark.parametrize("text", [
    "Y luego se fue sin decir nada y nunca volvió a llamar a nadie de la familia.",
    "En toen ging hij gewoon weg en heeft hij nooit meer iets van zich laten horen.",
])
def test_long_talk_in_the_new_languages_is_overheard_too(text) -> None:
    assert sounds_overheard(text, "es" if text.startswith("Y") else "nl") is True


# --- Names from the home ------------------------------------------------------


def _home(areas=(), floors=(), states=(), entries=None, devices=None):
    hass = MagicMock()
    hass.states.async_all = MagicMock(return_value=[
        SimpleNamespace(entity_id=eid, attributes={"friendly_name": name}) for eid, name in states
    ])
    area_reg = SimpleNamespace(async_list_areas=lambda: [
        SimpleNamespace(name=name, aliases=set(aliases)) for name, aliases in areas
    ])
    floor_reg = SimpleNamespace(async_list_floors=lambda: [
        SimpleNamespace(name=name, aliases=set()) for name in floors
    ])
    ent_reg = SimpleNamespace(async_get=lambda eid: (entries or {}).get(eid))
    dev_reg = SimpleNamespace(async_get=lambda did: (devices or {}).get(did))
    return hass, area_reg, floor_reg, ent_reg, dev_reg


def _names(text, home, exposed=lambda h, e: True) -> bool:
    hass, area_reg, floor_reg, ent_reg, dev_reg = home
    with (
        patch.object(registry.ar, "async_get", return_value=area_reg),
        patch.object(registry.er, "async_get", return_value=ent_reg),
        patch.object(registry.dr, "async_get", return_value=dev_reg),
        patch.dict(sys.modules, {
            "homeassistant.helpers.floor_registry": SimpleNamespace(async_get=lambda h: floor_reg),
        }),
        patch.object(registry, "is_exposed", side_effect=exposed),
    ):
        return registry.names_something_here(hass, text)


def test_a_room_counts() -> None:
    assert _names("Kitchen.", _home(areas=[("Kitchen", [])])) is True
    assert _names("Upstairs.", _home(floors=["Upstairs"])) is True
    assert _names("Hobbykeller.", _home(areas=[("Basement", ["Hobbykeller"])])) is True
    # A German room name for an English area, through the synonyms.
    assert _names("Wohnzimmer.", _home(areas=[("Living Room", [])])) is True


def test_a_device_counts_but_only_an_exposed_one() -> None:
    home = _home(
        states=[("light.ceiling", "Ceiling"), ("switch.dora", "Dora fan")],
        entries={"switch.dora": SimpleNamespace(aliases={"Fan"}, device_id="d1")},
        devices={"d1": SimpleNamespace(name_by_user=None, name="Tower fan")},
    )
    assert _names("Ceiling.", home) is True
    assert _names("Tower.", home) is True
    assert _names("Ceiling.", home, exposed=lambda h, e: e != "light.ceiling") is False


def test_talk_names_nothing() -> None:
    home = _home(areas=[("Kitchen", []), ("Living Room", [])], states=[("light.ceiling", "Ceiling")])
    assert _names("Little white flowers on it.", home) is False
    # "room" is in a room's name, but names no room.
    assert _names("And then he just left the room.", home) is False
    assert _names("Living.", home) is True


def test_short_and_common_words_do_not_count() -> None:
    home = _home(states=[("light.on_it", "On it")])
    assert _names("Put it on.", home) is False


def test_an_unreadable_registry_keeps_the_turn() -> None:
    hass = MagicMock()
    with patch.object(registry.ar, "async_get", side_effect=RuntimeError("boom")):
        assert registry.names_something_here(hass, "Little white flowers on it.") is True


# --- The conversation agent -------------------------------------------------------


@pytest.fixture
def ent():
    ent = _full_entity()
    ent._orchestrator._voice_id.too_few_words_for_the_audio.return_value = False
    with (
        patch.object(conv, "room_players", return_value=[]),
        patch.object(conv, "names_something_here", return_value=False),
    ):
        yield ent


async def test_a_suspect_is_asked_without_streaming(ent) -> None:
    await ent.async_process(_voice_input("Little white flowers on it."))
    kwargs = ent._orchestrator.async_process.await_args.kwargs
    assert kwargs["overheard_suspect"] is True
    assert kwargs["on_delta"] is None


async def test_nothing_to_do_means_nothing_said(ent) -> None:
    ent._orchestrator.async_process = AsyncMock(side_effect=TurnOverheard)
    result = await ent.async_process(_voice_input("Little white flowers on it."))
    assert result.response.speech["plain"]["speech"] == ""
    assert result.continue_conversation is False


async def test_a_request_is_no_suspect(ent) -> None:
    await ent.async_process(_voice_input("Turn off the light."))
    assert ent._orchestrator.async_process.await_args.kwargs["overheard_suspect"] is False


async def test_a_turn_soon_after_another_is_no_suspect(ent, monkeypatch) -> None:
    """It continues that conversation: "Just few here." came 40 s after the
    reply it answered (2026-12-04). An action with nothing said counts too."""
    clock = {"t": 1000.0}
    monkeypatch.setattr(conv.time, "monotonic", lambda: clock["t"])
    ent._orchestrator.async_process = AsyncMock(return_value="")
    await ent.async_process(_voice_input("Make it brighter."))
    clock["t"] += 40
    await ent.async_process(_voice_input("Just few here."))
    assert ent._orchestrator.async_process.await_args.kwargs["overheard_suspect"] is False
    clock["t"] += 121
    await ent.async_process(_voice_input("Little white flowers on it."))
    assert ent._orchestrator.async_process.await_args.kwargs["overheard_suspect"] is True


async def test_a_dropped_turn_does_not_shield_the_next(ent) -> None:
    ent._orchestrator.async_process = AsyncMock(side_effect=TurnOverheard)
    await ent.async_process(_voice_input("Little white flowers on it."))
    await ent.async_process(_voice_input("Green ones are cheaper there."))
    assert ent._orchestrator.async_process.await_args.kwargs["overheard_suspect"] is True


async def test_naming_something_at_home_is_no_suspect(ent) -> None:
    with patch.object(conv, "names_something_here", return_value=True):
        await ent.async_process(_voice_input("Kitchen."))
    assert ent._orchestrator.async_process.await_args.kwargs["overheard_suspect"] is False


async def test_only_a_satellite_turn_can_be_a_suspect(ent) -> None:
    ent._orchestrator.is_voice_device.return_value = False
    await ent.async_process(_voice_input("Little white flowers on it."))
    assert ent._orchestrator.async_process.await_args.kwargs["overheard_suspect"] is False


# --- The orchestrator ---------------------------------------------------------------


def _orch(reply_calls_tool: bool):
    from custom_components.ai_plugin.providers import ChatResponse, ToolCall

    from .test_conversation import _voice_orch_with_intent

    orch = _voice_orch_with_intent("HassTurnOn", "Ok.")
    orch._hass = None
    if not reply_calls_tool:
        orch._provider.async_chat = AsyncMock(return_value=ChatResponse(
            content="I'm sorry, I didn't understand what you'd like me to do with that.",
            tool_calls=[],
        ))
        orch._provider.async_chat_stream = orch._provider.async_chat
    else:
        orch._provider.async_chat = AsyncMock(side_effect=[
            ChatResponse(content=None, tool_calls=[ToolCall(id="c1", name="HassTurnOn", arguments={})]),
            ChatResponse(content="", tool_calls=[]),
        ])
    return orch


async def test_no_tool_takes_the_turn_back() -> None:
    orch = _orch(reply_calls_tool=False)
    with pytest.raises(TurnOverheard):
        await orch.async_process(
            message="Little white flowers on it.", conversation_id="c1", language="en",
            device_id="sat1", overheard_suspect=True,
        )
    assert orch._context_mgr.get_history("c1") == []
    assert orch.last_turn["safeguards"] == ["overheard"]


async def test_a_tool_call_keeps_the_turn() -> None:
    orch = _orch(reply_calls_tool=True)
    await orch.async_process(
        message="Little white flowers on it.", conversation_id="c1", language="en",
        device_id="sat1", overheard_suspect=True,
    )
    roles = [m["role"] for m in orch._context_mgr.get_history("c1")]
    assert "user" in roles and "assistant" in roles


async def test_without_suspicion_a_reply_is_given() -> None:
    orch = _orch(reply_calls_tool=False)
    reply = await orch.async_process(
        message="Little white flowers on it.", conversation_id="c1", language="en",
        device_id="sat1",
    )
    assert "didn't understand" in reply


def test_the_diary_forgets_the_taken_back_turn() -> None:
    from .test_conversation import _baseline_orch

    orch = _baseline_orch()
    orch._diary_convs = {"c1": {"turns": [
        {"role": "user", "content": "Make it brighter."},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "Little white flowers on it."},
    ]}}
    orch._diary_drop_user_turn("c1")
    assert [t["content"] for t in orch._diary_convs["c1"]["turns"]] == ["Make it brighter.", ""]
