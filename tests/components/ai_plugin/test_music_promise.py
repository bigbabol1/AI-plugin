"""A reply that says music plays, with no music tool called."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from .test_create_list import _turn_orch  # isort: skip (stubs HA first)

from custom_components.ai_plugin.orchestrator.grounding import (
    claims_music_playing,
    promises_music_in_vain,
)
from custom_components.ai_plugin.providers import ChatResponse, ToolCall

REQUEST = "Play the music I love. Do you know who I am? Play the music I like."
PROMISE = "I recognize you as Anna, and I'll play some electronic and pop music for you."


@pytest.mark.parametrize(
    "reply",
    [
        PROMISE,
        "You are Anna, and I will play some electronic and pop music for you.",
        "I recognize you as Anna, and I'm playing an electronic and pop music playlist for you.",
        "I've started playing a selection of electronic and pop music for you. You are Anna.",
        "I'm putting on some jazz.",
        "Du bist Anna, und ich spiele jetzt Popmusik für dich.",
        "Ich starte eine Playlist mit Popmusik.",
        "Ich werde etwas Jazz für dich spielen.",
        "Ik speel nu popmuziek voor je.",
        "Je mets de la musique pop pour toi.",
        "Voy a poner música pop para ti.",
        "Vou tocar música pop para ti.",
        "Puszczam muzykę pop dla ciebie.",
    ],
)
def test_these_say_music_plays(reply) -> None:
    assert claims_music_playing(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "What would you like to hear?",
        "Tell me a genre and I'll play it.",
        "Once the speaker is back, I'll play it.",
        "I'll put on the lights.",
        "I'm starting the vacuum.",
        "Ich starte den Staubsauger.",
        "Ich mache das Licht an.",
        "Pongo la luz.",
        "I'll play a game with you.",
        "I can play music in any room.",
        "The kitchen speaker is playing jazz.",
    ],
)
def test_these_do_not(reply) -> None:
    assert not claims_music_playing(reply)


def test_only_a_request_for_music_counts() -> None:
    def vain(message, reply=PROMISE, tools=(), answer=False):
        return promises_music_in_vain(message, reply, list(tools), answer=answer)

    assert vain(REQUEST)
    assert vain("Something I like.", answer=True)
    assert not vain("Something I like.")
    assert not vain("Let's play a game.", "Great, I'll play the host.")
    assert not vain(REQUEST, PROMISE + " Which room?")
    called = {"role": "assistant", "tool_calls": [
        {"id": "a", "function": {"name": "play_music", "arguments": "{}"}}]}
    assert not vain(REQUEST, tools=[called])


def _orch(*replies):
    orch = _turn_orch(*replies)
    local = MagicMock()
    names = ("play_music", "set_brightness")
    local.tool_names = set(names)
    local.get_schemas = MagicMock(return_value=[
        {"type": "function", "function": {"name": n, "description": "", "parameters": {}}}
        for n in names
    ])
    local.call = AsyncMock(return_value="OK — playing a mix.")
    local.async_call_tool = local.call
    orch._ha_local = local
    orch._dispatch_tool = AsyncMock(return_value="OK — playing a mix.")
    return orch


def _call(name, **arguments):
    return ChatResponse(content="", tool_calls=[ToolCall(id="c", name=name, arguments=arguments)])


async def test_an_empty_promise_is_made_good() -> None:
    """2026-12-20, kitchen: "I'll play some electronic and pop music for you",
    and nothing played."""
    orch = _orch(
        ChatResponse(content=PROMISE, tool_calls=[]),
        _call("play_music", query="electronic, pop", from_taste=True),
        ChatResponse(content="Enjoy.", tool_calls=[]),
    )
    async def stream(messages, tools, on_delta=None, **kwargs):
        response = await orch._provider.async_chat(messages, tools)
        on_delta((response.content or "") + " ")
        return response

    orch._provider.async_chat_stream = stream
    heard: list[str] = []
    await orch.async_process(REQUEST, "c1", "en", on_delta=heard.append)
    assert orch._dispatch_tool.await_args.args[0] == "play_music"
    assert "music_retry" in orch.last_turn["safeguards"]
    first, retry = (c.args[1] for c in orch._provider.async_chat.await_args_list[:2])
    assert retry == first, "the same tool list keeps the prompt cache"
    assert "I'll play" not in "".join(heard), "the promise must not be spoken first"


async def test_a_second_empty_promise_is_not_spoken() -> None:
    orch = _orch(*[ChatResponse(content=PROMISE, tool_calls=[])] * 3)
    reply = await orch.async_process(REQUEST, "c1", "en")
    assert "play" not in reply and "couldn't" in reply
    assert orch._provider.async_chat.await_count == 2


async def test_the_retry_changes_nothing_else() -> None:
    orch = _orch(
        ChatResponse(content=PROMISE, tool_calls=[]),
        _call("set_brightness", level=100),
        ChatResponse(content=PROMISE, tool_calls=[]),
    )
    reply = await orch.async_process(REQUEST, "c1", "en")
    orch._dispatch_tool.assert_not_awaited()
    assert "couldn't" in reply
