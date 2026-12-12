"""A false claim costs only its own sentence, not the rest of the reply."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from .test_conversation import _voice_orch_with_intent  # isort: skip (stubs HA first)

from custom_components.ai_plugin.i18n import L
from custom_components.ai_plugin.orchestrator.delta_gate import _DeltaGate
from custom_components.ai_plugin.orchestrator.grounding import (
    claims_action_done,
    claims_message_sent,
    keep_or_replace,
)
from custom_components.ai_plugin.providers import ChatResponse

ERR = "I couldn't carry that out. Try naming the device or the room."
RAINBOW = "A rainbow forms when sunlight refracts in raindrops and splits into colours."


# ── the helper ───────────────────────────────────────────────────────────────


def test_the_rest_stays_and_the_claim_goes() -> None:
    reply = f"{RAINBOW} I turned off the hall light."
    assert keep_or_replace(reply, claims_action_done, ERR) == f"{RAINBOW}\n\n{ERR}"


def test_ingredient_lines_stay() -> None:
    reply = "Ingredients:\n- 250 g butter\n- 100 g sugar\nI have added them to the list."
    assert keep_or_replace(reply, claims_action_done, ERR) == (
        f"Ingredients:\n- 250 g butter\n- 100 g sugar\n\n{ERR}"
    )


@pytest.mark.parametrize(
    "reply",
    [
        "I turned off the hall light.",
        "Okay. I turned off the hall light.",
        "Alles klar! I turned off the hall light.",
        "Sure, done. I turned off the hall light.",
    ],
)
def test_nothing_worth_hearing_left_gives_the_template_alone(reply) -> None:
    assert keep_or_replace(reply, claims_action_done, ERR) == ERR


def test_a_claim_no_single_sentence_holds_replaces_the_reply() -> None:
    """The check found the claim in the whole text; no sentence alone has it."""
    reply = "The kitchen light is a nice lamp, and it is a long sentence here."
    assert keep_or_replace(reply, lambda s: False, ERR) == ERR


def test_without_a_claim_needed_the_reply_is_kept() -> None:
    reply = "Cream the butter with the sugar, then add the flour."
    assert keep_or_replace(reply, claims_action_done, ERR, claim_needed=False) == (
        f"{reply}\n\n{ERR}"
    )


# ── whole turns ──────────────────────────────────────────────────────────────


def _orch(*responses):
    orch = _voice_orch_with_intent("HassTurnOff", "unused")
    orch._hass = None
    orch._provider.async_chat = AsyncMock(side_effect=list(responses))
    return orch


async def test_an_explanation_survives_a_false_action_claim() -> None:
    orch = _orch(ChatResponse(content=f"{RAINBOW} I turned off the hall light.", tool_calls=[]))
    reply = await orch.async_process(
        "Describe rainbows to me and switch the hall light off please", "c1", "en"
    )
    assert reply.startswith(RAINBOW)
    assert reply.endswith(L.template("err_action_failed", "en"))
    assert "I turned off" not in reply


async def test_a_joke_survives_a_false_sent_claim() -> None:
    joke = "Why did the bicycle fall over? Because it was two tired."
    orch = _orch(ChatResponse(content=f"{joke} I've sent the message to Anna.", tool_calls=[]))
    reply = await orch.async_process(
        "Tell me a joke and then message Anna that I am running late", "c2", "en"
    )
    assert reply.startswith(joke)
    assert reply.endswith(L.template("message_not_sent", "en"))
    assert claims_message_sent(joke) is False


async def test_a_bare_claim_still_gets_the_template_alone() -> None:
    orch = _orch(ChatResponse(content="I've sent the message to Anna.", tool_calls=[]))
    reply = await orch.async_process("Message Anna that I am running late", "c3", "en")
    assert reply == L.template("message_not_sent", "en")


# ── streaming: the spoken prefix is not repeated ─────────────────────────────


def test_only_the_rest_is_spoken_after_the_streamed_part() -> None:
    spoken: list[str] = []
    gate = _DeltaGate(spoken.append, voice_mode=True, replaceable=claims_action_done)
    gate.feed(f"{RAINBOW} I turned off the hall light. ")
    gate.feed("More.")
    final = keep_or_replace(f"{RAINBOW} I turned off the hall light.", claims_action_done, ERR)
    gate.flush_final(final)
    assert spoken == [f"{RAINBOW} ", ERR]


# ── "created" and "put on the list" claims ───────────────────────────────────


@pytest.mark.parametrize(
    "text",
    [
        "I've created the hardware store list.",
        "I have put the ingredients on the cookie baking list.",
        "Ich habe die Liste angelegt.",
        "Ich habe die Packliste erstellt.",
        "Ich habe die Zutaten auf die Liste Cookie baking gesetzt.",
        "J'ai créé la liste.",
        "He creado la lista.",
        "Criei a lista.",
        "Utworzyłem listę.",
        "Ik heb de lijst aangemaakt.",
    ],
)
def test_created_and_put_claims_are_caught(text) -> None:
    assert claims_action_done(text)


@pytest.mark.parametrize(
    "text",
    ["I have put together a quick recipe for you.", "Ich habe dir das Rezept herausgesucht."],
)
def test_other_uses_of_put_are_not_claims(text) -> None:
    assert not claims_action_done(text)


async def test_a_list_said_to_be_created_without_a_call_is_caught() -> None:
    orch = _orch(ChatResponse(
        content="Sure. I've created the hardware store list with nails and screws.",
        tool_calls=[],
    ))
    reply = await orch.async_process(
        "Make me a hardware store list with nails and screws", "c5", "en"
    )
    assert reply == L.template("err_action_failed", "en")


async def test_a_list_really_created_keeps_its_confirmation() -> None:
    from custom_components.ai_plugin.providers import ToolCall

    orch = _orch(
        ChatResponse(content=None, tool_calls=[ToolCall(
            id="k1", name="create_list", arguments={"name": "Hardware store"},
        )]),
        ChatResponse(content="I've created the hardware store list.", tool_calls=[]),
    )
    from unittest.mock import MagicMock

    orch._hass = MagicMock()  # the tool is offered and dispatched

    async def _create(hass, arguments):
        return 'Created the to-do list "Hardware store".'

    from custom_components.ai_plugin.orchestrator import core

    core_create = core.async_create_list
    core.async_create_list = _create
    try:
        reply = await orch.async_process("Make me a hardware store list", "c6", "en")
    finally:
        core.async_create_list = core_create
    assert reply == "I've created the hardware store list."
