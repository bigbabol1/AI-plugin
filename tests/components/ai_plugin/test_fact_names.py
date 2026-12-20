"""Facts saved about a known speaker carry their name, not "the user".

Two people share a home, and "the user likes pop" does not say whose fact it
is once read outside that person's store (2026-12-13)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from .test_conversation import _baseline_orch  # isort: skip (stubs HA first)

from custom_components.ai_plugin.tools.memory import name_the_speaker


@pytest.mark.parametrize(
    ("fact", "expected"),
    [
        ("the user's wife is Ben", "Anna's wife is Ben"),
        ("the user likes electronic music", "Anna likes electronic music"),
        ("The user is a service engineer", "Anna is a service engineer"),
        ("The user does CAD in his free time", "Anna does CAD in his free time"),
        ("User's favourite colour is blue", "Anna's favourite colour is blue"),
        ("I like tea", "Anna likes tea"),
        ("I always drink coffee at 7", "Anna always drinks coffee at 7"),
        ("I watch football on Sundays", "Anna watches football on Sundays"),
        ("I study law", "Anna studies law"),
        ("I play the guitar", "Anna plays the guitar"),
        ("I have two cats", "Anna has two cats"),
        ("I'm vegetarian", "Anna is vegetarian"),
        ("I am allergic to nuts", "Anna is allergic to nuts"),
        ("I don't eat pork", "Anna doesn't eat pork"),
        ("I was born in Porto", "Anna was born in Porto"),
        ("I can't stand jazz", "Anna can't stand jazz"),
        ("My wife is Ben", "Anna's wife is Ben"),
        (
            "When asked for my location, check the person entity for my current status.",
            "When asked for Anna's location, check the person entity for Anna's current status.",
        ),
        ("Call me Annie", "Call Anna Annie"),
        ("ALWAYS use the metric system", "ALWAYS use the metric system"),
        ("Ben loves drinking tea", "Ben loves drinking tea"),
        ("Anna works at a notary office", "Anna works at a notary office"),
    ],
)
def test_english_facts_get_the_name(fact: str, expected: str) -> None:
    assert name_the_speaker(fact, "Anna", "en") == expected


@pytest.mark.parametrize(
    ("fact", "lang", "expected"),
    [
        # Only "the user" is changed outside English: "me gusta" is Spanish.
        ("me gusta el té", "es", "me gusta el té"),
        ("Ich mag meinen Tee ohne Zucker", "de", "Ich mag meinen Tee ohne Zucker"),
        ("the user's husband is Ben", "de", "Anna's husband is Ben"),
        # A German fact on an English pipeline keeps its words too.
        ("Ich trinke gern Tee mit mir", "en", "Ich trinke gern Tee mit mir"),
    ],
)
def test_other_languages_only_lose_the_user(fact: str, lang: str, expected: str) -> None:
    assert name_the_speaker(fact, "Anna", lang) == expected


def test_no_name_leaves_the_fact() -> None:
    assert name_the_speaker("I like tea", "", "en") == "I like tea"


def _orch(persons: dict[str, str], speaker: str | None):
    orch = _baseline_orch()
    hass = MagicMock()

    def _get(entity_id):
        if entity_id not in persons:
            return None
        st = MagicMock()
        st.attributes = {"friendly_name": persons[entity_id]}
        return st

    hass.states.get.side_effect = _get
    hass.states.async_all.side_effect = lambda domain=None: []
    orch._hass = hass
    orch._turn_speakers = {"sat1": speaker} if speaker else {}
    orch._memory = MagicMock()
    orch._memory.call_tool = AsyncMock(return_value="Remembered")
    return orch


async def test_remember_names_the_recognised_speaker() -> None:
    orch = _orch({"person.anna": "Anna Example"}, "person.anna")
    await orch._dispatch_tool(
        "remember", {"fact": "I like tea"}, "person_anna",
        user_message="Remember that I like tea", device_id="sat1", language="en",
    )
    args = orch._memory.call_tool.await_args
    assert args.args[1]["fact"] == "Anna likes tea"


async def test_remember_without_a_person_keeps_the_fact() -> None:
    orch = _orch({}, None)
    await orch._dispatch_tool(
        "remember", {"fact": "the user likes tea"}, None,
        user_message="Remember that I like tea", device_id=None, language="en",
    )
    assert orch._memory.call_tool.await_args.args[1]["fact"] == "the user likes tea"
