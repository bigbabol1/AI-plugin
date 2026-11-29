"""A short answer to "Which device do you mean?" finishes the command."""

from __future__ import annotations

import time
from unittest.mock import AsyncMock

import pytest

from custom_components.ai_plugin.orchestrator.device_answer import (
    as_device_request,
    searched_name,
)


_MISS = "No match for 'x'."


def _lookup(tool: str, result: str = _MISS, call_id: str = "t1", **arguments) -> list[dict]:
    """One lookup call and its result, as the tool loop records them."""
    return [
        {
            "role": "assistant",
            "tool_calls": [{"id": call_id, "function": {"name": tool, "arguments": arguments}}],
        },
        {"role": "tool", "tool_call_id": call_id, "content": result},
    ]


def test_the_searched_name_is_the_one_the_user_said() -> None:
    msgs = _lookup("search_entities", query="backlight")
    assert searched_name("Turn off backlight.", msgs) == "backlight"


def test_arguments_as_a_json_string_count_too() -> None:
    msgs = [
        {
            "role": "assistant",
            "tool_calls": [{"id": "g1", "function": {"name": "get_entity", "arguments": '{"name_or_id": "Backlight"}'}}],
        },
        {"role": "tool", "tool_call_id": "g1", "content": "No entity matches 'Backlight'. Try search_entities."},
    ]
    assert searched_name("Turn off backlight.", msgs) == "Backlight"


def test_the_longest_said_name_wins() -> None:
    msgs = [
        *_lookup("search_entities", query="light", call_id="a"),
        *_lookup("search_entities", query="back light", call_id="b"),
    ]
    assert searched_name("Turn off the back light.", msgs) == "back light"


def test_a_name_that_found_something_is_not_used() -> None:
    """The device was found; the turn failed for another reason."""
    msgs = _lookup(
        "search_entities", result="- light.backlight — Backlight @ Office", query="backlight"
    )
    assert searched_name("Turn off backlight.", msgs) is None


def test_a_name_the_user_never_said_is_not_used() -> None:
    """The model guessing "light.bedroom" gives nothing to replace."""
    msgs = _lookup("search_entities", query="light.bedroom")
    assert searched_name("Turn off backlight.", msgs) is None
    assert searched_name("Turn off backlight.", []) is None


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Bed right?", "Turn off Bed right."),
        ("bed right", "Turn off bed right."),
        ("The bed light.", "Turn off The bed light."),
        ("Nachttisch rechts.", "Turn off Nachttisch rechts."),
    ],
)
def test_the_answer_takes_the_names_place(answer: str, expected: str) -> None:
    assert as_device_request(answer, "Turn off backlight.", "backlight") == expected


@pytest.mark.parametrize(
    "answer",
    [
        "Yes.",
        "No",
        "Okay",
        "Nein.",
        "",
        "What is the weather like tomorrow in Berlin?",
        "backlight",
    ],
)
def test_other_answers_stay_as_they_are(answer: str) -> None:
    assert as_device_request(answer, "Turn off backlight.", "backlight") == answer


# --- in the orchestrator ---------------------------------------------------


def _orch():
    from .test_tool_switches import _off, _scheduled_orch

    return _scheduled_orch(_off(), [])


def test_a_command_whose_name_found_nothing_is_remembered() -> None:
    """Whether the model asked "which one?" or not (it said "I couldn't find a
    device named backlight." on the replay, 2026-11-28)."""
    orch = _orch()
    orch._note_device_question(
        "Turn off backlight.",
        _lookup("search_entities", query="backlight"),
        "c1",
        "sat-bedroom",
    )
    assert orch._as_device_answer("Bed right?", "c1", "sat-bedroom", "en") == "Turn off Bed right."
    # Used once: the next short message is its own again.
    assert orch._as_device_answer("Bed right?", "c1", "sat-bedroom", "en") == "Bed right?"


@pytest.mark.parametrize(
    ("message", "tool_msgs"),
    [
        # It acted: nothing is left to finish.
        ("Turn off backlight.", [*_lookup("search_entities", query="backlight"), *_lookup("HassTurnOff", result="Done", call_id="t2", name="backlight")]),
        # The name found a device.
        ("Turn off backlight.", _lookup("search_entities", result="- light.backlight — Backlight @ Office", query="backlight")),
        # Not a command.
        ("What is the backlight?", _lookup("search_entities", query="backlight")),
    ],
)
def test_other_turns_are_not_remembered(message, tool_msgs) -> None:
    orch = _orch()
    orch._note_device_question(message, tool_msgs, "c1", "sat")
    assert orch._as_device_answer("Bed right?", "c1", "sat", "en") == "Bed right?"


def test_a_late_answer_is_its_own_message() -> None:
    orch = _orch()
    orch._device_asked = {"sat": ("Turn off backlight.", "backlight", time.monotonic() - 120)}
    assert orch._as_device_answer("Bed right?", "c1", "sat", "en") == "Bed right?"


def test_never_mind_cancels() -> None:
    orch = _orch()
    orch._device_asked = {"sat": ("Turn off backlight.", "backlight", time.monotonic())}
    assert orch._as_device_answer("Never mind.", "c1", "sat", "en") == "Never mind."


def test_a_new_command_is_not_rewritten() -> None:
    orch = _orch()
    orch._device_asked = {"sat": ("Turn off backlight.", "backlight", time.monotonic())}
    assert orch._as_device_answer("Turn on the kitchen light.", "c1", "sat", "en") == (
        "Turn on the kitchen light."
    )


async def test_the_answer_reaches_the_model_as_the_whole_command() -> None:
    from .test_tool_switches import _text

    orch = _orch()
    orch._device_asked = {"sat": ("Turn off backlight.", "backlight", time.monotonic())}
    orch._provider.async_chat = AsyncMock(side_effect=[_text("Done."), _text("Done.")])
    await orch.async_process("Bed right?", "c-bed", "en", device_id="sat")
    users = [m["content"] for m in orch._context_mgr.get_history("c-bed") if m.get("role") == "user"]
    assert users[0] == "Turn off Bed right."
