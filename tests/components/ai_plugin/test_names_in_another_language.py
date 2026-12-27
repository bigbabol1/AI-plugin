"""An unknown room or device named in another language, and what is said after a failed change."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from .test_conversation import _voice_orch_with_intent  # noqa: F401  isort: skip (stubs HA first)

from custom_components.ai_plugin.orchestrator.core import failed_last
from custom_components.ai_plugin.orchestrator.grounding import (
    _claims_undone_action,
    claims_change_made,
)
from custom_components.ai_plugin.providers import OK_KEY, ToolCall, tool_ok
from custom_components.ai_plugin.tools.ha_local.formatting import not_done, unknown_area

BOTH = "Mach im Büro das Licht aus und sag mir, wie warm es draußen ist"


def _areas(*names: str):
    return SimpleNamespace(async_list_areas=lambda: [SimpleNamespace(name=n) for n in names])


def _turn(*results: tuple[str, bool]) -> list[dict]:
    out: list[dict] = []
    for i, (name, ok) in enumerate(results):
        out.append({"role": "assistant", "tool_calls": [{"id": str(i), "function": {"name": name, "arguments": "{}"}}]})
        out.append({"role": "tool", "tool_call_id": str(i), "content": "x", OK_KEY: ok})
    return out


def test_an_unknown_area_names_the_rooms_and_counts_as_failed() -> None:
    result = unknown_area("Büro", _areas("Office", "Kitchen"))
    assert result.startswith("Unknown area 'Büro'. Nothing was changed.")
    assert "Kitchen, Office" in result
    assert not tool_ok(result)


def test_an_unknown_area_in_a_home_without_areas() -> None:
    assert unknown_area("Büro", _areas()) == "Unknown area 'Büro'. No areas are defined."


def test_a_refusal_in_plain_words_is_no_success() -> None:
    assert not tool_ok(not_done("No exposed light in Kitchen."))


@pytest.mark.parametrize("reply", [
    "Das Licht im Büro wurde ausgeschaltet und es sind aktuell 4,5 Grad draußen.",
    "Das Licht im Büro ist ausgeschaltet und es sind aktuell 4,5 Grad draußen.",
    "Das Licht im Büro ist jetzt aus.",
    "Ich habe das Licht im Büro ausgeschaltet.",
    "The office lights have been turned off.",
    "The office lights are now off.",
    "De lamp is nu uit.",
    "La lumière est éteinte.",
    "La luz está ahora apagada.",
    "A luz foi desligada.",
    "Światło zostało wyłączone.",
])
def test_a_confirmed_change_that_failed_is_caught(reply: str) -> None:
    assert _claims_undone_action(BOTH, reply, _turn(("set_area_state", False), ("list_entities", True)))


@pytest.mark.parametrize("reply", [
    "Das Licht in der Garage konnte nicht eingeschaltet werden, da dieser Raum nicht existiert.",
    "Es gibt keinen Raum namens Garage, aber es ist draußen 4,5 Grad warm.",
    "Das Licht im Büro ist schon ausgeschaltet.",
    "There is no office, so no lights were turned off.",
    "The office light is already off.",
    "Draußen sind es 4,5 Grad.",
])
def test_an_honest_reply_after_a_failed_change_stays(reply: str) -> None:
    assert not _claims_undone_action(BOTH, reply, _turn(("set_area_state", False)))


def test_a_change_that_worked_in_the_end_is_confirmed() -> None:
    msgs = _turn(("set_area_state", False), ("list_areas", True), ("set_area_state", True))
    assert not _claims_undone_action(BOTH, "Das Licht im Büro ist jetzt aus.", msgs)


def test_a_state_told_without_any_change_is_no_claim() -> None:
    reply = "Das Licht im Büro wurde ausgeschaltet."
    assert claims_change_made(reply)
    assert not _claims_undone_action("Wann ging das Licht aus?", reply, [])
    assert not _claims_undone_action(BOTH, reply, _turn(("list_entities", True)))


def test_failed_results_go_last_and_the_rest_keeps_its_order() -> None:
    msgs = _turn(("set_area_state", False), ("list_entities", True), ("read_calendar", True))
    bad = msgs[1]
    shared = list(msgs)
    failed_last(msgs, {id(bad)})
    assert msgs[-1] is bad
    assert [m for m in msgs if m is not bad] == [m for m in shared if m is not bad]


def test_nothing_failed_nothing_moves() -> None:
    msgs = _turn(("set_area_state", True), ("list_entities", True))
    before = list(msgs)
    failed_last(msgs, set())
    assert msgs == before


async def test_the_model_reads_the_failure_last() -> None:
    from .test_repeated_lookup import _orch

    orch, _ran = _orch([])
    # Real ToolCalls: they record whether the call worked.
    orch._provider.async_chat = AsyncMock(side_effect=[
        SimpleNamespace(has_tool_calls=True, reply_text=lambda: "", tool_calls=[
            ToolCall(id="a", name="set_area_state", arguments={"area": "Büro"}),
            ToolCall(id="b", name="list_entities", arguments={"domain": "weather"}),
        ]),
        SimpleNamespace(has_tool_calls=False, reply_text=lambda: "Done.", tool_calls=[]),
    ])

    async def _dispatch(name, arguments, *a, **kw):
        return not_done("Unknown area 'Büro'.") if name == "set_area_state" else "weather: 4.5"

    orch._dispatch_tool = _dispatch
    sent = [{"role": "user", "content": BOTH}]
    _reply, history = await orch._tool_loop(sent, [])
    for msgs in (sent, history):
        results = [(m["tool_call_id"], m["content"]) for m in msgs if m["role"] == "tool"]
        assert results == [("b", "weather: 4.5"), ("a", "Unknown area 'Büro'.")]
