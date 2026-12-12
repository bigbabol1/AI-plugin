"""Whether a tool call worked is recorded at dispatch, not read from its text."""

from __future__ import annotations

from unittest.mock import AsyncMock

from .test_conversation import _voice_orch_with_intent  # isort: skip (stubs HA first)

from custom_components.ai_plugin.orchestrator.grounding import (
    _list_write_landed,
    _no_write_landed,
)
from custom_components.ai_plugin.providers import (
    OK_KEY,
    ToolCall,
    ToolResult,
    tool_ok,
    wire_messages,
)
from custom_components.ai_plugin.providers.openai_compat import OpenAICompatProvider


def _turn(name: str, content: str, ok: bool | None = None) -> list[dict]:
    call = ToolCall(id="t1", name=name, arguments={})
    result = call.to_tool_result_message(content)
    if ok is not None:
        result[OK_KEY] = ok
    return [call.to_assistant_message(), result]


def test_the_result_message_records_the_outcome() -> None:
    call = ToolCall(id="t1", name="HassTurnOn", arguments={})
    assert call.to_tool_result_message("Done")[OK_KEY] is True
    assert call.to_tool_result_message("[Tool failed]")[OK_KEY] is False
    assert call.to_tool_result_message(ToolResult("[first failed]\nok", ok=True))[OK_KEY] is True


def test_tool_ok_reads_a_tool_result_or_text() -> None:
    assert tool_ok(ToolResult("[x]", ok=True)) is True
    assert tool_ok(ToolResult("fine", ok=False)) is False
    assert tool_ok("[Not set: no time]") is False
    assert tool_ok("Reminder set.") is True


def test_the_checks_read_the_recorded_outcome() -> None:
    # Text that looks like a failure, but the dispatch said it worked.
    assert _list_write_landed(_turn("HassListAddItem", "[item 1 failed]\nok", ok=True))
    assert not _no_write_landed(_turn("HassListAddItem", "[item 1 failed]\nok", ok=True))
    # And the other way round.
    assert not _list_write_landed(_turn("HassListAddItem", "Done", ok=False))


def test_history_without_the_outcome_falls_back_to_the_text() -> None:
    msgs = _turn("HassListAddItem", "[failed]")
    del msgs[1][OK_KEY]
    assert not _list_write_landed(msgs)
    msgs = _turn("HassListAddItem", "Done")
    del msgs[1][OK_KEY]
    assert _list_write_landed(msgs)


def test_the_outcome_never_reaches_a_model_server() -> None:
    msgs = [{"role": "user", "content": "hi"}, *_turn("HassTurnOn", "Done")]
    assert all(OK_KEY not in m for m in wire_messages(msgs))
    assert OK_KEY in msgs[2]  # the turn's own copy keeps it

    provider = OpenAICompatProvider.__new__(OpenAICompatProvider)
    provider._model = "m"
    provider._temperature = provider._top_p = None
    provider._reply_limit = lambda max_tokens: None
    provider._enable_thinking = False
    body = provider._openai_payload(msgs, None, None)
    assert all(OK_KEY not in m for m in body["messages"])
    assert all(OK_KEY not in m for m in OpenAICompatProvider._messages_for_ollama(msgs))


async def test_several_items_count_as_added_when_any_went_on() -> None:
    orch = _voice_orch_with_intent("HassListAddItem", "unused")
    orch._hass = None
    orch._mcp.call_tool = AsyncMock(side_effect=["[Tool 'HassListAddItem' failed]", "ok"])
    orch._ha_local = None
    result = await orch._dispatch_tool(
        "HassListAddItem", {"name": "Shopping list", "item": "milk, eggs"},
        None, True, "put milk and eggs on the shopping list",
    )
    assert str(result).startswith("[")
    assert tool_ok(result) is True
    assert orch._mcp.call_tool.await_count == 2
