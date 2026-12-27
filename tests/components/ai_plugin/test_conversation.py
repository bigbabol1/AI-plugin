"""Tests for the AI Plugin conversation entity and orchestrator."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from homeassistant.core import HomeAssistant

from custom_components.ai_plugin.const import (
    CONF_BASE_URL,
    CONF_MODEL,
    CONF_VOICE_MODE,
    SYSTEM_PROMPT_DEFAULT,
    SYSTEM_PROMPT_VOICE,
)
from custom_components.ai_plugin.exceptions import OrchestratorError
from custom_components.ai_plugin.orchestrator import Orchestrator


def _make_mock_entry(options: dict | None = None) -> MagicMock:
    """Build a minimal mock ConfigEntry."""
    entry = MagicMock()
    entry.entry_id = "test-entry-id"
    entry.title = "AI Plugin (llama3.2:3b)"
    entry.options = options or {
        CONF_BASE_URL: "http://localhost:11434/v1",
        CONF_MODEL: "llama3.2:3b",
    }
    return entry


def _baseline_orch(entry=None) -> Orchestrator:
    """Build a bare Orchestrator with all attributes async_process touches."""
    from custom_components.ai_plugin.context_manager import ContextManager

    orch = Orchestrator.__new__(Orchestrator)
    orch._entry = entry or _make_mock_entry()
    orch._context_mgr = ContextManager(max_tokens=8192)
    orch._summarization_enabled = False
    orch._prune_schemas = False
    orch._bg_tasks = set()
    orch._mcp = None
    orch._memory = None
    orch._max_tool_iterations = 5
    orch._web_search = None
    orch._browse_url = None
    orch._ha_local = None
    orch._last_entities = {}
    orch._conv_locks = {}
    loc = MagicMock()
    loc.async_resolve = AsyncMock(return_value={})
    orch._location = loc
    return orch


# ══════════════════════════════════════════════════════════════════════════════
# Orchestrator: system prompt selection
# ══════════════════════════════════════════════════════════════════════════════


async def test_system_prompt_default() -> None:
    """Default system prompt is returned when no custom prompt and voice=False."""
    orch = _baseline_orch()
    prompt = await orch._build_system_prompt(voice_mode=False)
    assert prompt == SYSTEM_PROMPT_DEFAULT


async def test_system_prompt_voice() -> None:
    """Voice system prompt is returned when voice_mode=True and no custom prompt."""
    orch = _baseline_orch()
    prompt = await orch._build_system_prompt(voice_mode=True)
    assert prompt == SYSTEM_PROMPT_VOICE


async def test_system_prompt_custom_appended_to_voice() -> None:
    """Custom instructions are appended after the voice base prompt."""
    entry = _make_mock_entry(
        options={
            CONF_BASE_URL: "http://localhost:11434/v1",
            CONF_MODEL: "llama3.2:3b",
            "system_prompt": "You are a pirate.",
            CONF_VOICE_MODE: True,
        }
    )
    orch = _baseline_orch(entry)
    prompt = await orch._build_system_prompt(voice_mode=True)
    assert prompt == f"{SYSTEM_PROMPT_VOICE}\n\nYou are a pirate."


async def test_system_prompt_custom_appended_to_default() -> None:
    """Custom instructions are appended after the default base prompt."""
    entry = _make_mock_entry(
        options={
            CONF_BASE_URL: "http://localhost:11434/v1",
            CONF_MODEL: "llama3.2:3b",
            "system_prompt": "You are a pirate.",
        }
    )
    orch = _baseline_orch(entry)
    prompt = await orch._build_system_prompt(voice_mode=False)
    assert prompt == f"{SYSTEM_PROMPT_DEFAULT}\n\nYou are a pirate."


# ══════════════════════════════════════════════════════════════════════════════
# Orchestrator: process
# ══════════════════════════════════════════════════════════════════════════════


async def test_process_happy_path() -> None:
    """async_process returns the provider reply and stores history."""
    orch = _baseline_orch()

    mock_provider = MagicMock()
    mock_provider.async_complete = AsyncMock(return_value="Lights are on.")
    orch._provider = mock_provider

    reply = await orch.async_process(
        message="Turn on the lights",
        conversation_id="conv-abc",
        language="en",
    )

    assert reply == "Lights are on."
    hist = orch._context_mgr.get_history("conv-abc")
    assert len(hist) == 2
    assert hist[0] == {"role": "user", "content": "Turn on the lights"}
    assert hist[1] == {"role": "assistant", "content": "Lights are on."}


async def test_process_multi_turn_maintains_history() -> None:
    """Multi-turn conversation accumulates history correctly."""
    orch = _baseline_orch()

    responses = ["Hello!", "The temperature is 72°F."]
    call_count = 0

    async def mock_complete(messages):
        nonlocal call_count
        result = responses[call_count]
        call_count += 1
        return result

    mock_provider = MagicMock()
    mock_provider.async_complete = mock_complete
    orch._provider = mock_provider

    await orch.async_process("Hi", "conv-1", "en")
    await orch.async_process("What's the temperature?", "conv-1", "en")

    history = orch._context_mgr.get_history("conv-1")
    assert len(history) == 4  # 2 user + 2 assistant
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"
    assert history[2]["role"] == "user"
    assert history[3]["role"] == "assistant"


async def test_process_isolates_conversation_ids() -> None:
    """Different conversation_ids maintain separate histories."""
    orch = _baseline_orch()

    mock_provider = MagicMock()
    mock_provider.async_complete = AsyncMock(return_value="Reply")
    orch._provider = mock_provider

    await orch.async_process("Hello from conv A", "conv-a", "en")
    await orch.async_process("Hello from conv B", "conv-b", "en")

    assert len(orch._context_mgr.get_history("conv-a")) == 2
    assert len(orch._context_mgr.get_history("conv-b")) == 2
    assert orch._context_mgr.get_history("conv-a")[0]["content"] == "Hello from conv A"
    assert orch._context_mgr.get_history("conv-b")[0]["content"] == "Hello from conv B"


async def test_process_propagates_orchestrator_error() -> None:
    """OrchestratorError from provider propagates out of async_process."""
    orch = _baseline_orch()

    mock_provider = MagicMock()
    mock_provider.async_complete = AsyncMock(
        side_effect=OrchestratorError("Provider down")
    )
    orch._provider = mock_provider

    with pytest.raises(OrchestratorError, match="Provider down"):
        await orch.async_process("Hello", "conv-1", "en")


# ══════════════════════════════════════════════════════════════════════════════
# Orchestrator: tool calling loop
# ══════════════════════════════════════════════════════════════════════════════


def _make_orch_with_mcp(mock_mcp, mock_provider):
    """Helper: build a minimal Orchestrator with MCP and provider pre-wired."""
    orch = _baseline_orch()
    orch._mcp = mock_mcp
    orch._provider = mock_provider
    return orch


async def test_tool_loop_single_tool_call() -> None:
    """Tool loop executes one tool call and returns the final text reply."""
    from custom_components.ai_plugin.providers import ChatResponse, ToolCall

    tool_call = ToolCall(id="c1", name="get_time", arguments={})
    responses = [
        ChatResponse(content=None, tool_calls=[tool_call]),   # first: tool call
        ChatResponse(content="It is 22:00.", tool_calls=[]),  # second: final answer
    ]
    call_count = 0

    async def mock_chat(messages, tools=None):
        nonlocal call_count
        r = responses[call_count]
        call_count += 1
        return r

    mock_provider = MagicMock()
    mock_provider.async_chat = mock_chat

    mock_mcp = MagicMock()
    mock_mcp.get_tool_schemas = MagicMock(return_value=[{"type": "function", "function": {"name": "get_time"}}])
    mock_mcp.call_tool = AsyncMock(return_value="22:00")

    orch = _make_orch_with_mcp(mock_mcp, mock_provider)
    reply = await orch.async_process("What time is it?", "c", "en")

    assert reply == "It is 22:00."
    mock_mcp.call_tool.assert_awaited_once_with("get_time", {}, device_id=None, user_id=None)


async def test_process_with_summarization_enabled() -> None:
    """When summarization is enabled, summarize_if_needed is called."""
    orch = _baseline_orch()
    orch._summarization_enabled = True

    mock_provider = MagicMock()
    mock_provider.async_complete = AsyncMock(return_value="Summarized reply.")
    orch._provider = mock_provider

    # Patch summarize_if_needed to verify it's called. Since v0.9.27 it
    # runs post-reply in a background task — drain it before asserting.
    import asyncio as _aio

    with patch.object(
        orch._context_mgr, "summarize_if_needed", new_callable=AsyncMock
    ) as mock_summarize:
        reply = await orch.async_process("Hello", "conv-sum", "en")
        if orch._bg_tasks:
            await _aio.gather(*orch._bg_tasks)

    assert reply == "Summarized reply."
    mock_summarize.assert_awaited_once()


async def test_dispatch_tool_no_handler_returns_unavailable_message() -> None:
    """_dispatch_tool returns unavailable message when no MCP and no web_search."""
    orch = _baseline_orch()
    result = await orch._dispatch_tool("unknown_tool", {"arg": "value"})

    assert "unavailable" in result
    assert "unknown_tool" in result


async def test_async_close_delegates_to_provider() -> None:
    """async_close calls provider.async_close."""
    orch = _baseline_orch()

    mock_provider = MagicMock()
    mock_provider.async_close = AsyncMock()
    orch._provider = mock_provider

    await orch.async_close()

    mock_provider.async_close.assert_awaited_once()


async def test_tool_loop_max_iterations_appends_note() -> None:
    """When max_tool_iterations is reached, a note is appended to the reply."""
    from custom_components.ai_plugin.providers import ChatResponse, ToolCall

    async def always_tool_call(messages, tools=None):
        return ChatResponse(
            content="partial",
            tool_calls=[ToolCall(id="x", name="loop_tool", arguments={})],
        )

    mock_provider = MagicMock()
    mock_provider.async_chat = always_tool_call

    mock_mcp = MagicMock()
    mock_mcp.get_tool_schemas = MagicMock(return_value=[{"type": "function", "function": {"name": "loop_tool"}}])
    mock_mcp.call_tool = AsyncMock(return_value="result")

    orch = _make_orch_with_mcp(mock_mcp, mock_provider)
    orch._max_tool_iterations = 2
    reply = await orch.async_process("Loop forever", "c", "en")

    assert reply.endswith("I haven't finished yet. Would you like me to keep trying?")


async def test_tool_limit_keeps_the_partial_answer_and_adds_no_continuation_state() -> None:
    """The question is only text: the reply keeps what the model wrote, and the
    turn leaves nothing behind for a later "yes" except the normal history."""
    from custom_components.ai_plugin.providers import ChatResponse, ToolCall

    async def always_tool_call(*args, **kwargs):
        return ChatResponse(
            content="Checked the kitchen so far.",
            tool_calls=[ToolCall(id="x", name="loop_tool", arguments={})],
        )

    mock_provider = MagicMock()
    mock_provider.async_chat = always_tool_call
    mock_mcp = MagicMock()
    mock_mcp.get_tool_schemas = MagicMock(
        return_value=[{"type": "function", "function": {"name": "loop_tool"}}]
    )
    mock_mcp.call_tool = AsyncMock(return_value="result")
    orch = _make_orch_with_mcp(mock_mcp, mock_provider)
    orch._max_tool_iterations = 2
    reply = await orch.async_process("Loop forever", "c", "en")

    assert reply.startswith("Checked the kitchen so far.")
    assert not [n for n in vars(orch) if "limit" in n or "resume" in n or "continu" in n]


def _limit_script_orch(script, tool_names, *, voice=False, result="OK"):
    """An orchestrator whose model is ``script(messages)`` (a str is a reply, a
    tuple names a tool to call) and whose tool limit is 2 calls. Returns it with
    the tool calls made."""
    from custom_components.ai_plugin.providers import ChatResponse, ToolCall

    tool_calls: list = []

    async def chat(messages, tools=None, **kwargs):
        reply = script(messages)
        if isinstance(reply, str):
            return ChatResponse(content=reply, tool_calls=[])
        return ChatResponse(
            content="Partial.", tool_calls=[ToolCall(id="x", name=reply[0], arguments={})]
        )

    async def call_tool(name, args, **kwargs):
        tool_calls.append(name)
        return result

    provider = MagicMock()
    provider.async_chat = chat
    mcp = MagicMock()
    mcp.get_tool_schemas = MagicMock(
        return_value=[{"type": "function", "function": {"name": n}} for n in tool_names]
    )
    mcp.call_tool = call_tool
    orch = _make_orch_with_mcp(mcp, provider)
    orch._max_tool_iterations = 2
    if voice:
        orch._is_voice_device = lambda device_id: True
    return orch, tool_calls


def _asks_to_continue(reply: str) -> bool:
    from custom_components.ai_plugin.i18n import L

    return reply.endswith(L.template("note_tool_limit", "en")) and reply.endswith("?")


@pytest.mark.parametrize(
    ("message", "result", "retry_marker", "loop"),
    [
        # 5e: a command with no actuator call would be retried with the actuators.
        ("Turn on the light", "OK", "ACTION command", "HassGetState"),
        # 5b: a state-set question without list_entities.
        ("Which lights are on?", "OK", "You did NOT call", "HassGetState"),
        # 5c: a get_entity miss is retried with search_entities.
        ("How warm is the bedroom", "No entity matches 'bedroom'.", "returned no match",
         "get_entity"),
        # 5f: a list request with no list write.
        ("Add milk to the shopping list", "OK", "CALL HassListAddItem now", "HassGetState"),
    ],
)
async def test_tool_limit_in_the_first_loop_runs_no_retry_and_asks(
    message, result, retry_marker, loop
) -> None:
    """The first loop ran out of calls. Each grounding retry would run more
    tools (turn the light on, write the list) after the limit: none may start,
    and the question ends the reply."""
    seen_retry: list = []

    def script(messages):
        if any(retry_marker in str(m.get("content")) for m in messages):
            seen_retry.append(True)
            return ("HassTurnOn",)
        return (loop,)

    orch, tool_calls = _limit_script_orch(
        script,
        (loop, "list_entities", "search_entities", "HassTurnOn", "HassListAddItem"),
        result=result,
    )
    reply = await orch.async_process(message, "c", "en")

    assert seen_retry == []
    assert tool_calls == [loop, loop]
    assert reply.startswith("Partial.")
    assert _asks_to_continue(reply)


async def test_tool_limit_runs_no_music_retry_and_asks() -> None:
    """The music retry (5g) asks for play_music once more: after the limit
    that is a tool run too, however the reply reads."""
    seen_retry: list = []

    def script(messages):
        if any("You told the user you would play music" in str(m.get("content")) for m in messages):
            seen_retry.append(True)
            return ("play_music",)
        return ("loop_tool",)

    orch, tool_calls = _limit_script_orch(script, ("loop_tool", "play_music"))
    # A tool of the home's own, not one the user brought (which keeps 5g out).
    orch._brought_tool_ran = lambda tool_msgs: False
    with patch(
        "custom_components.ai_plugin.orchestrator.core.promises_music_in_vain",
        return_value=True,
    ):
        reply = await orch.async_process("Play some music", "c", "en")

    assert seen_retry == []
    assert tool_calls == ["loop_tool", "loop_tool"]
    assert _asks_to_continue(reply)


async def test_tool_limit_in_the_music_retry_asks() -> None:
    """The retry itself ran out of calls: what it played stays, and the
    question still ends the reply."""
    def script(messages):
        if any("You told the user you would play music" in str(m.get("content")) for m in messages):
            return ("play_music",)
        return "I'll put some music on for you."

    orch, tool_calls = _limit_script_orch(script, ("play_music",))
    with patch(
        "custom_components.ai_plugin.orchestrator.core.promises_music_in_vain",
        return_value=True,
    ):
        reply = await orch.async_process("Play some music", "c", "en")

    assert tool_calls == ["play_music", "play_music"]
    assert _asks_to_continue(reply)


async def test_tool_limit_question_uses_the_own_wording_from_the_options() -> None:
    """A wording set in the options replaces the translated question, in every
    language; blank or unusable values keep the translated one."""
    for options, expected in (
        ({"tool_limit_text": "  Not done,   try again? "}, "Not done, try again?"),
        ({"tool_limit_text": "   "}, "I haven't finished yet. Would you like me to keep trying?"),
        ({"tool_limit_text": 5}, "I haven't finished yet. Would you like me to keep trying?"),
    ):
        orch, _ = _limit_script_orch(lambda messages: ("loop_tool",), ("loop_tool",))
        orch._entry = _make_mock_entry(options)
        reply = await orch.async_process("Loop forever", "c", "en")
        assert reply.endswith(expected), (options, reply)
        assert reply.startswith("Partial.")

    orch, _ = _limit_script_orch(lambda messages: ("loop_tool",), ("loop_tool",))
    orch._entry = _make_mock_entry({"tool_limit_text": "Nicht fertig, weiter?"})
    reply = await orch.async_process("Loop forever", "c", "de")
    assert reply.endswith("Nicht fertig, weiter?")


async def test_tool_limit_of_zero_runs_no_forced_search_and_asks() -> None:
    """With no tool call allowed at all, the web search that 5d would force
    (it needs a turn with no tool call) is a tool run after the limit."""
    orch, tool_calls = _limit_script_orch(lambda m: ("loop_tool",), ("loop_tool",))
    orch._max_tool_iterations = 0
    search = MagicMock()
    search.async_search = AsyncMock(return_value="results")
    orch._web_search = search
    reply = await orch.async_process("What is the news today in Berlin?", "c", "en")

    search.async_search.assert_not_awaited()
    assert tool_calls == []
    assert _asks_to_continue(reply)


async def test_tool_limit_question_reaches_a_streaming_voice_pipeline() -> None:
    """On a streamed turn, sentences may already have gone out; the question
    must still be delivered through the stream, and last."""
    from custom_components.ai_plugin.providers import ChatResponse, ToolCall

    orch, tool_calls = _limit_script_orch(lambda m: ("loop_tool",), ("loop_tool",), voice=True)

    async def stream(messages, tools=None, on_delta=None, **kwargs):
        on_delta("Let me look. Still looking, ")
        on_delta("one moment.")
        return ChatResponse(
            content="Let me look. Still looking, one moment.",
            tool_calls=[ToolCall(id="x", name="loop_tool", arguments={})],
        )

    orch._provider.async_chat_stream = stream
    got: list[str] = []
    reply = await orch.async_process("Tell me a story", "c", "en", on_delta=got.append)

    assert tool_calls == ["loop_tool", "loop_tool"]
    assert _asks_to_continue(reply)
    spoken = " ".join("".join(got).split())
    assert spoken.endswith(" ".join(reply.split()[-10:]))
    assert "Would you like me to keep trying?" in spoken


def _orch_with_a_reminder_to_replace(*, hit_limit: bool):
    """An orchestrator with one reminder already scheduled, whose model sets a
    corrected one with ``loop_tool``. With ``hit_limit`` the loop never ends;
    otherwise the model says what it did after one call."""
    from datetime import UTC, datetime, timedelta

    from custom_components.ai_plugin.scheduler import Job

    due = datetime(2026, 12, 20, 15, 0, tzinfo=UTC)
    old = Job(id="old", kind="reminder", due=due, text="Dentist", person_id="person.anna")
    new = Job(
        id="new", kind="reminder", due=due + timedelta(minutes=30), text="Dentist",
        person_id="person.anna",
    )
    jobs = [old]
    scheduler = MagicMock()
    scheduler.async_handle_spoken = AsyncMock(return_value=None)
    scheduler.jobs = lambda: list(jobs)
    scheduler.async_cancel = AsyncMock()

    def script(messages):
        if hit_limit or not any(m.get("role") == "tool" for m in messages):
            return ("loop_tool",)
        return "I've updated the reminder to 15:30."

    orch, tool_calls = _limit_script_orch(script, ("loop_tool",))
    real_call = orch._mcp.call_tool

    async def call_tool(name, args, **kwargs):
        if new not in jobs:
            jobs.append(new)
        return await real_call(name, args, **kwargs)

    orch._mcp.call_tool = call_tool
    orch._scheduler = scheduler
    return orch, scheduler


async def test_a_finished_turn_still_cancels_the_reminder_it_replaced() -> None:
    """The control: without the limit, the old reminder is cancelled as before."""
    orch, scheduler = _orch_with_a_reminder_to_replace(hit_limit=False)
    reply = await orch.async_process("Actually make it 15:30", "c", "en")

    scheduler.async_cancel.assert_awaited_once()
    assert [j.id for j in scheduler.async_cancel.await_args.args[0]] == ["old"]
    assert not _asks_to_continue(reply)


async def test_tool_limit_does_not_cancel_the_reminder_it_may_replace() -> None:
    """A turn cut short must not delete the user's earlier reminder on a guess:
    the old one stays, the reply says both may go off, and the question is last."""
    from custom_components.ai_plugin.i18n import L

    orch, scheduler = _orch_with_a_reminder_to_replace(hit_limit=True)
    reply = await orch.async_process("Actually make it 15:30", "c", "en")

    scheduler.async_cancel.assert_not_awaited()
    assert L.template("schedule_old_kept", "en") in reply
    assert _asks_to_continue(reply)
    assert reply.index(L.template("schedule_old_kept", "en")) < reply.index("I haven't finished yet.")
    assert "schedule_old_kept" in orch.last_turn["safeguards"]
    assert _asks_to_continue(orch._context_mgr.get_history("c")[-1]["content"])


async def test_tool_limit_without_a_replaceable_reminder_adds_no_schedule_note() -> None:
    from custom_components.ai_plugin.i18n import L

    orch, scheduler = _orch_with_a_reminder_to_replace(hit_limit=True)
    reply = await orch.async_process("Also remind me an hour before", "c", "en")

    scheduler.async_cancel.assert_not_awaited()
    assert L.template("schedule_old_kept", "en") not in reply
    assert _asks_to_continue(reply)


async def test_tool_limit_in_the_action_retry_asks() -> None:
    """The model narrates, the action retry runs, and it runs out of calls."""

    def script(messages):
        if "ACTION command" in str(messages[-1].get("content")) or any(
            "ACTION command" in str(m.get("content")) for m in messages
        ):
            return ("loop_tool",)
        return "I'll turn it on."

    orch, tool_calls = _limit_script_orch(script, ("loop_tool", "HassTurnOn"))
    reply = await orch.async_process("Turn on the light", "c", "en")

    assert tool_calls == ["loop_tool", "loop_tool"]
    assert "HassTurnOn" not in tool_calls
    assert _asks_to_continue(reply)
    assert "I'll turn it on" not in reply


async def test_tool_limit_in_the_state_set_retry_asks_and_nothing_follows() -> None:
    def script(messages):
        if any("You did NOT call" in str(m.get("content")) for m in messages):
            return ("loop_tool",)
        return "Two lights are on."

    orch, tool_calls = _limit_script_orch(script, ("loop_tool", "list_entities"))
    reply = await orch.async_process("Which lights are on?", "c", "en")

    assert tool_calls == ["loop_tool", "loop_tool"]
    assert _asks_to_continue(reply)


async def test_tool_limit_in_the_list_retry_asks_after_the_write_it_made() -> None:
    def script(messages):
        if any("CALL HassListAddItem now" in str(m.get("content")) for m in messages):
            return ("HassListAddItem",)
        return "I've added the milk."

    orch, tool_calls = _limit_script_orch(script, ("HassListAddItem",))
    reply = await orch.async_process("Add milk to the shopping list", "c", "en")

    assert tool_calls == ["HassListAddItem", "HassListAddItem"]
    assert _asks_to_continue(reply)


async def test_tool_limit_after_an_action_is_not_silenced_on_a_satellite() -> None:
    """The light came on, which on a satellite is normally the whole answer. The
    limit was hit, so the question must still be spoken."""
    orch, tool_calls = _limit_script_orch(
        lambda messages: ("HassTurnOn",),
        ("HassTurnOn",),
        voice=True,
        result='{"response_type": "action_done"}',
    )
    reply = await orch.async_process("Turn on the light", "c", "en")

    assert tool_calls == ["HassTurnOn", "HassTurnOn"]
    assert reply != ""
    assert _asks_to_continue(reply)
    # What the user is asked is also what history keeps.
    assert _asks_to_continue(orch._context_mgr.get_history("c")[-1]["content"])


async def test_tool_limit_question_survives_a_claim_check() -> None:
    """The actuator failed, so the check rewrites the model's "I've turned it
    on". The question must still end the reply."""
    from custom_components.ai_plugin.i18n import L
    from custom_components.ai_plugin.providers import ChatResponse, ToolCall

    orch, _ = _limit_script_orch(
        lambda m: ("HassTurnOn",), ("HassTurnOn",), result="[Not done: no such light]"
    )

    async def chat(messages, tools=None, **kwargs):
        return ChatResponse(
            content="I've turned on the light.",
            tool_calls=[ToolCall(id="x", name="HassTurnOn", arguments={})],
        )

    orch._provider.async_chat = chat
    reply = await orch.async_process("Turn on the light", "c", "en")

    assert "I've turned on" not in reply
    assert L.template("err_action_failed", "en") in reply
    assert _asks_to_continue(reply)


async def test_no_tools_skips_tool_loop() -> None:
    """When MCP has no tools, async_complete is used directly."""
    mock_provider = MagicMock()
    mock_provider.async_complete = AsyncMock(return_value="Direct reply.")
    mock_provider.async_chat = AsyncMock()

    mock_mcp = MagicMock()
    mock_mcp.get_tool_schemas = MagicMock(return_value=[])  # empty = no tools

    orch = _make_orch_with_mcp(mock_mcp, mock_provider)
    reply = await orch.async_process("Hello", "c", "en")

    assert reply == "Direct reply."
    mock_provider.async_chat.assert_not_awaited()


# ══════════════════════════════════════════════════════════════════════════════
# Conversation entity: error handling
# ══════════════════════════════════════════════════════════════════════════════


async def test_conversation_entity_returns_graceful_reply_on_error(
    hass: HomeAssistant,
) -> None:
    """OrchestratorError is caught and a graceful string reply is returned."""
    from custom_components.ai_plugin.conversation import AIPluginConversationEntity

    entry = _make_mock_entry()
    entity = AIPluginConversationEntity.__new__(AIPluginConversationEntity)
    entity.hass = hass
    entity._entry = entry
    entity._attr_unique_id = "test"

    mock_orch = MagicMock()
    mock_orch.async_process = AsyncMock(
        side_effect=OrchestratorError("Connection refused")
    )
    entity._orchestrator = mock_orch

    from homeassistant.components.conversation import ConversationInput
    from homeassistant.core import Context

    user_input = ConversationInput(
        text="turn on lights",
        context=Context(),
        conversation_id="conv-1",
        device_id=None,
        language="en",
        agent_id=None,
    )
    result = await entity.async_process(user_input)

    # Should return a ConversationResult, not raise
    assert result is not None
    assert "Sorry" in result.response.speech["plain"]["speech"]


async def test_conversation_entity_passes_context_user_id_through(
    hass: HomeAssistant,
) -> None:
    """Context user_id is forwarded to the orchestrator verbatim."""
    from custom_components.ai_plugin.conversation import AIPluginConversationEntity

    entry = _make_mock_entry(
        options={
            CONF_BASE_URL: "http://localhost:11434/v1",
            CONF_MODEL: "llama3.2:3b",
        }
    )
    entity = AIPluginConversationEntity.__new__(AIPluginConversationEntity)
    entity.hass = hass
    entity._entry = entry
    entity._attr_unique_id = "test"

    mock_orch = MagicMock()
    mock_orch.async_process = AsyncMock(return_value="ok")
    entity._orchestrator = mock_orch

    from homeassistant.components.conversation import ConversationInput
    from homeassistant.core import Context

    user_input = ConversationInput(
        text="hi",
        context=Context(user_id="real-typed-user"),
        conversation_id="conv-typed",
        device_id=None,
        language="en",
        agent_id=None,
    )
    await entity.async_process(user_input)

    kwargs = mock_orch.async_process.await_args.kwargs
    assert kwargs["user_id"] == "real-typed-user"


async def test_conversation_entity_anonymous_context_keeps_user_id_none(
    hass: HomeAssistant,
) -> None:
    """Voice Assist with no authenticated user stays anonymous (no fallback)."""
    from custom_components.ai_plugin.conversation import AIPluginConversationEntity

    entry = _make_mock_entry()
    entity = AIPluginConversationEntity.__new__(AIPluginConversationEntity)
    entity.hass = hass
    entity._entry = entry
    entity._attr_unique_id = "test"

    mock_orch = MagicMock()
    mock_orch.async_process = AsyncMock(return_value="ok")
    entity._orchestrator = mock_orch

    from homeassistant.components.conversation import ConversationInput
    from homeassistant.core import Context

    user_input = ConversationInput(
        text="hi",
        context=Context(),
        conversation_id="conv-voice",
        device_id="media_player.satellite",
        language="en",
        agent_id=None,
    )
    await entity.async_process(user_input)

    kwargs = mock_orch.async_process.await_args.kwargs
    assert kwargs["user_id"] is None


async def test_conversation_entity_will_remove_closes_orchestrator(
    hass: HomeAssistant,
) -> None:
    """async_will_remove_from_hass delegates to orchestrator.async_close."""
    from custom_components.ai_plugin.conversation import AIPluginConversationEntity

    entry = _make_mock_entry()
    entity = AIPluginConversationEntity.__new__(AIPluginConversationEntity)
    entity.hass = hass
    entity._entry = entry
    entity._attr_unique_id = "test"

    mock_orch = MagicMock()
    mock_orch.async_close = AsyncMock()
    entity._orchestrator = mock_orch

    await entity.async_will_remove_from_hass()

    mock_orch.async_close.assert_awaited_once()


# ── v0.9.27: cache-stable prompt layout ───────────────────────────────────────


async def test_volatile_context_injected_before_user_turn() -> None:
    """[LAST ACTION] rides in a late system message, not the prompt head,
    so the static system prompt stays byte-stable for prefix caching."""
    orch = _baseline_orch()
    orch._last_entities["conv-vol"] = "HassTurnOn(lamp → light.lamp @ kitchen)"

    captured: dict = {}

    async def _capture(messages):
        captured["messages"] = [dict(m) for m in messages]
        return "ok"

    mock_provider = MagicMock()
    mock_provider.async_complete = AsyncMock(side_effect=_capture)
    orch._provider = mock_provider

    reply = await orch.async_process("turn it off please", "conv-vol", "en")

    assert reply == "ok"
    msgs = captured["messages"]
    assert [m["role"] for m in msgs] == ["system", "system", "user"]
    assert "[LAST ACTION]" in msgs[1]["content"]
    # The tracked entity must ride in the volatile message, not the static
    # head (the head may *mention* [LAST ACTION] in its instructions).
    assert "light.lamp @ kitchen" in msgs[1]["content"]
    assert "light.lamp" not in msgs[0]["content"]


async def test_follow_up_request_extends_the_previous_one() -> None:
    """The context block stays in history where it was sent, so the next
    request repeats the previous one exactly and only the new turn has to be
    read. Dropped from history, it made every follow-up re-read the whole
    conversation (~1.1 s for one web search's worth, 2026-10-28)."""
    orch = _baseline_orch()
    orch._last_entities["conv-pfx"] = "HassTurnOn(lamp → light.lamp @ kitchen)"
    sent: list[list[dict]] = []

    async def _capture(messages):
        sent.append([dict(m) for m in messages])
        return f"reply {len(sent)}"

    orch._provider = MagicMock()
    orch._provider.async_complete = AsyncMock(side_effect=_capture)

    await orch.async_process("turn it off please", "conv-pfx", "en")
    orch._last_entities["conv-pfx"] = "HassTurnOff(lamp → light.lamp @ kitchen)"
    await orch.async_process("and the other one", "conv-pfx", "en")

    first, second = sent
    assert second[: len(first)] == first
    assert [m["role"] for m in second[len(first):]] == ["assistant", "system", "user"]
    assert "HassTurnOff" in second[-2]["content"]


async def test_no_volatile_block_means_no_extra_message() -> None:
    orch = _baseline_orch()

    captured: dict = {}

    async def _capture(messages):
        captured["messages"] = [dict(m) for m in messages]
        return "ok"

    mock_provider = MagicMock()
    mock_provider.async_complete = AsyncMock(side_effect=_capture)
    orch._provider = mock_provider

    await orch.async_process("hello", "conv-novol", "en")
    assert [m["role"] for m in captured["messages"]] == ["system", "user"]


# ── v0.9.28: kaomoji stripping ────────────────────────────────────────────────


def test_strip_emoji_removes_kaomoji() -> None:
    from custom_components.ai_plugin.orchestrator.textproc import _strip_emoji

    assert _strip_emoji("Sorry! (╯°□°）╯︵ ┻━┻") == "Sorry!"
    assert _strip_emoji("Nothing to cancel (・_・)") == "Nothing to cancel"
    assert _strip_emoji("shrug ¯\\_(ツ)_/¯ done") != ""  # must not crash
    # Said by gemma-4 on a voice satellite, 2026-10-26.
    assert _strip_emoji("It could crush a small car. ᕦ(ò_ó)ᕤ") == "It could crush a small car."
    for face in ("(T_T)", "(-_-)", "(>_<)", "(^^)", "(^o^)", "(^_^)"):
        assert _strip_emoji(f"Okay {face}") == "Okay", face
    assert _strip_emoji("Der Wecker ist gestellt. ⏰") == "Der Wecker ist gestellt."
    # The face goes first; its arms must not stay behind to be read out.
    assert _strip_emoji("Looking fabulous! ٩(◕‿◕)۶") == "Looking fabulous!"
    assert _strip_emoji("Looking fabulous! ٩۶") == "Looking fabulous!"
    # Live 2026-11-05: what gemma left behind, the second one spoken by TTS.
    assert _strip_emoji("You're very welcome! ٩ⅴ") == "You're very welcome!"
    assert _strip_emoji("You're very welcome! ⸜⸜") == "You're very welcome!"
    assert _strip_emoji("You're very welcome! ⸜(◕‿◕)⸝") == "You're very welcome!"
    # Live 2026-11-08: the arms of "٩(◕ᗜ◕̤)ﮩ", spoken and copied turn after turn.
    assert _strip_emoji("Hello! How can I help you today? ٩ﮩ") == "Hello! How can I help you today?"
    assert _strip_emoji("Hello there! ٩(◕ᗜ◕̤)ﮩ") == "Hello there!"
    assert _strip_emoji("Hello there! ٩ﮩ.") == "Hello there!"
    assert _strip_emoji("Hello there!٩ﮩ") == "Hello there!"
    assert _strip_emoji("Hello there! ٩ه") == "Hello there!"


def test_strip_emoji_removes_faces_whose_glyph_is_an_emoji() -> None:
    """gemma-4 replays, 2026-11-13: the emoji pass took the "⌐" first and
    "(‿ wed)" or "(‿c)" was spoken."""
    from custom_components.ai_plugin.orchestrator.textproc import _strip_emoji

    for face in ("(⌐‿ wed)", "(⌐‿⌓c)", "(⌐‿_⌐)", "(‘～`)", "ヽ(°o°l)o", "(⌐■_■)", "(｡•‿•｡)", "(🙂)", "(°o°)"):
        assert _strip_emoji(f"The walk is still on your calendar. {face}") == "The walk is still on your calendar.", face
    assert _strip_emoji("It is 21°C (feels like 18°C) today.") == "It is 21°C (feels like 18°C) today."
    assert _strip_emoji("Your tree (the big one 🎄 in the hall, by the window) is lit.") == "Your tree (the big one in the hall, by the window) is lit."
    assert _strip_emoji("猫は「ネコ」と読みます～ (ツ)") == "猫は「ネコ」と読みます～ (ツ)"


def test_strip_emoji_keeps_other_scripts() -> None:
    from custom_components.ai_plugin.orchestrator.textproc import _strip_emoji

    for text in (
        "مرحبا، الساعة ٩ الآن",
        "Hello in Arabic is مرحبا.",
        "The Japanese for cat is 猫.",
        "Привет, как дела?",
        "Es ist 21°C — schön, und „gut“ …",
    ):
        assert _strip_emoji(text) == text, text


def test_strip_emoji_preserves_degrees_and_parens() -> None:
    from custom_components.ai_plugin.orchestrator.textproc import _strip_emoji

    # In Arabic these are digits.
    assert _strip_emoji("الساعة ٩٥") == "الساعة ٩٥"
    assert _strip_emoji("समय ५ बजे है ।") == "समय ५ बजे है ।"
    # Ordinary typography and symbols stand on their own.
    assert _strip_emoji("Tea – or coffee … „gern“ « oui » ¿sí?") == "Tea – or coffee … „gern“ « oui » ¿sí?"
    assert _strip_emoji("• Milk\n• Eggs") == "• Milk\n• Eggs"
    assert _strip_emoji("It is 21 ℃ and 5 € ½ off.") == "It is 21 ℃ and 5 € ½ off."
    assert _strip_emoji("It is 21°C outside.") == "It is 21°C outside."
    assert _strip_emoji("Timer (eval) is running.") == "Timer (eval) is running."
    assert _strip_emoji("Five squared (5^2) is 25.") == "Five squared (5^2) is 25."
    assert _strip_emoji("The ratio (3:2) holds.") == "The ratio (3:2) holds."


# ── v0.9.32: follow-up honoured on voice; per-device feedback guard ──────────


def _entity_for_continue(options: dict, reply="ok"):
    entity = object.__new__(
        __import__(
            "custom_components.ai_plugin.conversation", fromlist=["x"]
        ).AIPluginConversationEntity
    )
    entity._entry = _make_mock_entry(
        options={CONF_BASE_URL: "http://x/v1", CONF_MODEL: "m", **options}
    )
    entity._attr_unique_id = "test"
    mock_orch = MagicMock()
    mock_orch.async_process = AsyncMock(return_value=reply)
    mock_orch.is_voice_device = MagicMock(return_value=True)
    entity._orchestrator = mock_orch
    return entity


def _voice_input(text="hello", device_id="satdev"):
    from homeassistant.components.conversation import ConversationInput
    from homeassistant.core import Context

    return ConversationInput(
        text=text, context=Context(), conversation_id="c",
        device_id=device_id, language="en", agent_id=None,
    )


async def test_voice_satellite_honours_follow_up_toggle() -> None:
    entity = _entity_for_continue({})  # continue_conversation defaults True
    result = await entity.async_process(_voice_input())
    assert result.continue_conversation is True


async def test_feedback_guard_device_force_ends() -> None:
    entity = _entity_for_continue({"feedback_loop_devices": ["satdev"]})
    result = await entity.async_process(_voice_input())
    assert result.continue_conversation is False


async def test_close_phrase_still_ends_on_voice() -> None:
    entity = _entity_for_continue({})
    result = await entity.async_process(_voice_input(text="thanks jarvis"))
    assert result.continue_conversation is False


# ══════════════════════════════════════════════════════════════════════════════
# Orchestrator: action commands must never be confirmed without a tool call
# ══════════════════════════════════════════════════════════════════════════════


def _provider_saying(text: str) -> MagicMock:
    """Provider that always answers with prose and never calls a tool."""
    from custom_components.ai_plugin.providers import ChatResponse

    provider = MagicMock()
    provider.async_chat = AsyncMock(
        return_value=ChatResponse(content=text, tool_calls=[])
    )
    provider.async_complete = AsyncMock(return_value=text)
    return provider


def _orch_with_actuator_tools() -> tuple[Orchestrator, MagicMock]:
    """Baseline orchestrator whose ha_local exposes one actuator schema."""
    orch = _baseline_orch()
    ha_local = MagicMock()
    ha_local.get_schemas.return_value = [
        {
            "type": "function",
            "function": {
                "name": "set_area_state",
                "description": "sweep",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    ha_local.tool_names = ("set_area_state",)
    ha_local.call_tool = AsyncMock(return_value="OK")
    orch._ha_local = ha_local
    return orch, ha_local


async def test_promise_without_tool_call_is_replaced_with_failure_notice() -> None:
    """The exact observed failure: a spoken promise while nothing happened.

    qwen3.5:9b answered " Switch all lights off." with "I'll turn off all
    the lights in your home now!" and called no tool, so the user heard a
    confirmation while every lamp stayed on.
    """
    from custom_components.ai_plugin.i18n import L

    orch, _ = _orch_with_actuator_tools()
    orch._provider = _provider_saying(
        "I'll turn off all the lights in your home now!"
    )

    reply = await orch.async_process(
        message="Switch all lights off.",
        conversation_id="conv-promise",
        language="en",
    )

    assert reply == L.template("err_action_failed", "en")
    # The grounding retry must have been attempted before giving up.
    assert orch._provider.async_chat.await_count >= 2


def _voice_orch_with_intent(tool_name: str, reply: str) -> Orchestrator:
    """Voice-mode orchestrator whose model calls one MCP intent, then replies."""
    from custom_components.ai_plugin.providers import ChatResponse, ToolCall

    orch = _baseline_orch(
        _make_mock_entry({
            CONF_BASE_URL: "http://localhost:11434/v1",
            CONF_MODEL: "llama3.2:3b",
            CONF_VOICE_MODE: True,
        })
    )
    provider = MagicMock()
    provider.async_chat = AsyncMock(side_effect=[
        ChatResponse(
            content=None,
            tool_calls=[ToolCall(id="c1", name=tool_name, arguments={})],
        ),
        ChatResponse(content=reply, tool_calls=[]),
    ])
    orch._provider = provider
    mcp = MagicMock()
    mcp.get_tool_schemas = MagicMock(
        return_value=[{"type": "function", "function": {"name": tool_name}}]
    )
    mcp.call_tool = AsyncMock(return_value='{"response_type": "action_done"}')
    orch._mcp = mcp
    # Spoken on a satellite: only there does a switched light stay silent.
    orch._is_voice_device = lambda device_id: True
    return orch


async def test_started_timer_is_not_retried_as_an_unexecuted_command() -> None:
    """Live 2026-10-29: after start_timer answered, "Set a timer for 13
    minutes." still got the action-command retry, a second model call
    told to switch lights."""
    orch = _voice_orch_with_intent("start_timer", "13 minute timer running.")

    reply = await orch.async_process(
        message="Set a timer for 13 minutes.",
        conversation_id="conv-timer",
        language="en",
    )

    assert reply == "13 minute timer running."
    assert orch._provider.async_chat.await_count == 2


async def test_reasoning_lifts_the_cap_on_an_action_command() -> None:
    """Reasoning counts against the limit: with the cap, "Turn on the light."
    ran out before its tool call (4 of 4 in replay on 2026-11-03)."""
    orch = _voice_orch_with_intent("HassLightSet", "")
    orch._entry.options = {**orch._entry.options, "enable_thinking": True}
    orch._provider.thinking_refused = False
    await orch.async_process(
        message="Dim the light.", conversation_id="conv-think", language="en",
    )
    first = orch._provider.async_chat.await_args_list[0]
    assert "max_tokens" not in first.kwargs


async def test_a_model_that_refused_reasoning_keeps_the_cap() -> None:
    from custom_components.ai_plugin.orchestrator.core import (
        ACTION_FIRST_REPLY_MAX_TOKENS,
    )

    orch = _voice_orch_with_intent("HassLightSet", "")
    orch._entry.options = {**orch._entry.options, "enable_thinking": True}
    orch._provider.thinking_refused = True
    orch._hass = None
    await orch.async_process(
        message="Dim the light.", conversation_id="conv-refused", language="en",
    )
    first = orch._provider.async_chat.await_args_list[0]
    assert first.kwargs.get("max_tokens") == ACTION_FIRST_REPLY_MAX_TOKENS


async def test_first_reply_to_an_action_command_is_capped() -> None:
    """Live 2026-10-31: "Dim the light." looped in hidden reasoning up to
    512 tokens, 18.9 s of silence before the retry. Only the first reply is
    capped; the one after the tool result is not."""
    from custom_components.ai_plugin.orchestrator.core import (
        ACTION_FIRST_REPLY_MAX_TOKENS,
    )

    orch = _voice_orch_with_intent("HassLightSet", "")
    await orch.async_process(
        message="Dim the light.", conversation_id="conv-cap", language="en",
    )
    first, second = orch._provider.async_chat.await_args_list
    assert first.kwargs.get("max_tokens") == ACTION_FIRST_REPLY_MAX_TOKENS
    assert "max_tokens" not in second.kwargs


async def test_the_action_command_retry_is_capped_too() -> None:
    orch, _ = _orch_with_actuator_tools()
    orch._provider = _provider_saying("I'll turn off all the lights now!")
    await orch.async_process(
        message="Switch all lights off.", conversation_id="conv-cap2", language="en",
    )
    caps = [c.kwargs.get("max_tokens") for c in orch._provider.async_chat.await_args_list]
    assert len(caps) >= 2 and all(caps), caps


async def test_a_question_is_not_capped() -> None:
    orch = _voice_orch_with_intent("HassGetWeather", "Sunny, 14 degrees.")
    await orch.async_process(
        message="What's the weather like?", conversation_id="conv-cap3", language="en",
    )
    assert all(
        "max_tokens" not in c.kwargs for c in orch._provider.async_chat.await_args_list
    )


async def test_voice_thermostat_change_keeps_its_confirmation() -> None:
    """A new set-point is neither visible nor audible, so it is spoken.

    Observed: "Set the heating to 21 degrees." on a kitchen satellite set
    the thermostat in silence, and the user repeated the command.
    """
    orch = _voice_orch_with_intent(
        "HassClimateSetTemperature", "Heating set to 21 degrees."
    )

    reply = await orch.async_process(
        message="Set the heating to 21 degrees.",
        conversation_id="conv-climate",
        language="en",
    )

    assert reply == "Heating set to 21 degrees."


async def test_text_chat_keeps_the_confirmation_with_voice_mode_on() -> None:
    """The voice-mode option shortens replies everywhere, but only a satellite
    stays silent after a switch: in the app nobody sees the device."""
    orch = _voice_orch_with_intent("HassTurnOn", "The kitchen light is on.")
    orch._is_voice_device = lambda device_id: False

    reply = await orch.async_process(
        message="Turn on the kitchen light.",
        conversation_id="conv-text",
        language="en",
    )

    assert reply == "The kitchen light is on."


async def test_text_chat_gets_done_when_the_model_says_nothing() -> None:
    orch = _voice_orch_with_intent("HassTurnOn", "")
    orch._is_voice_device = lambda device_id: False

    reply = await orch.async_process(
        message="Turn on the kitchen light.",
        conversation_id="conv-text-empty",
        language="en",
    )

    assert reply == "Done."


async def test_voice_light_switch_stays_silent() -> None:
    """A light switch is its own confirmation; the reply stays suppressed."""
    orch = _voice_orch_with_intent("HassTurnOn", "The kitchen light is on.")

    reply = await orch.async_process(
        message="Turn on the kitchen light.",
        conversation_id="conv-light",
        language="en",
    )

    assert reply == ""


async def test_a_silenced_confirmation_stays_in_history() -> None:
    """Live 2026-10-31: after a silent "Dim the lights.", a repeated "Dim
    the light." got no tool call from the first reply. With an empty
    assistant turn in history the voice model treated the previous turn as
    unfinished and answered it; the confirmation it gave there is kept in
    history now, only the speech is suppressed."""
    orch = _voice_orch_with_intent("HassLightSet", "I have dimmed the lights for you.")

    reply = await orch.async_process(
        message="Dim the lights.", conversation_id="conv-hist", language="en",
    )

    assert reply == ""
    history = orch._context_mgr.get_history("conv-hist")
    assert history[-1] == {
        "role": "assistant", "content": "I have dimmed the lights for you.",
    }


async def test_a_silenced_media_confirmation_stays_in_history() -> None:
    orch = _voice_orch_with_intent("HassMediaNext", "Skipped to the next song.")

    reply = await orch.async_process(
        message="Next song.", conversation_id="conv-hist-media", language="en",
    )

    assert reply == ""
    history = orch._context_mgr.get_history("conv-hist-media")
    assert history[-1]["content"] == "Skipped to the next song."


async def test_informative_reply_without_tool_call_is_kept() -> None:
    """A truthful 'can't find it' answer is not a promise — keep it."""
    orch, _ = _orch_with_actuator_tools()
    orch._provider = _provider_saying(
        "There is no device called kettle in the bedroom."
    )

    reply = await orch.async_process(
        message="turn the kettle off",
        conversation_id="conv-informative",
        language="en",
    )

    assert reply == "There is no device called kettle in the bedroom."


# ── a satellite keeps its conversation for 15 minutes, or as set ─────────────


def _satellite_entity(voice: bool = True, options: dict | None = None):
    entity = _entity_for_continue(options or {})
    entity._orchestrator.is_voice_device = MagicMock(return_value=voice)
    return entity


def _at(
    entity, seconds: float, device: str | None, conversation: str, language: str = "en-US"
) -> str:
    from custom_components.ai_plugin import conversation as module

    with patch.object(module.time, "monotonic", return_value=1000.0 + seconds):
        return entity._satellite_history_id(device, conversation, language)


def test_a_new_ha_conversation_within_15_minutes_continues_the_old_one() -> None:
    entity = _satellite_entity()
    assert _at(entity, 0, "sat", "A") == "A"
    assert _at(entity, 300, "sat", "B") == "A"
    assert _at(entity, 300 + 899, "sat", "C") == "A"


def test_after_15_quiet_minutes_a_satellite_starts_over() -> None:
    entity = _satellite_entity()
    _at(entity, 0, "sat", "A")
    assert _at(entity, 901, "sat", "B") == "B"
    assert _at(entity, 902, "sat", "C") == "B"


@pytest.mark.parametrize(("minutes", "kept", "lost"), [(60, 3599, 3601), (1, 59, 61)])
def test_the_option_sets_how_long_a_satellite_remembers(minutes, kept, lost) -> None:
    from custom_components.ai_plugin.const import CONF_CONVERSATION_MEMORY

    entity = _satellite_entity(options={CONF_CONVERSATION_MEMORY: minutes})
    _at(entity, 0, "sat", "A")
    assert _at(entity, kept, "sat", "B") == "A"
    assert _at(entity, kept + lost, "sat", "C") == "C"


def test_zero_leaves_it_to_home_assistants_conversation() -> None:
    from custom_components.ai_plugin.const import CONF_CONVERSATION_MEMORY

    entity = _satellite_entity(options={CONF_CONVERSATION_MEMORY: 0})
    assert _at(entity, 0, "sat", "A") == "A"
    assert _at(entity, 1, "sat", "A") == "A"
    assert _at(entity, 2, "sat", "B") == "B"


@pytest.mark.parametrize(("value", "seconds"), [
    (None, 900.0), ("abc", 900.0), (-5, 0.0), (10_000, 21_600.0), (30.0, 1800.0),
])
def test_an_odd_option_value_is_kept_in_range(value, seconds) -> None:
    from custom_components.ai_plugin.const import CONF_CONVERSATION_MEMORY

    options = {} if value is None else {CONF_CONVERSATION_MEMORY: value}
    assert _satellite_entity(options=options)._conversation_memory_s() == seconds


def test_the_option_is_offered_in_the_memory_settings() -> None:
    from custom_components.ai_plugin.const import CONF_CONVERSATION_MEMORY

    from .test_memory_option import _load_schemas

    def default(current):
        schema = _load_schemas()._memory_schema(current).schema
        return next(k for k in schema if str(k) == CONF_CONVERSATION_MEMORY).default()

    assert default({}) == 15
    assert default({CONF_CONVERSATION_MEMORY: 45}) == 45


@pytest.mark.parametrize("name", ["strings.json", "translations/en.json"])
def test_the_memory_option_has_a_label_and_a_description(name) -> None:
    import json
    from pathlib import Path

    import custom_components.ai_plugin as integration

    text = json.loads((Path(integration.__file__).parent / name).read_text())
    step = text["options"]["step"]["memory"]
    assert "minutes" in step["data"]["conversation_memory_minutes"]
    assert "Default 15" in step["data_description"]["conversation_memory_minutes"]


def test_switching_the_pipeline_language_starts_a_new_history() -> None:
    """HA can keep its conversation id across the switch, as it did on
    2026-11-03 when English turns were answered in German."""
    entity = _satellite_entity()
    assert _at(entity, 0, "sat", "A", "de-DE") == "A"
    assert _at(entity, 30, "sat", "A", "de-DE") == "A"
    english = _at(entity, 60, "sat", "A", "en-US")
    assert english != "A"
    assert _at(entity, 90, "sat", "B", "en-GB") == english


def test_each_satellite_has_its_own_conversation() -> None:
    entity = _satellite_entity()
    _at(entity, 0, "bedroom", "A")
    assert _at(entity, 1, "kitchen", "B") == "B"
    assert _at(entity, 2, "bedroom", "C") == "A"


@pytest.mark.parametrize("device", [None, "browser"])
def test_the_assist_panel_still_starts_over_when_reopened(device) -> None:
    entity = _satellite_entity(voice=False)
    assert _at(entity, 0, device, "A") == "A"
    assert _at(entity, 1, device, "B") == "B"


@pytest.mark.parametrize("text", ["Enough for today.", "Genug für heute."])
def test_enough_for_today_ends_the_conversation(text) -> None:
    from custom_components.ai_plugin.conversation import _match_close_phrase

    assert _match_close_phrase(text)


@pytest.mark.parametrize(
    "text",
    [
        "Can you recommend me a show on Netflix?",
        "Can you recommend me a show on Netflix? I wanna watch something new.",
        "Recommend a movie on Disney Plus.",
        "I watched a show on Netflix.",
        "Tell me a story about a man on the moon.",
    ],
)
def test_on_as_a_preposition_is_not_a_command(text) -> None:
    from custom_components.ai_plugin.orchestrator.grounding import _is_action_command

    assert not _is_action_command(text)


@pytest.mark.parametrize(
    "text",
    [
        "Lights on.",
        "Lights on",
        "Bedroom off please",
        "Kitchen light on now",
        "Lights on in the kitchen",
        "Can you turn on the lights?",
        "Could you turn off the TV?",
        "Please switch the fan on.",
        "Turn on the light.",
        "Licht an",
        "Licht aus im Bad",
        "Schalte das Licht aus",
        "Mach das Licht aus.",
        "Set a timer for 5 minutes.",
    ],
)
def test_real_commands_still_count(text) -> None:
    from custom_components.ai_plugin.orchestrator.grounding import _is_action_command

    assert _is_action_command(text)


def test_only_a_colour_for_a_whole_room_has_a_room_scope() -> None:
    from custom_components.ai_plugin.orchestrator.core import _room_colour_scope

    assert _room_colour_scope("set_brightness", {"color": "Red", "area": "Kitchen"}) == ("kitchen", "red")
    assert _room_colour_scope("set_brightness", {"color": "red"}) == ("", "red")
    assert _room_colour_scope("set_brightness", {"color": "red", "name": "Lamp"}) is None
    assert _room_colour_scope("set_brightness", {"command": "dimmer"}) is None
    assert _room_colour_scope("set_area_state", {"color": "red"}) is None


async def test_a_second_room_colour_in_one_turn_is_not_run() -> None:
    from types import SimpleNamespace

    from custom_components.ai_plugin.orchestrator.core import ROOM_COLOUR_REPLACED_RESULT

    def call(args):
        return SimpleNamespace(
            name="set_brightness", arguments=args,
            to_assistant_message=lambda: {
                "role": "assistant", "content": None,
                "tool_calls": [{"function": {"name": "set_brightness", "arguments": "{}"}}],
            },
            to_tool_result_message=lambda r: {"role": "tool", "content": r},
        )

    def reply_with(*calls):
        return SimpleNamespace(has_tool_calls=True, tool_calls=list(calls), reply_text=lambda: "")

    orch = _baseline_orch()
    orch._hass = MagicMock()
    orch._provider = MagicMock()
    orch._provider.async_chat = AsyncMock(side_effect=[
        reply_with(call({"command": "set", "color": "red"})),
        reply_with(call({"command": "set", "color": "green"})),
        reply_with(call({"command": "set", "color": "green", "name": "Lamp A"})),
        SimpleNamespace(has_tool_calls=False, tool_calls=[], reply_text=lambda: "Done."),
    ])
    orch._dispatch_tool = AsyncMock(return_value="OK — colour in room: 1 light(s)")
    orch._tool_schemas_for = lambda *a: [
        {"type": "function", "function": {"name": "set_brightness", "parameters": {}}},
    ]
    await orch.async_process("Give each lamp a colour.", "c-colour", "en-US")
    ran = [c.args[1] for c in orch._dispatch_tool.await_args_list]
    assert {"command": "set", "color": "green"} not in ran
    assert {"command": "set", "color": "red"} in ran
    assert {"command": "set", "color": "green", "name": "Lamp A"} in ran
    tool_texts = [
        m["content"] for m in orch._provider.async_chat.await_args_list[-1].args[0]
        if m.get("role") == "tool"
    ]
    assert ROOM_COLOUR_REPLACED_RESULT in tool_texts


@pytest.mark.parametrize(
    "text",
    [
        "Switch every lamp in here to a different color.",
        "Turn off the lights in here.",
        "Turn the lights off here.",
        "Dim this room.",
        "Mach das Licht hier aus.",
        "Mach alle Lampen in diesem Raum blau.",
        "Allume la lumière ici.",
    ],
)
def test_says_this_room(text) -> None:
    from custom_components.ai_plugin.orchestrator.core import says_this_room

    assert says_this_room(text)


@pytest.mark.parametrize(
    "text",
    [
        "Turn off all the lights except in here.",
        "Turn off every light but not here.",
        "Mach alle Lampen aus, außer hier.",
        "Turn off the lights.",
        "Turn off the lights in the kitchen.",
        "Where is Anna?",
    ],
)
def test_does_not_say_this_room(text) -> None:
    from custom_components.ai_plugin.orchestrator.core import says_this_room

    assert not says_this_room(text)


def _confining_orch(room="Living Room", elsewhere=False):
    orch = _baseline_orch()
    orch._this_room = lambda device_id, message: room
    orch._named_device_elsewhere = lambda device, where: elsewhere
    return orch


def test_in_here_replaces_the_area_the_model_sent() -> None:
    orch = _confining_orch()
    args, refused = orch._confine_to_this_room(
        "set_brightness", {"command": "set", "color": "red", "area": "Kitchen"},
        "Switch every lamp in here to a different color.", "sat",
    )
    assert args["area"] == "Living Room" and refused is None


def test_in_here_sets_the_area_the_model_left_out() -> None:
    """Otherwise "all the lights in here" reads as the whole home further on."""
    orch = _confining_orch()
    args, _ = orch._confine_to_this_room(
        "set_area_state", {"domain": "light", "action": "turn_off"},
        "Turn off all the lights in here.", "sat",
    )
    assert args["area"] == "Living Room"


def test_in_here_refuses_a_device_in_another_room() -> None:
    orch = _confining_orch(elsewhere=True)
    args, refused = orch._confine_to_this_room(
        "set_brightness", {"command": "set", "color": "red", "name": "Kitchen Light"},
        "Make every lamp in here red.", "sat",
    )
    assert refused.startswith("[Not changed")
    assert "Kitchen Light" in refused


def test_in_here_lets_a_device_in_this_room_through() -> None:
    orch = _confining_orch()
    call = {"command": "set", "color": "red", "name": "Floor Lamp"}
    args, refused = orch._confine_to_this_room(
        "set_brightness", call, "Make the lamp in here red.", "sat",
    )
    assert args == call and refused is None


@pytest.mark.parametrize(
    ("tool", "message", "room"),
    [
        ("list_entities", "Which lights are on in here?", "Living Room"),
        ("set_brightness", "Make the kitchen red.", "Living Room"),
        # No satellite room, or the message names another room.
        ("set_brightness", "Turn off the lights in here.", None),
    ],
)
def test_nothing_changes_otherwise(tool, message, room) -> None:
    orch = _confining_orch(room=room)
    call = {"area": "Kitchen"}
    args, refused = orch._confine_to_this_room(tool, call, message, "sat")
    assert args == call and refused is None


def test_a_plain_lights_command_stays_in_this_room() -> None:
    orch = _confining_orch()
    args, refused = orch._confine_to_this_room(
        "set_area_state", {"area": "all", "domain": "light", "action": "turn_off"},
        "Turn off the lights.", "sat",
    )
    assert args["area"] == "Living Room" and refused is None


def test_a_plain_lights_command_refuses_a_lamp_in_another_room() -> None:
    orch = _confining_orch(elsewhere=True)
    _, refused = orch._confine_to_this_room(
        "HassTurnOff", {"name": "light.kitchen"}, "Lights off please.", "sat",
    )
    assert refused.startswith("[Not changed")


@pytest.mark.parametrize(
    "message", ["Turn off all the lights.", "Turn off the kitchen lights.", "Turn off Bertha."]
)
def test_a_wider_or_named_request_is_left_alone(message) -> None:
    orch = _confining_orch()
    call = {"area": "all", "domain": "light", "action": "turn_off"}
    args, refused = orch._confine_to_this_room("set_area_state", call, message, "sat")
    assert args == call and refused is None



@pytest.mark.parametrize(
    ("tool", "call"),
    [
        ("HassFanSetSpeed", {"percentage": 30}),
        ("HassTurnOff", {"domain": ["fan"]}),
        ("HassSetPosition", {"device_class": ["blind"], "position": 0}),
    ],
)
def test_a_home_assistant_intent_with_no_target_stays_in_this_room(tool, call) -> None:
    """Home Assistant prefers the satellite's room only between devices of the
    same name: "Set the air purifier to 30%" with no name set both of them."""
    orch = _confining_orch()
    args, refused = orch._confine_to_this_room(tool, call, "Set the air purifier to 30%.", "sat")
    assert args == {**call, "area": "Living Room"} and refused is None


@pytest.mark.parametrize(
    ("call", "message", "room"),
    [
        ({"percentage": 30, "name": "Luftreiniger"}, "Set the Luftreiniger to 30%.", "Living Room"),
        ({"percentage": 30, "area": "Bedroom"}, "Set the bedroom fan to 30%.", "Living Room"),
        ({"percentage": 30, "floor": "Upstairs"}, "Set the fans upstairs to 30%.", "Living Room"),
        ({"percentage": 30}, "Set all the fans to 30%.", "Living Room"),
        ({"percentage": 30}, "Set the fan to 30%.", None),
    ],
)
def test_a_targeted_or_whole_home_intent_is_left_alone(call, message, room) -> None:
    orch = _confining_orch(room=room)
    args, refused = orch._confine_to_this_room("HassFanSetSpeed", call, message, "sat")
    assert args == call and refused is None


def test_a_fan_speed_counts_as_an_action() -> None:
    """Otherwise the action retry runs after it, with the fan still on offer."""
    from custom_components.ai_plugin.orchestrator.grounding import (
        _any_actuator_call,
        _any_actuator_success,
    )

    msgs = [
        {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "HassFanSetSpeed"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"response_type": "action_done"}'},
    ]
    assert _any_actuator_call(msgs) and _any_actuator_success(msgs)


async def test_a_new_turn_stops_a_summary_being_written() -> None:
    """2026-12-17: a 17.7 s summary held the next voice turn for 7 s under the
    conversation lock. A turn now stops it; the summary runs again later."""
    import asyncio as _aio

    orch = _baseline_orch()
    started = _aio.Event()
    stopped = []

    async def _endless(*_a, **_k):
        started.set()
        try:
            await _aio.sleep(60)
        except _aio.CancelledError:
            stopped.append(True)
            raise

    mock_provider = MagicMock()
    mock_provider.async_complete = AsyncMock(return_value="Hi there.")
    orch._provider = mock_provider
    orch._context_mgr.summarize_if_needed = _endless
    orch._schedule_summarization("conv-a", "sys", 0)
    await _aio.wait_for(started.wait(), 2)
    reply = await _aio.wait_for(orch.async_process("Hello", "conv-a", "en"), 5)
    assert reply == "Hi there."
    assert stopped == [True]

async def test_limit_does_not_track_reply_questions_or_broadcast() -> None:
    from custom_components.ai_plugin.providers import ChatResponse, ToolCall

    orch, _ = _limit_script_orch(lambda m: ("loop_tool",), ("loop_tool",))
    orch._provider.async_chat = AsyncMock(return_value=ChatResponse(
        content="I will broadcast your message.",
        tool_calls=[ToolCall(id="x", name="loop_tool", arguments={})],
    ))
    orch._is_voice_device = lambda device_id: False
    orch._note_message_question = MagicMock()
    orch._note_device_question = MagicMock()
    await orch.async_process("Please broadcast something for me", "c", "en", device_id="bedroom")
    assert not orch.__dict__.get("_broadcast_asked")
    orch._note_message_question.assert_not_called()
    orch._note_device_question.assert_not_called()


async def test_limit_warns_about_ambiguous_reminder_correction() -> None:
    from custom_components.ai_plugin.i18n import L

    orch, scheduler = _orch_with_a_reminder_to_replace(hit_limit=True)
    reply = await orch.async_process("Make it 15:30", "c", "en")
    scheduler.async_cancel.assert_not_awaited()
    assert L.template("schedule_old_kept", "en") in reply


async def test_scheduled_limit_reports_incomplete_without_question() -> None:
    from datetime import UTC, datetime
    from custom_components.ai_plugin.scheduler import Job

    orch, _ = _limit_script_orch(lambda m: ("loop_tool",), ("loop_tool",))
    job = Job(id="job", kind="command", due=datetime.now(UTC), text="Investigate the kitchen")
    reply = await orch._run_scheduled_command(job)
    assert "I haven't finished yet." in reply
    assert "?" not in reply
