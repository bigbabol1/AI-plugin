"""Live feed wiring: per-entry setup and unload, then what the orchestrator emits."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import re
from pathlib import Path

import pytest

from .test_repeated_lookup import _orch as _loop_orch  # isort: skip (stubs HA first)

import custom_components.ai_plugin as integration
from custom_components.ai_plugin.const import CONF_LIVE_FEED, DOMAIN
from custom_components.ai_plugin.live_feed import LiveFeed
from custom_components.ai_plugin.orchestrator import core


async def _set_up(options: dict) -> tuple[MagicMock, dict]:
    hass = MagicMock()
    hass.data = {}
    hass.config.config_dir = "/tmp/never-written"
    hass.config_entries.async_forward_entry_setups = AsyncMock()
    hass.config_entries.async_unload_platforms = AsyncMock(return_value=True)
    entry = SimpleNamespace(
        entry_id="e1",
        options=options,
        add_update_listener=MagicMock(),
        async_on_unload=MagicMock(),
    )
    with (
        patch.object(integration, "MCPToolRegistry", return_value=MagicMock(async_setup=AsyncMock(), async_teardown=AsyncMock())),
        patch.object(integration, "VoiceIDManager", return_value=MagicMock(async_load=AsyncMock())),
        patch.object(integration, "HALocalToolRegistry"),
        patch.object(integration, "_schedule_pipeline_sync"),
        patch.object(integration, "_refresh_tools_on_entity_changes"),
    ):
        assert await integration.async_setup_entry(hass, entry) is True
    return hass, {"entry": entry, "data": hass.data[DOMAIN]["e1"]}


async def test_setup_creates_the_feed_off_by_default() -> None:
    _, got = await _set_up({})
    assert isinstance(got["data"]["live"], LiveFeed) and not got["data"]["live"].enabled


@pytest.mark.parametrize("level", ["summary", "full"])
async def test_setup_reads_the_level_from_the_options(level) -> None:
    _, got = await _set_up({CONF_LIVE_FEED: level})
    assert got["data"]["live"].level == level and got["data"]["live"].enabled


async def test_unload_closes_the_feed_and_its_subscribers() -> None:
    hass, got = await _set_up({CONF_LIVE_FEED: "summary"})
    live = got["data"]["live"]
    seen: list[dict] = []
    live.subscribe(seen.append)
    hass.config_entries.async_unload_platforms = AsyncMock(return_value=True)
    assert await integration.async_unload_entry(hass, got["entry"]) is True
    assert [e["type"] for e in seen] == ["closed"]
    assert live._listeners == [] and "e1" not in hass.data[DOMAIN]


# ── What the orchestrator emits ───────────────────────────────────────────────


def _with_feed(orch, level="full"):
    """Attach a feed to the orchestrator's entry; returns (feed, events)."""
    feed = LiveFeed(level)
    events: list[dict] = []
    feed.subscribe(events.append)
    orch._hass.data = {DOMAIN: {orch._entry.entry_id: {"live": feed}}}
    return feed, events


def _types(events):
    return [e["type"] for e in events]


async def _turn(orch, text="what is the weather", device="sat1", *, process=None, on_delta=None):
    orch._process_turn = process or AsyncMock(return_value="Sunny.")
    orch._turn_begin = MagicMock()
    orch._turn_end = MagicMock()
    return await orch.async_process(text, "c1", "en", device_id=device, on_delta=on_delta)


async def test_two_round_turn_emits_the_events_in_order() -> None:
    orch, ran = _loop_orch([[("web_search", {"query": "weather"})]])
    _, events = _with_feed(orch)

    async def process(*a, **k):
        reply, _ = await orch._tool_loop([{"role": "user", "content": "q"}], [])
        return reply

    assert await _turn(orch, process=process) == "Done."
    got = [t for t in _types(events) if t != "speaker"]
    assert got == [
        "turn_started", "model_request", "model_done", "tool_call", "tool_result",
        "model_request", "model_done", "turn_finished",
    ]
    call = next(e for e in events if e["type"] == "tool_call")
    result = next(e for e in events if e["type"] == "tool_result")
    assert call["name"] == "web_search" and call["arguments"] == {"query": "weather"}
    assert result["ok"] is True and result["result"] == "result 1" and "seconds" in result
    finished = events[-1]
    assert finished["reply"] == "Done." and finished["ok"] is True and finished["tool_limit"] is False
    assert finished["device"] == "sat1" and finished["speaker_verified"] is False
    assert [e["seq"] for e in events] == sorted(e["seq"] for e in events)


async def test_repeated_lookup_is_skipped_without_a_result() -> None:
    q = {"query": "news"}
    orch, ran = _loop_orch([[("web_search", q)], [("web_search", dict(q))]])
    _, events = _with_feed(orch)

    async def process(*a, **k):
        return (await orch._tool_loop([{"role": "user", "content": "q"}], []))[0]

    await _turn(orch, process=process)
    skipped = [e for e in events if e["type"] == "tool_skipped"]
    assert len(skipped) == 1 and skipped[0]["reason"] == "repeated"
    assert _types(events).count("tool_result") == 1 and len(ran) == 1


async def test_a_blocked_tool_is_skipped() -> None:
    orch, ran = _loop_orch([[("turn_on", {"entity_id": "light.x"})]])
    _, events = _with_feed(orch)

    async def process(*a, **k):
        msgs = [{"role": "user", "content": "q"}]
        return (await orch._tool_loop(msgs, [], blocked=frozenset({"turn_on"})))[0]

    await _turn(orch, process=process)
    skipped = [e for e in events if e["type"] == "tool_skipped"]
    assert [e["reason"] for e in skipped] == ["blocked"] and ran == []


async def test_the_limit_path_emits_tool_limit() -> None:
    orch, _ = _loop_orch([[("web_search", {"query": f"q{i}"})] for i in range(5)])
    orch._max_tool_iterations = 2
    _, events = _with_feed(orch)

    async def process(*a, **k):
        return (await orch._tool_loop([{"role": "user", "content": "q"}], []))[0]

    await _turn(orch, process=process)
    assert _types(events).count("tool_limit") == 1
    assert events[-1]["type"] == "turn_finished" and events[-1]["tool_limit"] is True


async def test_a_provider_error_still_closes_the_model_event_and_the_turn() -> None:
    orch, _ = _loop_orch([])
    orch._provider.async_chat = AsyncMock(side_effect=RuntimeError("boom secret"))
    _, events = _with_feed(orch)

    async def process(*a, **k):
        return (await orch._tool_loop([{"role": "user", "content": "q"}], []))[0]

    with pytest.raises(RuntimeError):
        await _turn(orch, process=process)
    done = next(e for e in events if e["type"] == "model_done")
    assert done["ok"] is False
    finished = events[-1]
    assert finished["type"] == "turn_finished" and finished["ok"] is False
    assert finished["error"] == "RuntimeError" and "boom" not in str(finished)
    assert core._LIVE_TURN.get() is None


async def test_off_emits_nothing_and_keeps_the_original_on_delta() -> None:
    orch, _ = _loop_orch([])
    feed, events = _with_feed(orch, "off")
    seen: list[str] = []
    orch._process_turn = AsyncMock(return_value="ok")
    orch._turn_begin = MagicMock()
    orch._turn_end = MagicMock()
    on_delta = seen.append
    await orch.async_process("hi", "c1", "en", on_delta=on_delta)
    assert events == [] and feed.seq == 0
    assert orch._process_turn.call_args.args[5] is on_delta
    assert orch._live_tap(on_delta) is on_delta


async def test_a_mock_hass_has_no_feed() -> None:
    orch, _ = _loop_orch([])
    assert orch._live() is None
    assert await _turn(orch) == "Sunny."


async def test_reply_deltas_are_the_gate_sentences_and_the_original_is_unchanged() -> None:
    orch, _ = _loop_orch([])
    _, events = _with_feed(orch, "full")
    received: list[str] = []

    async def process(message, conv, lang, device_id, user_id, on_delta, **kw):
        gate = core._DeltaGate(on_delta, lang="en", voice_mode=True, replaceable=None)
        gate.feed("It is sunny. Take ")
        gate.feed("a hat. And")
        gate.flush_final("It is sunny. Take a hat. And enjoy.")
        return "It is sunny. Take a hat. And enjoy."

    await _turn(orch, process=process, on_delta=received.append)
    deltas = [e["text"] for e in events if e["type"] == "reply_delta"]
    assert len(received) >= 2 and [r.strip() for r in received] == deltas
    assert " ".join(deltas) == "It is sunny. Take a hat. And enjoy."


async def test_thinking_in_the_provider_stream_never_reaches_the_feed() -> None:
    orch, _ = _loop_orch([])
    _, events = _with_feed(orch, "full")
    received: list[str] = []

    async def process(message, conv, lang, device_id, user_id, on_delta, **kw):
        gate = core._DeltaGate(on_delta, lang="en", voice_mode=True, replaceable=None)
        gate.feed("<think>plan the secret answer</think>It is sunny. Take ")
        gate.feed("a hat. And")
        gate.flush_final("It is sunny.")
        return "It is sunny."

    await _turn(orch, process=process, on_delta=received.append)
    blob = " ".join(str(e) for e in events).lower()
    assert "think" not in blob and "secret answer" not in blob
    assert [e for e in events if e["type"] == "reply_delta"] == []


async def test_no_on_delta_means_no_reply_delta() -> None:
    orch, _ = _loop_orch([])
    _, events = _with_feed(orch, "full")
    await _turn(orch, on_delta=None)
    assert "reply_delta" not in _types(events)


async def test_summary_level_has_no_reply_delta_and_wraps_nothing() -> None:
    orch, _ = _loop_orch([])
    _, events = _with_feed(orch, "summary")
    seen: list[str] = []
    orch._process_turn = AsyncMock(return_value="ok")
    orch._turn_begin = MagicMock()
    orch._turn_end = MagicMock()
    await orch.async_process("hi", "c1", "en", on_delta=seen.append)
    assert orch._process_turn.call_args.args[5] == seen.append
    assert "reply_delta" not in _types(events)


async def test_a_raising_feed_never_reaches_the_turn_or_the_stream() -> None:
    orch, _ = _loop_orch([])
    feed, _events = _with_feed(orch, "full")
    feed.subscribe(lambda e: (_ for _ in ()).throw(RuntimeError("listener")))
    received: list[str] = []

    async def process(message, conv, lang, device_id, user_id, on_delta, **kw):
        on_delta("Hello there. ")
        return "Hello there."

    assert await _turn(orch, process=process, on_delta=received.append) == "Hello there."
    assert received == ["Hello there. "]
    with patch.object(feed, "emit", side_effect=RuntimeError("emit broke")):
        assert await _turn(orch, process=process, on_delta=received.append) == "Hello there."


async def test_a_voice_match_names_the_speaker_but_never_verifies() -> None:
    orch, _ = _loop_orch([])
    _, events = _with_feed(orch)
    who = SimpleNamespace(person_id="person.mira", name="Mira", memory_key="mira", score=0.8766)

    async def process(*a, **k):
        orch._live_speaker(who, True, "user-1")
        return "hi"

    await _turn(orch, process=process)
    speaker = next(e for e in events if e["type"] == "speaker")
    assert speaker["speaker_name"] == "Mira" and speaker["speaker_basis"] == "voice_match"
    assert speaker["speaker_verified"] is False and speaker["speaker_checked"] is True
    assert speaker["speaker_score"] == 0.877
    assert events[-1]["speaker_name"] == "Mira" and events[-1]["speaker_verified"] is False


async def test_a_login_is_the_basis_when_no_voice_matched() -> None:
    orch, _ = _loop_orch([])
    _, events = _with_feed(orch)
    orch._hass.states.get.return_value = SimpleNamespace(attributes={"friendly_name": "Sam"})

    async def process(*a, **k):
        with patch.object(core, "person_for_user", return_value="person.sam"):
            orch._live_speaker(None, False, "user-2")
        return "hi"

    await _turn(orch, process=process)
    speaker = next(e for e in events if e["type"] == "speaker")
    assert speaker["speaker_name"] == "Sam" and speaker["speaker_basis"] == "ha_login"
    assert speaker["speaker_verified"] is False and speaker["speaker_checked"] is False


async def test_a_turn_that_ends_early_still_reports_a_speaker_claim() -> None:
    orch, _ = _loop_orch([])
    _, events = _with_feed(orch)
    await _turn(orch)
    assert events[-1]["type"] == "turn_finished"
    assert events[-1]["speaker_verified"] is False and events[-1]["speaker_checked"] is False


async def test_scheduled_turns_are_labelled() -> None:
    orch, _ = _loop_orch([])
    _, events = _with_feed(orch)
    token = core._IN_SCHEDULED_RUN.set(True)
    try:
        await _turn(orch)
    finally:
        core._IN_SCHEDULED_RUN.reset(token)
    assert events[0]["source"] == "scheduled"


async def test_concurrent_turns_do_not_mix() -> None:
    import asyncio

    orch, _ = _loop_orch([])
    _, events = _with_feed(orch)
    gate = asyncio.Event()

    async def process(message, *a, **k):
        _live_marker = message
        await gate.wait()
        core._live_emit("tool_call", name=_live_marker)
        return message

    orch._process_turn = process
    orch._turn_begin = MagicMock()
    orch._turn_end = MagicMock()
    a = asyncio.ensure_future(orch.async_process("one", "c1", "en", device_id="d1"))
    b = asyncio.ensure_future(orch.async_process("two", "c2", "en", device_id="d2"))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    gate.set()
    await asyncio.gather(a, b)
    calls = {e["name"]: e["device"] for e in events if e["type"] == "tool_call"}
    assert calls == {"one": "d1", "two": "d2"}


def test_the_orchestrator_never_logs_or_awaits_an_emit() -> None:
    import inspect
    import re

    src = inspect.getsource(core)
    assert not re.search(r"await\s+_live_emit|await\s+[\w.]*\.emit\(", src)


# ── The websocket command (api.py is not importable under the HA stubs) ───────

_API = Path(core.__file__).parents[1] / "panel" / "api.py"


def _live_block() -> str:
    src = _API.read_text()
    blocks = re.split(r"\n(?=@websocket_api\.websocket_command)", src)[1:]
    (block,) = [b for b in blocks if '"ai_plugin/live/subscribe"' in b]
    return block.split("\n\n\n", 1)[0]


def test_the_subscription_is_admin_only_and_not_in_the_open_set() -> None:
    from .test_panel_access import _OPEN, _commands

    commands = _commands()
    assert commands["ai_plugin/live/subscribe"] is True
    assert "ai_plugin/live/subscribe" not in _OPEN
    # The two commands this feature must not touch keep their access.
    assert commands["ai_plugin/status"] is False and commands["ai_plugin/activity/delete"] is False


def test_the_subscription_is_registered_and_checks_the_feed_and_the_entry() -> None:
    block = _live_block()
    assert "@websocket_api.require_admin" in block
    assert "_need_entry(hass, connection, msg)" in block
    assert 'isinstance(live, LiveFeed) or not live.enabled' in block
    assert '"not_enabled"' in block
    assert "connection.subscriptions[msg_id] = live.subscribe(" in block
    assert "epoch=msg.get(\"epoch\")" in block
    assert "websocket_api.event_message(" in block
    assert "ws_live_subscribe," in _API.read_text().split("_COMMANDS = (", 1)[1]


def test_the_subscription_adds_no_route_port_or_storage() -> None:
    block = _live_block()
    for banned in ("register_view", "HomeAssistantView", "web.", "Store(", "open(", "token", "aiohttp"):
        assert banned not in block, banned
    assert "http" not in re.sub(r'"http[^"]*"', "", block).lower()


def test_status_only_carries_the_level_for_admins() -> None:
    src = _API.read_text()
    assert src.count('result["live_feed"]') == 1
    tail = src.split("if not admin:\n        result = for_non_admin(result)\n    else:", 1)[1]
    assert tail.lstrip().startswith("# Only the level") and 'live.level if isinstance(live, LiveFeed)' in tail


# ── The panel card (static checks on the source; there is no JS test runner) ──

_JS = _API.parent / "frontend" / "ai-plugin-panel.js"


def _js_block(name: str) -> str:
    src = _JS.read_text()
    start = src.index(f"  {name}(")
    return src[start : src.index("\n  }\n", start)]


def test_the_panel_subscribes_only_for_admins_with_the_feed_on() -> None:
    start = _js_block("async _liveStart")
    assert "!this._isAdmin()" in start
    assert 'this._status.live_feed === "off"' in start
    assert '"ai_plugin/live/subscribe"' in start and "subscribeMessage" in start
    assert "this._liveStop()" in _js_block("disconnectedCallback")
    assert "_isAdmin()" in _js_block("_liveCard")


def test_the_panel_escapes_every_event_field_and_never_says_verified() -> None:
    js = "".join(_js_block(n) for n in ("_liveLine", "_liveBody", "_liveSpeaker", "_liveCard"))
    assert "innerHTML" not in js
    assert "probably ${esc(sp.speaker_name)} (voice match, not verified)" in js
    assert "(login)" in js
    # clip() only shortens text; every use of it sits inside esc().
    assert js.count("clip(") == js.count("esc(clip(")
    # Event and turn fields are never interpolated bare.
    assert not re.search(r"\$\{(?:e|t|sp|ev)\.\w+\}", js)
    assert "speaker_verified" not in _JS.read_text()


# ── tool_limit on the real path (async_process -> _process_turn) ──────────────


async def test_tool_limit_is_true_on_the_real_turn_path() -> None:
    """``_process_turn`` returns a plain str (the limit question is appended),
    so ``turn_finished.tool_limit`` cannot be read off the reply's type."""
    from .test_conversation import _asks_to_continue, _limit_script_orch

    orch, tool_calls = _limit_script_orch(lambda messages: ("HassGetState",), ("HassGetState",))
    orch._hass = MagicMock()
    _, events = _with_feed(orch)
    reply = await orch.async_process("Loop forever", "c1", "en", device_id="sat1")
    assert _asks_to_continue(reply) and type(reply) is str
    finished = events[-1]
    assert finished["type"] == "turn_finished" and finished["ok"] is True
    assert finished["tool_limit"] is True
    assert _types(events).count("tool_limit") == 1 and len(tool_calls) == 2


async def test_tool_limit_in_a_retry_is_true_on_the_real_turn_path() -> None:
    from .test_conversation import _limit_script_orch

    def script(messages):
        if any("ACTION command" in str(m.get("content")) for m in messages):
            return ("HassTurnOn",)
        return "I will do that."

    orch, _ = _limit_script_orch(script, ("HassGetState", "HassTurnOn"))
    orch._hass = MagicMock()
    _, events = _with_feed(orch)
    await orch.async_process("Turn on the light", "c1", "en", device_id="sat1")
    finished = events[-1]
    assert finished["type"] == "turn_finished"
    assert _types(events).count("tool_limit") == 1
    assert finished["tool_limit"] is True


async def test_a_normal_turn_is_not_flagged_as_the_limit() -> None:
    from .test_conversation import _limit_script_orch

    orch, _ = _limit_script_orch(lambda messages: "Just an answer.", ("HassGetState",))
    orch._hass = MagicMock()
    _, events = _with_feed(orch)
    await orch.async_process("Tell me a joke", "c1", "en", device_id="sat1")
    assert events[-1]["type"] == "turn_finished" and events[-1]["tool_limit"] is False


# ── Shortcut turns have no tool events (they never reach the tool loop) ───────


async def test_a_shortcut_turn_shows_only_its_start_and_finish() -> None:
    from .test_conversation import _limit_script_orch

    orch, tool_calls = _limit_script_orch(lambda messages: "model", ("HassGetState",))
    orch._hass = MagicMock()
    _, events = _with_feed(orch)
    reply = await orch.async_process("I'm leaving.", "c1", "en", device_id="sat1")
    assert reply == "See you later." and tool_calls == []
    assert [t for t in _types(events) if t != "speaker"] == ["turn_started", "turn_finished"]
    assert events[-1]["reply"] == reply and events[-1]["tool_limit"] is False
