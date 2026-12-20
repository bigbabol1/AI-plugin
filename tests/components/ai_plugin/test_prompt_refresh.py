"""Re-sending the unchanged voice prompt while nobody talks."""

from __future__ import annotations

import asyncio
import logging
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from custom_components.ai_plugin.option_values import voice_prompt_refresh_seconds
from custom_components.ai_plugin.orchestrator import warmup
from custom_components.ai_plugin.providers.openai_compat import (
    OpenAICompatProvider,
    keep_alive_seconds,
)

from .test_conversation import _baseline_orch

PROMPT = "You are a voice assistant."
ON = {"voice_prompt_refresh_enabled": True, "voice_prompt_refresh_seconds": 600}


def _tool(name: str) -> dict:
    return {"type": "function", "function": {"name": name, "description": ""}}


@pytest.fixture
def orch(monkeypatch):
    monkeypatch.setattr(warmup, "WARM_CHECK_S", 0.01)
    monkeypatch.setattr(warmup, "WARM_IDLE_S", 0.0)
    orch = _baseline_orch()
    orch._entry = SimpleNamespace(options=dict(ON))
    orch._hass = MagicMock()
    orch._hass.async_create_background_task = lambda coro, name: asyncio.ensure_future(coro)
    orch._tools = [_tool("get_entity"), _tool("web_search")]
    orch._tool_schemas_for = lambda message, voice, device: list(orch._tools)
    orch._build_system_prompt = AsyncMock(return_value=PROMPT)
    orch._provider = MagicMock()
    orch._provider.async_warm = AsyncMock(return_value=True)
    orch._provider.idle_unload_seconds = lambda: None
    orch._voice_in_use = lambda: True
    yield orch
    for task in orch._bg_tasks:
        task.cancel()


def _voice_turn(orch, seconds_ago: float) -> None:
    """A voice turn sent the current head ``seconds_ago``."""
    orch._note_prompt_head(PROMPT, list(orch._tools), True)
    orch._warm_at = time.monotonic() - seconds_ago
    orch._last_llm_at = time.monotonic() - seconds_ago


async def _ticks(n: int = 6) -> None:
    for _ in range(n):
        await asyncio.sleep(0.015)


async def test_unchanged_head_is_sent_again_after_the_interval(orch) -> None:
    _voice_turn(orch, 700)
    orch.async_start_warmup()
    await _ticks()
    assert orch._provider.async_warm.await_count == 1


async def test_not_before_the_interval(orch) -> None:
    _voice_turn(orch, 500)
    orch.async_start_warmup()
    await _ticks()
    orch._provider.async_warm.assert_not_awaited()


async def test_off_by_default(orch) -> None:
    orch._entry = SimpleNamespace(options={})
    _voice_turn(orch, 7000)
    orch.async_start_warmup()
    await _ticks()
    orch._provider.async_warm.assert_not_awaited()


async def test_ollama_keep_alive_shortens_the_interval(orch) -> None:
    """Empty keep_alive: Ollama unloads after 300 s, so 600 becomes 240."""
    orch._provider.idle_unload_seconds = lambda: 300.0
    _voice_turn(orch, 250)
    orch.async_start_warmup()
    await _ticks()
    assert orch._provider.async_warm.await_count == 1


async def test_ollama_keep_alive_not_yet_due(orch) -> None:
    orch._provider.idle_unload_seconds = lambda: 300.0
    _voice_turn(orch, 200)
    orch.async_start_warmup()
    await _ticks()
    orch._provider.async_warm.assert_not_awaited()


async def test_keep_alive_too_short_means_no_refresh_and_one_log_line(orch, caplog) -> None:
    orch._provider.idle_unload_seconds = lambda: 0.0
    _voice_turn(orch, 7000)
    with caplog.at_level(logging.INFO):
        orch.async_start_warmup()
        await _ticks()
    orch._provider.async_warm.assert_not_awaited()
    assert sum("too soon to refresh" in r.getMessage() for r in caplog.records) == 1


async def test_no_refresh_while_a_turn_runs(orch) -> None:
    _voice_turn(orch, 700)
    orch._turn_begin()
    orch._warm_at = time.monotonic() - 700
    orch._last_llm_at = time.monotonic() - 700
    orch.async_start_warmup()
    await _ticks()
    orch._provider.async_warm.assert_not_awaited()


async def test_a_turn_cancels_a_refresh_in_flight(orch) -> None:
    started = asyncio.Event()
    calls: list[asyncio.Task] = []

    async def _slow_warm(*a, **kw):
        calls.append(asyncio.current_task())
        started.set()
        await asyncio.sleep(10)
        return True

    orch._provider.async_warm = _slow_warm
    _voice_turn(orch, 700)
    orch.async_start_warmup()
    await asyncio.wait_for(started.wait(), 1)
    orch._turn_begin()
    await asyncio.sleep(0.01)
    assert calls[0].cancelled()
    orch._turn_end()


async def test_close_stops_the_loop(orch) -> None:
    orch.async_start_warmup()
    await _ticks(1)
    await orch._async_stop_warmup()
    assert orch._warm_task.done()


def test_refresh_seconds() -> None:
    assert warmup.refresh_seconds({}) is None
    assert warmup.refresh_seconds(ON) == 600
    assert warmup.refresh_seconds(ON, None) == 600
    assert warmup.refresh_seconds(ON, 300.0) == 240
    assert warmup.refresh_seconds(ON, 1800.0) == 600
    assert warmup.refresh_seconds(ON, 0.0) is None
    assert warmup.refresh_seconds(ON, 90.0) is None
    assert warmup.refresh_seconds(ON, 120.0) == 60


def test_option_reader() -> None:
    assert voice_prompt_refresh_seconds({}) is None
    assert voice_prompt_refresh_seconds({"voice_prompt_refresh_seconds": 300}) is None
    on = {"voice_prompt_refresh_enabled": True}
    assert voice_prompt_refresh_seconds(on) == 600
    assert voice_prompt_refresh_seconds({**on, "voice_prompt_refresh_seconds": 300}) == 300
    assert voice_prompt_refresh_seconds({**on, "voice_prompt_refresh_seconds": 5}) == 60
    assert voice_prompt_refresh_seconds({**on, "voice_prompt_refresh_seconds": 5000}) == 900
    assert voice_prompt_refresh_seconds({**on, "voice_prompt_refresh_seconds": 0}) == 600
    assert voice_prompt_refresh_seconds({**on, "voice_prompt_refresh_seconds": "x"}) == 600
    assert voice_prompt_refresh_seconds({"voice_prompt_refresh_enabled": "yes"}) is None


@pytest.mark.parametrize(
    ("value", "seconds"),
    [
        (None, 300.0),
        ("", 300.0),
        ("  ", 300.0),
        ("0", 0.0),
        ("600", 600.0),
        ("-1", None),
        ("-5m", None),
        ("30m", 1800.0),
        ("1h30m", 5400.0),
        ("1.5h", 5400.0),
        ("90s", 90.0),
        ("500ms", 0.5),
        ("24H", 86400.0),
        ("soon", 300.0),
        ("10x", 300.0),
        ("nan", 300.0),
    ],
)
def test_keep_alive_seconds(value, seconds) -> None:
    assert keep_alive_seconds(value) == seconds


def test_provider_reports_an_unload_only_for_ollama() -> None:
    provider = OpenAICompatProvider.__new__(OpenAICompatProvider)
    provider._keep_alive = None
    provider._is_ollama = True
    assert provider.idle_unload_seconds() == 300.0
    provider._keep_alive = "-1"
    assert provider.idle_unload_seconds() is None
    provider._keep_alive = "10m"
    assert provider.idle_unload_seconds() == 600.0
    provider._is_ollama = False
    assert provider.idle_unload_seconds() is None
    provider._is_ollama = None
    assert provider.idle_unload_seconds() is None


# ── the Advanced form ────────────────────────────────────────────────────────


def _advanced_keys(current: dict) -> dict:
    from .test_memory_option import _load_schemas

    schema = _load_schemas()._advanced_schema(current, MagicMock()).schema
    return {str(key): key for key in schema}


def test_advanced_form_defaults() -> None:
    keys = _advanced_keys({})
    assert keys["wait_line_delay"].default() == 2.0
    assert keys["voice_prompt_refresh_enabled"].default() is False
    assert keys["voice_prompt_refresh_seconds"].default() == 600
    # The wording has no default, so clearing the field clears the option.
    assert keys["wait_line_text"].description == {"suggested_value": ""}
    assert keys["tool_limit_text"].description == {"suggested_value": ""}
    # The default stays 10; only the highest choice grew.
    assert keys["max_tool_iterations"].default() == 10


def test_tool_call_limit_can_be_set_up_to_25() -> None:
    from .test_memory_option import _load_schemas

    module = _load_schemas()
    selector = module.selector
    selector.NumberSelectorConfig.reset_mock()
    keys = {str(k): k for k in module._advanced_schema({"max_tool_iterations": 25}, MagicMock()).schema}
    assert keys["max_tool_iterations"].default() == 25
    # The form's number box for the limit runs 1..25.
    assert any(
        call.kwargs.get("min") == 1 and call.kwargs.get("max") == 25
        for call in selector.NumberSelectorConfig.call_args_list
    )


def test_advanced_form_shows_saved_values() -> None:
    keys = _advanced_keys(
        {
            "wait_line_delay": 0,
            "wait_line_text": "Hang on.",
            "tool_limit_text": "Keep going?",
            "voice_prompt_refresh_enabled": True,
            "voice_prompt_refresh_seconds": 240,
        }
    )
    assert keys["wait_line_delay"].default() == 0
    assert keys["wait_line_text"].description == {"suggested_value": "Hang on."}
    assert keys["tool_limit_text"].description == {"suggested_value": "Keep going?"}
    assert keys["voice_prompt_refresh_enabled"].default() is True
    assert keys["voice_prompt_refresh_seconds"].default() == 240


def test_cleared_wording_is_removed_from_the_options() -> None:
    from custom_components.ai_plugin.option_values import merge_advanced_options

    merged = merge_advanced_options({"wait_line_text": "Hang on."}, {"wait_line_delay": 2})
    assert "wait_line_text" not in merged
    merged = merge_advanced_options({"tool_limit_text": "Keep going?"}, {"wait_line_delay": 2})
    assert "tool_limit_text" not in merged


@pytest.mark.parametrize("name", ["strings.json", "translations/en.json"])
def test_new_fields_have_labels(name) -> None:
    import json
    from pathlib import Path

    import custom_components.ai_plugin as integration

    text = json.loads((Path(integration.__file__).parent / name).read_text())
    step = text["options"]["step"]["advanced"]
    for field in (
        "wait_line_delay",
        "wait_line_text",
        "tool_limit_text",
        "voice_prompt_refresh_enabled",
        "voice_prompt_refresh_seconds",
    ):
        assert field in step["data"]
        assert field in step["data_description"]
