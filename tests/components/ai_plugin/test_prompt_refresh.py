"""Re-sending an unchanged voice prompt head (voice_prompt_refresh_seconds).

The read-in of a changed head and the choice of servers are upstream's
(prompt_warmup); this is only the periodic refresh on top of them.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from custom_components.ai_plugin.const import (
    CONF_VOICE_PROMPT_REFRESH_ENABLED as ENABLED,
    CONF_VOICE_PROMPT_REFRESH_SECONDS as KEY,
    DEFAULT_VOICE_PROMPT_REFRESH_ENABLED,
    DEFAULT_VOICE_PROMPT_REFRESH_SECONDS,
    VOICE_PROMPT_REFRESH_MAX_S,
    VOICE_PROMPT_REFRESH_MIN_S,
)
from custom_components.ai_plugin.exceptions import BackendUnreachable
from custom_components.ai_plugin.option_values import (
    voice_prompt_refresh_enabled,
    voice_prompt_refresh_interval,
)
from custom_components.ai_plugin.orchestrator.warmup import refresh_seconds

from .test_prompt_warmup import _ticks, orch  # noqa: F401  (fixture)

PROMPT = "You are a voice assistant."


def _head_known(orch) -> None:  # noqa: F811
    """The model last got the current head from a voice turn."""
    orch._note_prompt_head(PROMPT, list(orch._tools), True)


# --- the setting ------------------------------------------------------------


def test_default_is_off_with_a_ten_minute_interval() -> None:
    assert DEFAULT_VOICE_PROMPT_REFRESH_ENABLED is False
    assert DEFAULT_VOICE_PROMPT_REFRESH_SECONDS == 600
    assert voice_prompt_refresh_enabled({}) is False
    assert voice_prompt_refresh_interval({}) == 600
    assert refresh_seconds({}) is None


def test_turning_it_on_without_an_interval_uses_ten_minutes() -> None:
    assert refresh_seconds({ENABLED: True}) == 600


def test_the_switch_off_wins_over_a_saved_interval() -> None:
    assert refresh_seconds({ENABLED: False, KEY: 300}) is None


@pytest.mark.parametrize("raw, expected", [
    (1, VOICE_PROMPT_REFRESH_MIN_S),
    (59, VOICE_PROMPT_REFRESH_MIN_S),
    (60, 60),
    (120, 120),
    (300, 300),
    (300.0, 300),
    (900, 900),
    (5000, VOICE_PROMPT_REFRESH_MAX_S),
])
def test_range_is_60_to_900_when_on(raw, expected) -> None:
    assert refresh_seconds({ENABLED: True, KEY: raw}) == expected


@pytest.mark.parametrize("raw", [0, -5, None, "300", True, False, float("nan"), [], 0.0])
def test_an_unusable_interval_becomes_the_default_when_on(raw) -> None:
    assert refresh_seconds({ENABLED: True, KEY: raw}) == 600


@pytest.mark.parametrize("raw", [1, 59, 60, 300, 300.0, 900, 5000])
def test_options_saved_before_the_switch_keep_working(raw) -> None:
    """A positive interval with no switch saved meant on; it stays on at the
    same (clamped) interval."""
    assert voice_prompt_refresh_enabled({KEY: raw}) is True
    assert refresh_seconds({KEY: raw}) == min(
        max(raw, VOICE_PROMPT_REFRESH_MIN_S), VOICE_PROMPT_REFRESH_MAX_S
    )


@pytest.mark.parametrize("raw", [0, -5, None, "300", True, False, float("nan"), [], 0.0])
def test_options_saved_before_the_switch_with_no_usable_interval_stay_off(raw) -> None:
    assert voice_prompt_refresh_enabled({KEY: raw}) is False
    assert refresh_seconds({KEY: raw}) is None


@pytest.mark.parametrize("switch", [None, "yes", 1, 0, []])
def test_a_switch_that_is_not_a_boolean_is_ignored(switch) -> None:
    assert voice_prompt_refresh_enabled({ENABLED: switch}) is False
    assert voice_prompt_refresh_enabled({ENABLED: switch, KEY: 300}) is True


def test_the_option_is_in_the_advanced_form(monkeypatch) -> None:
    """The config-flow suite needs a real Home Assistant and is skipped here,
    so load the schema module alone, against a stand-in for the selectors."""
    import importlib.util
    import sys
    import types
    from pathlib import Path
    from unittest.mock import MagicMock

    import custom_components.ai_plugin as pkg

    folder = Path(pkg.__file__).parent / "config_flow"
    selector = MagicMock()
    package = types.ModuleType("custom_components.ai_plugin.config_flow")
    package.__path__ = [str(folder)]  # no __init__: it needs real Home Assistant
    name = "custom_components.ai_plugin.config_flow.schemas"
    spec = importlib.util.spec_from_file_location(name, folder / "schemas.py")
    schemas = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "custom_components.ai_plugin.config_flow", package)
    monkeypatch.setitem(sys.modules, name, schemas)
    monkeypatch.setitem(sys.modules, "homeassistant.helpers.selector", selector)
    monkeypatch.setattr(sys.modules["homeassistant.helpers"], "selector", selector, raising=False)
    spec.loader.exec_module(schemas)

    def form(options):
        return {str(k): k for k in schemas._advanced_schema(options, None).schema}

    keys = form({})
    assert keys[ENABLED].default() is False  # off by default
    assert keys[KEY].default() == 600  # ten minutes when switched on
    assert "prompt_warmup" in keys
    assert any(
        c.kwargs.get("min") == VOICE_PROMPT_REFRESH_MIN_S
        and c.kwargs.get("max") == VOICE_PROMPT_REFRESH_MAX_S
        for c in selector.NumberSelectorConfig.call_args_list
    )

    chosen = form({ENABLED: True, KEY: 120})  # a configured interval is shown
    assert chosen[ENABLED].default() is True
    assert chosen[KEY].default() == 120

    legacy = form({KEY: 300})  # saved before the switch existed
    assert legacy[ENABLED].default() is True
    assert legacy[KEY].default() == 300
    legacy_off = form({KEY: 0})
    assert legacy_off[ENABLED].default() is False
    assert legacy_off[KEY].default() == 600


# --- the loop -----------------------------------------------------------------


async def test_off_an_unchanged_head_is_never_sent_again(orch) -> None:  # noqa: F811
    orch._entry.options = {ENABLED: False, KEY: 60}
    _head_known(orch)
    orch._warm_at -= 10_000
    orch.async_start_warmup()
    await _ticks()
    orch._provider.async_warm.assert_not_awaited()


async def test_a_head_the_model_got_recently_is_not_refreshed(orch) -> None:  # noqa: F811
    orch._entry.options = {KEY: 900}
    _head_known(orch)
    orch.async_start_warmup()
    await _ticks()
    orch._provider.async_warm.assert_not_awaited()


async def test_a_stale_unchanged_head_is_sent_again_at_once(orch) -> None:  # noqa: F811
    """No two-check debounce for it: the head did not change."""
    orch._entry.options = {KEY: 60}
    _head_known(orch)
    orch._warm_at -= 61
    orch.async_start_warmup()
    await _ticks(2)
    orch._provider.async_warm.assert_awaited_once_with(
        [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": "."},
        ],
        orch._tools,
    )


async def test_a_successful_refresh_restarts_the_clock(orch) -> None:  # noqa: F811
    orch._entry.options = {KEY: 60}
    _head_known(orch)
    orch._warm_at -= 61
    before = orch._warm_at
    orch.async_start_warmup()
    await _ticks()
    assert orch._warm_at > before + 60
    assert orch._provider.async_warm.await_count == 1  # not again next check


async def test_a_voice_turn_restarts_the_clock(orch) -> None:  # noqa: F811
    orch._entry.options = {KEY: 60}
    _head_known(orch)
    orch._warm_at -= 61
    _head_known(orch)  # a real voice turn with the same head
    orch.async_start_warmup()
    await _ticks()
    orch._provider.async_warm.assert_not_awaited()


async def test_a_text_turn_makes_the_voice_head_unknown_not_stale(orch) -> None:  # noqa: F811
    """After a text turn the head is read in as a change (debounced), and the
    refresh clock plays no part."""
    orch._entry.options = {KEY: 60}
    _head_known(orch)
    orch._note_prompt_head("You are a chat assistant.", [], False)
    assert orch._warm_head is None
    orch.async_start_warmup()
    await _ticks()
    assert orch._provider.async_warm.await_count == 1


async def test_a_changed_head_still_needs_two_checks(orch) -> None:  # noqa: F811
    orch._entry.options = {KEY: 60}
    _head_known(orch)
    orch._tools = [*orch._tools, {"type": "function", "function": {"name": "new"}}]
    seen = []

    async def _warm(messages, tools):
        seen.append(len(tools))
        return True

    orch._provider.async_warm = AsyncMock(side_effect=_warm)
    orch.async_start_warmup()
    await _ticks()
    assert seen == [3]


async def test_a_failed_refresh_backs_off_and_keeps_the_old_clock(orch) -> None:  # noqa: F811
    orch._entry.options = {KEY: 60}
    orch._provider.async_warm = AsyncMock(side_effect=BackendUnreachable("down"))
    _head_known(orch)
    orch._warm_at -= 61
    stamp = orch._warm_at
    orch.async_start_warmup()
    await _ticks(10)
    assert orch._provider.async_warm.await_count == 1  # then 60 s of waiting
    assert orch._warm_at == stamp
    assert not all(t.done() for t in orch._bg_tasks)


async def test_a_server_that_is_not_warmed_is_not_refreshed_either(orch) -> None:  # noqa: F811
    """The provider decides which servers (None: not warmed); the loop ends."""
    orch._entry.options = {KEY: 60}
    orch._provider.async_warm = AsyncMock(return_value=None)
    _head_known(orch)
    orch._warm_at -= 61
    orch.async_start_warmup()
    await _ticks()
    assert orch._provider.async_warm.await_count == 1
    assert all(t.done() for t in orch._bg_tasks)


# --- races with the foreground ----------------------------------------------


async def _start_slow_refresh(orch):  # noqa: F811
    async def _forever(messages, tools):
        await asyncio.Event().wait()

    orch._entry.options = {KEY: 60}
    orch._provider.async_warm = AsyncMock(side_effect=_forever)
    _head_known(orch)
    orch._warm_at -= 61
    orch.async_start_warmup()
    await _ticks()
    call = orch._warm_call
    assert call is not None and not call.done()
    return call


async def test_a_voice_turn_with_the_same_head_cancels_a_refresh(orch) -> None:  # noqa: F811
    """Unlike a read-in of a changed head, a refresh gains the turn nothing."""
    call = await _start_slow_refresh(orch)
    _head_known(orch)
    await asyncio.sleep(0)
    assert call.cancelled()
    await _ticks(2)
    assert not all(t.done() for t in orch._bg_tasks)  # the loop goes on


async def test_a_turn_cancels_a_refresh_as_soon_as_it_begins(orch) -> None:  # noqa: F811
    call = await _start_slow_refresh(orch)
    orch._turn_begin()
    await asyncio.sleep(0)
    assert call.cancelled()
    orch._turn_end()


async def test_a_cancelled_refresh_does_not_count_as_a_failure(orch) -> None:  # noqa: F811
    call = await _start_slow_refresh(orch)
    orch._turn_begin()
    orch._turn_end()
    await _ticks(3)
    assert call.cancelled()
    assert orch._warm_at < orch._last_llm_at  # clock not restarted by it
    assert orch._provider.async_warm.await_count >= 1


async def test_no_refresh_starts_while_a_turn_runs(orch) -> None:  # noqa: F811
    orch._entry.options = {KEY: 60}
    _head_known(orch)
    orch._warm_at -= 61
    orch._turn_begin()
    orch.async_start_warmup()
    await _ticks()
    orch._provider.async_warm.assert_not_awaited()
    orch._turn_end()


async def test_a_turn_that_begins_while_the_head_is_built_stops_the_refresh(orch) -> None:  # noqa: F811
    orch._entry.options = {KEY: 60}
    _head_known(orch)
    orch._warm_at -= 61

    async def _build(voice_mode):
        orch._turn_begin()  # a turn starts during the await
        return PROMPT

    orch._build_system_prompt = AsyncMock(side_effect=_build)
    orch.async_start_warmup()
    await _ticks()
    orch._provider.async_warm.assert_not_awaited()


async def test_a_read_in_of_the_same_head_is_still_left_to_finish(orch) -> None:  # noqa: F811
    """Upstream's rule for a changed head is unchanged by the refresh."""
    release = asyncio.Event()

    async def _slow(messages, tools):
        await release.wait()
        return True

    orch._provider.async_warm = AsyncMock(side_effect=_slow)
    orch.async_start_warmup()
    await _ticks()
    call = orch._warm_call
    assert call is not None and not orch._warm_call_refresh
    orch._turn_begin()
    _head_known(orch)
    await asyncio.sleep(0)
    assert not call.cancelled()
    release.set()
    orch._turn_end()


async def test_async_process_counts_the_turn(orch) -> None:  # noqa: F811
    seen = []

    async def _turn(*args, **kwargs):
        seen.append(orch._turn_active)
        raise RuntimeError("boom")

    orch._process_turn = _turn
    with pytest.raises(RuntimeError):
        await orch.async_process("hi", "c", "en")
    assert seen == [1]
    assert orch._turn_active == 0


# --- unload ----------------------------------------------------------------


async def test_closing_cancels_a_refresh_and_waits_for_it(orch) -> None:  # noqa: F811
    orch._web_search = None
    orch._browse_url = None
    orch._provider.async_close = AsyncMock()
    call = await _start_slow_refresh(orch)
    await orch.async_close()
    assert call.cancelled()
    assert orch._warm_call is None
    assert all(t.done() for t in orch._bg_tasks)
    orch._provider.async_close.assert_awaited_once()


async def test_closing_without_a_loop_is_fine(orch) -> None:  # noqa: F811
    orch._web_search = None
    orch._browse_url = None
    orch._provider.async_close = AsyncMock()
    await orch.async_close()
    orch._provider.async_close.assert_awaited_once()
