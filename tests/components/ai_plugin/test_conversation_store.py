"""Conversations go on after a reload or a Home Assistant restart."""

from __future__ import annotations

from datetime import datetime, timezone
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from .test_conversation import _entity_for_continue  # isort: skip (stubs HA first)

from custom_components.ai_plugin import conversation as module
from custom_components.ai_plugin.const import DOMAIN
from custom_components.ai_plugin.context_manager import ContextManager
from custom_components.ai_plugin.conversation_store import (
    ConversationStore,
    diary_meta_from_store,
    diary_meta_to_store,
)

RECIPE = [
    {"role": "user", "content": "Give me a recipe for butter cookies."},
    {"role": "assistant", "content": "Cream 250 g butter with 100 g sugar."},
]


def test_history_round_trip_and_expiry() -> None:
    old = ContextManager(max_tokens=8192)
    old._history = {"fresh": list(RECIPE), "stale": list(RECIPE), "empty": []}
    now = time.monotonic()
    old._last_used = {"fresh": now - 60, "stale": now - 7 * 3600, "empty": now}
    stored = old.export()
    assert set(stored) == {"fresh", "stale"}

    new = ContextManager(max_tokens=8192)
    assert new.restore(stored, extra_idle_s=30) == ["fresh"]
    assert new._history["fresh"] == RECIPE
    assert time.monotonic() - new._last_used["fresh"] == pytest.approx(90, abs=1)


def test_downtime_counts_towards_idle() -> None:
    cm = ContextManager(max_tokens=8192)
    assert cm.restore({"c": {"messages": RECIPE, "idle_s": 60}}, extra_idle_s=6 * 3600) == []


def test_bad_entries_are_skipped() -> None:
    cm = ContextManager(max_tokens=8192)
    assert cm.restore({"a": "x", "b": {"messages": "x"}, "c": {"messages": [], "idle_s": "?"}}) == []


async def test_an_unreadable_store_starts_afresh() -> None:
    store = ConversationStore(MagicMock(), "e1")

    async def _broken():
        raise ValueError("bad json")

    store._store.async_load = _broken
    await store.async_load()
    assert store.loaded == {}


def test_diary_turns_round_trip() -> None:
    meta = {
        "turns": [{"role": "user", "content": "hi"}], "owner": "person.anna", "mixed": False,
        "language": "en", "last": 100.0, "when": datetime(2026, 12, 9, tzinfo=timezone.utc),
        "known": {"b", "a"}, "home": ["Any reminders? A scan."],
    }
    raw = diary_meta_to_store(meta, now=160.0)
    assert raw["idle_s"] == 60.0 and raw["known"] == ["a", "b"]
    back = diary_meta_from_store(raw, extra_s=10.0, now=1000.0)
    assert back["last"] == 930.0 and back["known"] == {"a", "b"} and back["when"] == meta["when"]
    assert back["home"] == meta["home"]
    del raw["home"]  # stored by an older version
    assert diary_meta_from_store(raw, extra_s=0, now=1000.0)["home"] == []


# ── the entity: stored on unload, picked up after the reload ─────────────────


def _entity_with_store(store):
    entity = _entity_for_continue({})
    orch = SimpleNamespace(
        _context_mgr=ContextManager(max_tokens=8192),
        _last_entities={},
        _diary_convs={},
        is_voice_device=MagicMock(return_value=True),
    )
    entity._orchestrator = orch
    entity.hass = SimpleNamespace(data={DOMAIN: {entity._entry.entry_id: {"conversations": store}}})
    return entity


async def test_a_satellite_finds_its_conversation_after_a_reload() -> None:
    store = ConversationStore(MagicMock(), "e1")
    before = _entity_with_store(store)
    with patch.object(module.time, "monotonic", return_value=5000.0):
        history_id = before._satellite_history_id("sat", "A", "en")
    before._orchestrator._context_mgr._history[history_id] = list(RECIPE)
    before._orchestrator._context_mgr._last_used[history_id] = time.monotonic()
    before._orchestrator._last_entities[history_id] = "light.kitchen"
    before._satellite_conversations["sat"] = (time.monotonic() - 30, history_id, "en")
    await store.async_save(before._conversation_snapshot())

    store.loaded = await store._store.async_load()
    after = _entity_with_store(store)
    after._restore_conversations()
    # Home Assistant gives the satellite's next turn a new conversation id.
    assert after._satellite_history_id("sat", "B", "en") == "A"
    assert after._orchestrator._context_mgr._history["A"] == RECIPE
    assert after._orchestrator._last_entities["A"] == "light.kitchen"
    assert store.loaded == {}


async def test_a_satellite_quiet_too_long_starts_over() -> None:
    store = ConversationStore(MagicMock(), "e1")
    before = _entity_with_store(store)
    before._orchestrator._context_mgr._history["A"] = list(RECIPE)
    before._orchestrator._context_mgr._last_used["A"] = time.monotonic()
    before._satellite_conversations = {"sat": (time.monotonic() - 20 * 60, "A", "en")}
    await store.async_save(before._conversation_snapshot())

    store.loaded = await store._store.async_load()
    after = _entity_with_store(store)
    after._restore_conversations()
    assert after._satellite_history_id("sat", "B", "en") == "B"


async def test_the_turn_is_stored_on_unload() -> None:
    store = ConversationStore(MagicMock(), "e1")
    entity = _entity_with_store(store)
    entity._orchestrator._context_mgr._history["A"] = list(RECIPE)
    entity._orchestrator._context_mgr._last_used["A"] = time.monotonic()

    async def _close():
        return None

    entity._orchestrator.async_close = _close
    await entity.async_will_remove_from_hass()
    saved = await store._store.async_load()
    assert saved["histories"]["A"]["messages"] == RECIPE
    import json

    json.dumps(saved)  # Home Assistant stores it as JSON


def test_a_finished_turn_is_stored_soon() -> None:
    store = ConversationStore(MagicMock(), "e1")
    entity = _entity_with_store(store)
    entity._orchestrator._context_mgr._history["A"] = list(RECIPE)
    entity._save_conversations_later()
    assert store._store.data["histories"]["A"]["messages"] == RECIPE


async def test_a_written_conversation_leaves_the_store() -> None:
    """It stayed there until the next turn, so a restart before that wrote the
    same note a second time (2026-12-27)."""
    store = ConversationStore(MagicMock(), "e1")
    entity = _entity_with_store(store)
    orch = entity._orchestrator
    orch.async_start_warmup = MagicMock()
    base = next(b for b in type(entity).__mro__[1:] if b is not object)
    with patch.object(base, "async_added_to_hass", AsyncMock(), create=True):
        await entity.async_added_to_hass()
    orch._diary_convs["A"] = {"turns": list(RECIPE), "last": 1.0}
    entity._save_conversations_later()
    assert "A" in store._store.data["diary"]
    orch._diary_convs.clear()
    orch.on_diary_written()
    assert store._store.data["diary"] == {}
