"""The live feed keeps its last turns across a restart."""

from __future__ import annotations

import asyncio

from custom_components.ai_plugin.activity import KEEP_ON_DISK, ActivityLog, async_keep_activity


class _Hass:
    def __init__(self) -> None:
        self.tasks: list[asyncio.Task] = []

    def async_create_task(self, coro):
        task = asyncio.ensure_future(coro)
        self.tasks.append(task)
        return task


def _turn(log: ActivityLog, n: int) -> None:
    log.record(text=f"question {n}", reply=f"answer {n}", seconds=1.0, device="sat")


async def _restart(store_data):
    """A fresh log loaded from what the last one stored."""
    from homeassistant.helpers.storage import Store

    hass = _Hass()
    log = ActivityLog()
    original_init = Store.__init__

    def _init(self, *a, **k):
        original_init(self, *a, **k)
        self.data = store_data

    Store.__init__ = _init
    try:
        undo = await async_keep_activity(hass, "e1", log)
    finally:
        Store.__init__ = original_init
    return hass, log, undo


async def test_the_last_turns_come_back_after_a_restart() -> None:
    hass, log, _ = await _restart(None)
    assert list(log.turns) == []
    for n in range(30):
        _turn(log, n)
    await asyncio.gather(*hass.tasks)
    stored = log.to_store()
    assert len(stored["turns"]) == KEEP_ON_DISK == 20

    _, again, _ = await _restart(stored)
    texts = [t["text"] for t in again.turns]
    assert texts[0] == "question 29" and texts[-1] == "question 10"
    assert len(texts) == 20


async def test_restored_turns_are_not_counted_again() -> None:
    stored = {"turns": [{
        "time": "2026-11-27T22:30:16+00:00", "text": "Turn off backlight.",
        "reply": "Which one?", "seconds": 3.5, "device": "sat", "kind": "answered",
        "tools": ["search_entities"], "safeguards": ["action_retry"],
    }]}
    _, log, _ = await _restart(stored)
    assert log.turns[0]["text"] == "Turn off backlight."
    assert log.counts["turns"] == 0
    assert log.as_dict()["turns"][0]["tools"] == ["search_entities"]


async def test_a_new_turn_goes_before_the_restored_ones() -> None:
    stored = {"turns": [{
        "time": "t", "text": "old", "reply": "r", "seconds": 1, "device": None,
        "kind": "answered", "tools": [], "safeguards": [],
    }]}
    hass, log, _ = await _restart(stored)
    _turn(log, 1)
    assert [t["text"] for t in log.turns] == ["question 1", "old"]
    await asyncio.gather(*hass.tasks)


async def test_broken_stored_turns_are_skipped() -> None:
    _, log, _ = await _restart({"turns": [{"text": "half a turn"}, "junk", None]})
    assert list(log.turns) == []
    _, log, _ = await _restart({"turns": "junk"})
    assert list(log.turns) == []


async def test_after_unload_nothing_more_is_stored() -> None:
    hass, log, undo = await _restart(None)
    undo()
    _turn(log, 1)
    assert hass.tasks == []


async def test_every_turn_has_an_id_restored_ones_too() -> None:
    stored = {"turns": [{
        "time": "t", "text": "old, stored before ids", "reply": "r", "seconds": 1,
        "device": None, "kind": "answered", "tools": [], "safeguards": [],
    }]}
    hass, log, _ = await _restart(stored)
    _turn(log, 1)
    ids = [t["id"] for t in log.turns]
    assert all(ids) and len(set(ids)) == 2
    await asyncio.gather(*hass.tasks)


async def test_a_deleted_turn_leaves_the_feed_and_the_stored_copy() -> None:
    hass, log, _ = await _restart(None)
    for n in range(3):
        _turn(log, n)
    await asyncio.gather(*hass.tasks)
    gone = next(t for t in log.turns if t["text"] == "question 1")
    assert log.delete(gone["id"]) is True
    await asyncio.gather(*hass.tasks)
    assert [t["text"] for t in log.turns] == ["question 2", "question 0"]
    assert log.counts["turns"] == 3  # what happened, not what is shown

    _, again, _ = await _restart(log.to_store())
    assert [t["text"] for t in again.turns] == ["question 2", "question 0"]
    # The id survives the restart, so the panel can still delete it.
    assert again.delete(next(iter(again.turns))["id"]) is True


async def test_deleting_an_unknown_turn_changes_nothing() -> None:
    hass, log, _ = await _restart(None)
    _turn(log, 1)
    await asyncio.gather(*hass.tasks)
    before = len(hass.tasks)
    assert log.delete("nope") is False
    assert len(log.turns) == 1 and len(hass.tasks) == before


def test_the_panel_has_the_delete_command_and_button() -> None:
    """api.py needs Home Assistant's websocket module, so read the source."""
    from pathlib import Path

    panel = Path(__file__).parents[3] / "custom_components" / "ai_plugin" / "panel"
    api = (panel / "api.py").read_text()
    assert '"ai_plugin/activity/delete"' in api and "    ws_activity_delete,\n)" in api
    js = (panel / "frontend" / "ai-plugin-panel.js").read_text()
    assert 'data-act="turndel"' in js and '"ai_plugin/activity/delete"' in js
