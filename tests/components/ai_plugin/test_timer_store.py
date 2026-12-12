"""Voice timers on Home Assistant 2026.12: async manager calls and timer lists.

2026.12 removed the timer manager's plain methods (cancel_timer, pause_timer,
add_time, ...) for coroutines, and keeps the timers a satellite starts
without a conversation command in that satellite's timer_list entity, where
the plugin's tools did not look.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import StrEnum
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

from custom_components.ai_plugin.panel.logic import timer_rows
from custom_components.ai_plugin.tools.ha_local import (
    _TIMER_DATA_KEY,
    HALocalToolRegistry,
    timer_store,
)

from .test_timer_manage import FakeTimer, _announce

_NOW = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)


class AsyncManager:
    """The 2026.12 timer manager: coroutines only."""

    def __init__(self, *timers: FakeTimer) -> None:
        self.timers = {t.id: t for t in timers}
        self.calls: list[tuple] = []

    async def async_cancel_timer(self, timer_id: str) -> None:
        self.calls.append(("cancel", timer_id))
        self.timers.pop(timer_id)

    async def async_pause_timer(self, timer_id: str) -> None:
        self.calls.append(("pause", timer_id))

    async def async_unpause_timer(self, timer_id: str) -> None:
        self.calls.append(("unpause", timer_id))

    async def async_add_time(self, timer_id: str, duration: timedelta) -> None:
        self.calls.append(("add", timer_id, duration))


class TimerStatus(StrEnum):
    ACTIVE = "active"
    PAUSED = "paused"
    FINISHED = "finished"
    CANCELLED = "cancelled"


@dataclass
class TimerItem:
    timer_id: str
    name: str | None
    status: TimerStatus
    created_duration: timedelta
    total_duration: timedelta
    left: timedelta

    def remaining_at(self, now: datetime) -> timedelta:
        return self.left


class FakeTimerList:
    def __init__(self, *items: TimerItem) -> None:
        self.timers = list(items)
        self.calls: list[tuple] = []

    async def async_cancel_timer(self, timer_id: str) -> None:
        self.calls.append(("cancel", timer_id))

    async def async_pause_timer(self, timer_id: str) -> None:
        self.calls.append(("pause", timer_id))

    async def async_unpause_timer(self, timer_id: str) -> None:
        self.calls.append(("unpause", timer_id))

    async def async_add_time(self, timer_id: str, duration: timedelta) -> None:
        self.calls.append(("add", timer_id, duration))


def _item(timer_id, name, status, minutes_left, set_minutes=10):
    return TimerItem(
        timer_id, name, status, timedelta(minutes=set_minutes),
        timedelta(minutes=set_minutes), timedelta(minutes=minutes_left),
    )


def _hass(manager, lists: dict[str, tuple[str, FakeTimerList]] | None = None):
    """A hass with a timer manager and timer list entities
    (entity_id -> (device_id, entity))."""
    hass = MagicMock()
    hass.config.language = "en"
    hass.data = {_TIMER_DATA_KEY: manager}
    hass._lists = lists or {}
    return hass


def _with_lists(hass):
    """Patch in timer_list, the entity registry and the areas for `hass`."""
    lists = hass._lists
    module = ModuleType("homeassistant.components.timer_list")
    module.async_get_timer_list_entity = lambda h, eid: lists[eid][1] if eid in lists else None
    ent_reg = SimpleNamespace(entities={
        eid: SimpleNamespace(
            domain="timer_list", entity_id=eid, disabled=False,
            device_id=dev, area_id="kitchen",
        )
        for eid, (dev, _e) in lists.items()
    } | {"light.x": SimpleNamespace(domain="light", entity_id="light.x", disabled=False)})
    area_reg = SimpleNamespace(async_get_area=lambda a: SimpleNamespace(name="Kitchen"))
    return (
        patch.dict(sys.modules, {"homeassistant.components.timer_list": module}),
        patch("homeassistant.helpers.entity_registry.async_get", lambda h: ent_reg),
        patch("homeassistant.helpers.area_registry.async_get", lambda h: area_reg),
        patch.object(timer_store.dt_util, "utcnow", lambda: _NOW, create=True),
    )


async def _call(hass, tool, args=None, device_id="dev1", msg=""):
    reg = HALocalToolRegistry(hass)
    patches = _with_lists(hass)
    with patches[0], patches[1], patches[2], patches[3], patch(
        "custom_components.ai_plugin.tools.ha_local.timers.intent.async_handle",
    ) as handle:
        out = await reg.call_tool(
            tool, args or {}, device_id=device_id, language="en", user_message=msg
        )
    handle.assert_not_called()
    return out


async def test_announce_timer_is_cancelled_with_the_new_coroutine() -> None:
    mgr = AsyncManager(FakeTimer("t1", None, "dev1", 300, conversation_command=_announce()))
    out = await _call(_hass(mgr), "cancel_timer")
    assert mgr.calls == [("cancel", "t1")]
    assert out == "Cancelled the timer (5 min were left)."


async def test_pause_resume_and_add_use_the_coroutines() -> None:
    mgr = AsyncManager(FakeTimer("t1", "pasta", "dev1", 300))
    hass = _hass(mgr)
    await _call(hass, "pause_timer")
    mgr.timers["t1"].is_active = False
    await _call(hass, "unpause_timer")
    mgr.timers["t1"].is_active = True
    out = await _call(hass, "increase_timer", {"minutes": 2}, msg="add 2 minutes")
    assert mgr.calls == [
        ("pause", "t1"), ("unpause", "t1"), ("add", "t1", timedelta(minutes=2)),
    ]
    assert out == "Added 2 min; timer 'pasta' now has 7 min left."
    out = await _call(hass, "decrease_timer", {"minutes": 10}, msg="take off 10 minutes")
    assert mgr.calls[-1] == ("add", "t1", timedelta(minutes=-10))
    assert out == "Removed 10 min; timer 'pasta' has run out."


async def test_status_and_cancel_reach_a_satellites_timer_list() -> None:
    """Announce off (the default): a satellite with a timer list keeps the
    timer there, and status answered "No timers are running."."""
    tlist = FakeTimerList(
        _item("a", "eggs", TimerStatus.ACTIVE, 4),
        _item("b", None, TimerStatus.FINISHED, 0),
        _item("c", None, TimerStatus.CANCELLED, 0),
    )
    hass = _hass(AsyncManager(), {"timer_list.kitchen_timers": ("dev1", tlist)})
    out = await _call(hass, "timer_status")
    assert out == "timer 'eggs': 4 min left (set for 10 min)"
    out = await _call(hass, "cancel_timer", {"name": "eggs"})
    assert tlist.calls == [("cancel", "a")]
    assert out == "Cancelled timer 'eggs' (4 min were left)."


async def test_cancel_all_covers_both_places() -> None:
    tlist = FakeTimerList(_item("a", None, TimerStatus.PAUSED, 4))
    mgr = AsyncManager(FakeTimer("t1", None, "dev2", 60, conversation_command=_announce()))
    hass = _hass(mgr, {"timer_list.kitchen_timers": ("dev1", tlist)})
    reg = HALocalToolRegistry(hass)
    reg._area_named_in_message = lambda message: None
    patches = _with_lists(hass)
    with patches[0], patches[1], patches[2], patches[3]:
        out = await reg.call_tool(
            "cancel_timer", {}, device_id="dev1", language="en",
            user_message="Cancel all my timers.",
        )
    assert out == "Cancelled 2 timers."
    assert mgr.calls == [("cancel", "t1")] and tlist.calls == [("cancel", "a")]


def test_before_2026_12_there_are_no_timer_lists() -> None:
    mgr = AsyncManager(FakeTimer("t1", None, "dev1", 60))
    with patch.dict(sys.modules, {"homeassistant.components.timer_list": None}):
        timers = timer_store.all_timers(_hass(mgr))
    assert [t.id for t in timers] == ["t1"]


def test_the_panel_rows_soonest_first_paused_last() -> None:
    tlist = FakeTimerList(
        _item("a", "eggs", TimerStatus.ACTIVE, 4),
        _item("b", " ", TimerStatus.PAUSED, 1),
    )
    mgr = AsyncManager(
        FakeTimer("t1", "pasta", "dev2", 600, conversation_command=_announce("pasta"),
                  start_minutes=12),
        FakeTimer("t2", None, "dev2", 30, conversation_command="turn off the lights"),
    )
    hass = _hass(mgr, {"timer_list.kitchen_timers": ("dev1", tlist)})
    patches = _with_lists(hass)
    with patches[0], patches[1], patches[2], patches[3]:
        rows = timer_rows(timer_store.all_timers(hass), {"dev1": "Kitchen satellite"}.get)
    assert rows == [
        {"id": "a", "name": "eggs", "left": 240, "total": 600, "running": True,
         "device": "Kitchen satellite", "area": "Kitchen"},
        {"id": "t1", "name": "pasta", "left": 600, "total": 720, "running": True,
         "device": None, "area": None},
        {"id": "b", "name": None, "left": 60, "total": 600, "running": False,
         "device": "Kitchen satellite", "area": "Kitchen"},
    ]
