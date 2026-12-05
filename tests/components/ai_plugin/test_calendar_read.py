"""Reading the calendars for the exact days asked about.

Home Assistant's own calendar tool reads from now to the end of today, or a
week; asked about tomorrow, a model read today's events out as tomorrow's
(reported on a fork, 2026-12-03). The reader takes whole days.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from .test_tool_switches import _calls, _names, _off, _scheduled_orch  # isort: skip (stubs HA first)

from custom_components.ai_plugin import const as c
from custom_components.ai_plugin.shortcuts import registry
from custom_components.ai_plugin.tools.calendar_read import (
    READ_TOOL_NAME,
    async_read_events,
)

TZ = ZoneInfo("Europe/Berlin")
# A Thursday afternoon.
NOW = datetime(2026, 12, 3, 15, 0, tzinfo=TZ)


def _at(day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, day, hour, minute, tzinfo=TZ)


def _event(summary, start, end=None, location=None):
    if end is None:
        end = start + timedelta(hours=1) if isinstance(start, datetime) else start + timedelta(days=1)
    return SimpleNamespace(summary=summary, start=start, end=end, location=location)


def _hass(calendars: dict[str, tuple[str, list]], exposed: set[str] | None = None):
    """calendars: entity_id -> (name, events). Every one exposed unless named."""
    hass = MagicMock()
    hass.states.async_all = MagicMock(return_value=[
        SimpleNamespace(entity_id=eid, attributes={"friendly_name": name, "supported_features": 0})
        for eid, (name, _) in calendars.items()
    ])
    entities = {}
    for eid, (_, events) in calendars.items():
        async def _get(_hass, start, end, _events=events):
            return [
                e for e in _events
                if _end(e) > start and _begin(e) < end
            ]
        entities[eid] = SimpleNamespace(async_get_events=AsyncMock(side_effect=_get))
    hass.data = {"calendar": SimpleNamespace(get_entity=entities.get)}
    hass.entities = entities
    return hass


def _begin(e) -> datetime:
    s = e.start
    return s if isinstance(s, datetime) else datetime.combine(s, datetime.min.time(), tzinfo=TZ)


def _end(e) -> datetime:
    s = e.end
    return s if isinstance(s, datetime) else datetime.combine(s, datetime.min.time(), tzinfo=TZ)


@pytest.fixture
def exposed():
    with patch.object(registry, "is_exposed", return_value=True) as mock:
        yield mock


TODAY_DENTIST = _event("Dentist", _at(3, 9), _at(3, 10))
TODAY_YOGA = _event("Yoga", _at(3, 18), _at(3, 19))
TOMORROW_VIEWING = _event("House viewing", _at(4, 16, 30), _at(4, 17, 30))


async def test_tomorrow_is_tomorrow_whole_day(exposed) -> None:
    hass = _hass({"calendar.home": ("Home", [TODAY_DENTIST, TODAY_YOGA, TOMORROW_VIEWING])})
    out = await async_read_events(hass, {"day": "tomorrow"}, NOW)
    assert out == (
        "Events on Friday 2026-12-04 (tomorrow):\n"
        "Friday 2026-12-04 (tomorrow):\n"
        "- House viewing, 16:30 to 17:30"
    )
    hass.entities["calendar.home"].async_get_events.assert_awaited_once_with(
        hass, _at(4, 0), _at(5, 0)
    )


async def test_today_is_the_whole_day_and_past_events_say_so(exposed) -> None:
    hass = _hass({"calendar.home": ("Home", [TODAY_YOGA, TODAY_DENTIST, TOMORROW_VIEWING])})
    out = await async_read_events(hass, {}, NOW)
    assert out == (
        "Events on Thursday 2026-12-03 (today):\n"
        "Thursday 2026-12-03 (today):\n"
        "- Dentist, 09:00 to 10:00 (already over)\n"
        "- Yoga, 18:00 to 19:00"
    )


async def test_a_week_is_listed_day_by_day_all_day_events_first(exposed) -> None:
    events = [
        _event("Football", _at(6, 11)),
        _event("Market", date(2026, 12, 6)),
        TOMORROW_VIEWING,
        _event("Next month", _at(31, 10)),  # outside the week
    ]
    hass = _hass({"calendar.home": ("Home", events)})
    out = await async_read_events(hass, {"day": "today", "days": 7}, NOW)
    assert out == (
        "Events on Thursday 2026-12-03 (today) to Wednesday 2026-12-09"
        " (days not listed have no events):\n"
        "Friday 2026-12-04 (tomorrow):\n"
        "- House viewing, 16:30 to 17:30\n"
        "Sunday 2026-12-06:\n"
        "- Market, all day\n"
        "- Football, 11:00 to 12:00"
    )


async def test_several_calendars_name_theirs(exposed) -> None:
    hass = _hass({
        "calendar.home": ("Home", [TOMORROW_VIEWING]),
        "calendar.work": ("Work", [_event("Standup", _at(4, 9), _at(4, 9, 15), "Room 2")]),
    })
    out = await async_read_events(hass, {"day": "tomorrow"}, NOW)
    assert "- Standup, 09:00 to 09:15, at Room 2 (Work)\n- House viewing, 16:30 to 17:30 (Home)" in out


async def test_a_named_calendar_is_read_alone(exposed) -> None:
    hass = _hass({
        "calendar.home": ("Home", [TOMORROW_VIEWING]),
        "calendar.work": ("Work", [_event("Standup", _at(4, 9))]),
    })
    out = await async_read_events(hass, {"day": "tomorrow", "calendar": "work"}, NOW)
    assert "Standup" in out and "House viewing" not in out
    assert "(Work)" not in out  # one calendar: no need to say which
    hass.entities["calendar.home"].async_get_events.assert_not_awaited()


async def test_an_unknown_calendar_name_reads_all_and_says_so(exposed) -> None:
    hass = _hass({"calendar.home": ("Home", [TOMORROW_VIEWING])})
    out = await async_read_events(hass, {"day": "tomorrow", "calendar": "work"}, NOW)
    assert out.startswith("There is no calendar called 'work'; these are all calendars. ")
    assert "House viewing" in out


async def test_only_exposed_calendars_are_read() -> None:
    hass = _hass({
        "calendar.home": ("Home", [TOMORROW_VIEWING]),
        "calendar.private": ("Private", [_event("Secret", _at(4, 8))]),
    })
    with patch.object(registry, "is_exposed", side_effect=lambda _h, eid: eid == "calendar.home"):
        out = await async_read_events(hass, {"day": "tomorrow"}, NOW)
    assert "House viewing" in out and "Secret" not in out
    hass.entities["calendar.private"].async_get_events.assert_not_awaited()


async def test_no_calendar_shared() -> None:
    hass = _hass({"calendar.home": ("Home", [TOMORROW_VIEWING])})
    with patch.object(registry, "is_exposed", return_value=False):
        out = await async_read_events(hass, {"day": "tomorrow"}, NOW)
    assert out.startswith("[No calendar is shared with you.")


async def test_an_empty_day_says_so(exposed) -> None:
    hass = _hass({"calendar.home": ("Home", [TODAY_DENTIST])})
    out = await async_read_events(hass, {"day": "saturday"}, NOW)
    assert out == "No events on Saturday 2026-12-05 in Home."


async def test_a_calendar_that_fails_is_named(exposed) -> None:
    hass = _hass({
        "calendar.home": ("Home", [TOMORROW_VIEWING]),
        "calendar.work": ("Work", []),
    })
    hass.entities["calendar.work"].async_get_events.side_effect = OSError("down")
    out = await async_read_events(hass, {"day": "tomorrow"}, NOW)
    assert "House viewing" in out and out.endswith(" Could not read: Work.")


async def test_when_nothing_can_be_read_it_does_not_say_the_day_is_free(exposed) -> None:
    hass = _hass({"calendar.home": ("Home", [])})
    hass.entities["calendar.home"].async_get_events.side_effect = OSError("down")
    out = await async_read_events(hass, {"day": "tomorrow"}, NOW)
    assert out == "[The calendar could not be read just now (Home). Tell the user.]"


@pytest.mark.parametrize(
    ("message", "day", "expected"),
    [
        # The model miscounted Saturday as Friday: the weekday said wins.
        ("Do I have anything on Saturday?", "2026-12-04", "Saturday 2026-12-05"),
        ("Hab ich am Samstag was vor?", "2026-12-04", "Saturday 2026-12-05"),
        # "Tomorrow" next to a weekday: the day stays as the model gave it.
        ("What's on tomorrow, before Saturday?", "2026-12-04", "Friday 2026-12-04"),
        # Nothing said: the date stays.
        ("What's on then?", "2026-12-04", "Friday 2026-12-04"),
    ],
)
async def test_the_weekday_the_user_said_wins(exposed, message, day, expected) -> None:
    hass = _hass({"calendar.home": ("Home", [])})
    out = await async_read_events(hass, {"day": day}, NOW, user_message=message)
    assert out.startswith(f"No events on {expected}")


@pytest.mark.parametrize(("days", "span"), [
    (0, 1), (-3, 1), ("x", 1), (None, 1), ("3", 3), (7, 7), (100, 31),
])
async def test_days_are_kept_between_1_and_31(exposed, days, span) -> None:
    hass = _hass({"calendar.home": ("Home", [])})
    await async_read_events(hass, {"days": days}, NOW)
    args = hass.entities["calendar.home"].async_get_events.await_args.args
    assert args[1] == _at(3, 0)
    assert args[2] == datetime.combine(date(2026, 12, 3) + timedelta(days=span), datetime.min.time(), tzinfo=TZ)


async def test_a_day_it_cannot_read_goes_back_to_the_model(exposed) -> None:
    hass = _hass({"calendar.home": ("Home", [])})
    out = await async_read_events(hass, {"day": "someday"}, NOW)
    assert out.startswith("[Not read: 'day' must be")


async def test_events_reaching_into_the_day_say_when_they_began(exposed) -> None:
    events = [
        _event("Night shift", _at(3, 22), _at(4, 6)),
        _event("Holiday", date(2026, 12, 2), date(2026, 12, 7)),
    ]
    hass = _hass({"calendar.home": ("Home", events)})
    out = await async_read_events(hass, {"day": "tomorrow"}, NOW)
    assert out == (
        "Events on Friday 2026-12-04 (tomorrow):\n"
        "Friday 2026-12-04 (tomorrow):\n"
        "- Holiday, all day, began Wednesday 2026-12-02 (yesterday), until Sunday 2026-12-06\n"
        "- Night shift, began Thursday 2026-12-03 (today) at 22:00 until Friday 2026-12-04 (tomorrow) 06:00"
    )


async def test_a_multi_day_all_day_event_says_until_when(exposed) -> None:
    hass = _hass({"calendar.home": ("Home", [_event("Trip", date(2026, 12, 4), date(2026, 12, 7))])})
    out = await async_read_events(hass, {"day": "tomorrow"}, NOW)
    assert out.endswith("- Trip, all day, until Sunday 2026-12-06")


async def test_a_full_calendar_is_cut_and_counted(exposed) -> None:
    events = [_event(f"Slot {i}", _at(4, 8) + timedelta(minutes=10 * i)) for i in range(35)]
    hass = _hass({"calendar.home": ("Home", events)})
    out = await async_read_events(hass, {"day": "tomorrow"}, NOW)
    assert "(and 5 more events):" in out
    assert "Slot 29" in out and "Slot 30" not in out


# --- Offered in place of Home Assistant's own calendar tool -----------------


@pytest.mark.parametrize("ha_name", ["calendar_get_events", "calendar__get_events"])
def test_it_replaces_home_assistants_calendar_tool(ha_name: str) -> None:
    orch = _scheduled_orch(_off(), ["HassTurnOn", ha_name, "todo__get_items"])
    names = _names(orch)
    assert READ_TOOL_NAME in names and ha_name not in names
    assert "todo__get_items" in names


@pytest.mark.parametrize("ha_name", ["calendar_get_events", "calendar__get_events"])
def test_switched_off_home_assistants_calendar_tool_stays(ha_name: str) -> None:
    orch = _scheduled_orch(_off(c.CONF_TOOL_CALENDAR), ["HassTurnOn", ha_name])
    names = _names(orch)
    assert ha_name in names and READ_TOOL_NAME not in names


async def test_the_call_reaches_the_reader(exposed) -> None:
    orch = _scheduled_orch(_off(), [])
    orch._hass = _hass({"calendar.home": ("Home", [])})
    out = await orch._dispatch_tool(READ_TOOL_NAME, {"day": "2026-11-02"}, None)
    # The scheduler's clock says 2026-11-01, a Sunday.
    assert out == "No events on Monday 2026-11-02 (tomorrow) in Home."


def test_home_assistants_renamed_read_tools_are_not_the_users() -> None:
    orch = _scheduled_orch(_off(), [])
    for name in ("calendar__get_events", "todo__get_items", "calendar_get_events",
                 "todo_get_items", READ_TOOL_NAME):
        assert not orch._brought_tool_ran(_calls(name)), name


@pytest.mark.parametrize("prompt", [c.SYSTEM_PROMPT_DEFAULT, c.SYSTEM_PROMPT_VOICE])
def test_both_prompts_show_how_to_read_a_day(prompt: str) -> None:
    assert "read_calendar(day: 'tomorrow')" in prompt
