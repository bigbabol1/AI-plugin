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
from custom_components.ai_plugin.scheduler.engine import Job
from custom_components.ai_plugin.scheduler.when import (
    asks_when,
    asks_when_it_was,
    last_span_said,
    names_a_day,
)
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


# --- Reminders next to the calendar -----------------------------------------
# "When is my ultrasonic scan?" read only the calendar and answered that there
# was none, with a reminder set for it (2026-12-27).

SCAN = Job("a", "reminder", _at(12, 9), text="go to a scan", repeat="biweekly")
PLANTS = Job("b", "reminder", _at(4, 8), text="water the plants")
WAKE = Job("c", "alarm", _at(4, 7))
ARRIVE = Job("d", "reminder", _at(4, 9), text="pack the bag",
             place="zone.home", on="arrive", person_id="person.anna")
HEADING = "Reminders that are set:"
SCAN_LINE = "- reminder 12 December 2026 (Saturday), then every 2 weeks, at 09:00: go to a scan"


def _sched(*jobs):
    hass = MagicMock()
    hass.states.get = MagicMock(return_value=None)
    return SimpleNamespace(
        jobs=lambda: list(jobs), now=lambda: NOW, _hass=hass, zone_state=lambda place: "Home"
    )


async def _ask(message, events=(), jobs=(), **arguments):
    hass = _hass({"calendar.home": ("Home", list(events))})
    return await async_read_events(
        hass, arguments, NOW, user_message=message, scheduler=_sched(*jobs)
    )


@pytest.mark.parametrize("message", ["When is my scan?", "Wann ist mein Ultraschall?"])
@pytest.mark.parametrize("events", [(), (TODAY_YOGA,)])
async def test_when_is_it_also_gives_the_reminders(exposed, message, events) -> None:
    out = await _ask(message, events, [SCAN, WAKE], day="today")
    assert out.endswith(f"\n{HEADING}\n{SCAN_LINE}")
    assert "alarm" not in out


async def test_a_reminder_waiting_for_a_place_is_given_for_when_is_it(exposed) -> None:
    out = await _ask("When do I pack the bag?", (), [ARRIVE])
    assert out.endswith("- reminder when Anna arrives at Home: pack the bag")
    assert HEADING not in await _ask("What's on tomorrow?", (), [ARRIVE], day="tomorrow")


async def test_an_empty_day_gives_that_days_reminders_only(exposed) -> None:
    out = await _ask("What's on tomorrow?", (), [SCAN, PLANTS], day="tomorrow")
    assert out == (
        "No events on Friday 2026-12-04 (tomorrow) in Home.\n"
        f"{HEADING}\n- reminder tomorrow (Friday) at 08:00: water the plants"
    )


async def test_a_later_turn_of_a_repeating_reminder_has_its_own_date(exposed) -> None:
    out = await _ask("Anything on the 26th?", (), [SCAN], day="2026-12-26")
    assert out.endswith("- reminder 26 December 2026 (Saturday) at 09:00: go to a scan")
    assert SCAN.due == _at(12, 9)
    assert HEADING not in await _ask("Anything on the 19th?", (), [SCAN], day="2026-12-19")


async def test_a_day_with_events_gives_its_reminders_too(exposed) -> None:
    out = await _ask("What's on tomorrow?", (TOMORROW_VIEWING,), [SCAN, PLANTS], day="tomorrow")
    assert out.endswith(
        "- House viewing, 16:30 to 17:30\n"
        f"{HEADING}\n- reminder tomorrow (Friday) at 08:00: water the plants"
    )


async def test_a_daily_reminder_says_so_over_several_days_only(exposed) -> None:
    pills = Job("e", "reminder", _at(4, 8), text="take the pills", repeat="daily")
    week = await _ask("What's on this week?", (TOMORROW_VIEWING,), [pills], days=7)
    assert week.endswith("- reminder tomorrow (Friday) at 08:00, repeats daily: take the pills")
    day = await _ask("What's on tomorrow?", (TOMORROW_VIEWING,), [pills], day="tomorrow")
    assert day.endswith("- reminder tomorrow (Friday) at 08:00: take the pills")


async def test_no_reminders_no_heading(exposed) -> None:
    assert HEADING not in await _ask("When is my scan?", (), [WAKE])


async def test_when_is_it_looks_a_month_ahead_at_once(exposed) -> None:
    """The model read today, then a week, and gave up before the event."""
    dentist = _event("Dentist", _at(29, 10))
    for arguments in ({"day": "today"}, {"days": 7}, {"day": "tomorrow"}):
        out = await _ask("When is the dentist?", (dentist,), **arguments)
        assert "to Saturday 2027-01-02" in out and "- Dentist, 10:00" in out
    # Beyond the month it reads what was asked for.
    out = await _ask("When is the dentist?", (), day="2027-01-10", days=7)
    assert "Sunday 2027-01-10 to Saturday 2027-01-16" in out


@pytest.mark.parametrize(("message", "when"), [
    ("When is my dentist appointment?", True),
    ("Um wie viel Uhr ist mein Termin?", True),
    ("Quand sont mes vacances ?", True),
    ("¿Cuándo es mi cita?", True),
    ("Quando é a minha consulta?", True),
    ("Kiedy mam wizytę?", True),
    ("Wanneer is mijn afspraak?", True),
    ("What day is my scan?", True),
    ("An welchem Tag ist mein Ultraschall?", True),
    ("What day is my scan this week?", False),
    ("When am I free on Friday?", False),
    ("Wann habe ich diese Woche Zeit?", False),
    ("What's on my calendar?", False),
    ("Whenever", False),
])
def test_asks_when(message: str, when: bool) -> None:
    assert asks_when(message) is when


@pytest.mark.parametrize(("message", "named"), [
    ("What's on tomorrow?", True),
    ("Habe ich am Samstag was vor?", True),
    ("Was steht diese Woche an?", True),
    ("What's on this weekend?", True),
    ("Anything on the 5th?", True),
    ("¿Qué tengo este mes?", True),
    ("What's on my calendar?", False),
    ("Was ist hier als Termin eingetragen?", False),
])
def test_names_a_day(message: str, named: bool) -> None:
    assert names_a_day(message) is named


@pytest.mark.parametrize("alarms_on", [True, False])
async def test_reminders_switched_off_are_not_brought_up(exposed, alarms_on: bool) -> None:
    orch = _scheduled_orch(_off(*(() if alarms_on else (c.CONF_TOOL_ALARMS,))), [])
    orch._hass = _hass({"calendar.home": ("Home", [])})
    orch._scheduler.jobs = lambda: [SCAN]
    out = await orch._dispatch_tool(READ_TOOL_NAME, {}, None, user_message="When is my scan?")
    assert (HEADING in out) is alarms_on


# --- "On Saturday", asked on a Sunday ----------------------------------------

SUNDAY = datetime(2026, 12, 6, 12, 0, tzinfo=TZ)


@pytest.mark.parametrize(("message", "day", "expected"), [
    # The model gave the day before; the coming one was meant.
    ("Do I have anything on Saturday?", "2026-12-05", "Saturday 2026-12-12"),
    ("Was steht am Samstag an?", "2026-12-05", "Saturday 2026-12-12"),
    ("Qu'est-ce que j'ai samedi ?", "2026-12-05", "Saturday 2026-12-12"),
    ("Wat staat er zaterdag op de agenda?", "2026-12-05", "Saturday 2026-12-12"),
    ("What's on Monday?", "2026-11-30", "Monday 2026-12-07 (tomorrow)"),
    # Asked about a day gone by, it stays.
    ("What did I have on Saturday?", "2026-12-05", "Saturday 2026-12-05 (yesterday)"),
    ("What was on last Saturday?", "2026-12-05", "Saturday 2026-12-05 (yesterday)"),
    ("Show me last Saturday", "2026-12-05", "Saturday 2026-12-05 (yesterday)"),
    ("Was hatte ich am Samstag?", "2026-12-05", "Saturday 2026-12-05 (yesterday)"),
    ("Was stand letzten Samstag an?", "2026-12-05", "Saturday 2026-12-05 (yesterday)"),
    ("Qu'est-ce que j'avais samedi ?", "2026-12-05", "Saturday 2026-12-05 (yesterday)"),
    ("¿Qué tuve el sábado?", "2026-12-05", "Saturday 2026-12-05 (yesterday)"),
    ("O que tive no sábado passado?", "2026-12-05", "Saturday 2026-12-05 (yesterday)"),
    ("Co miałem w sobotę?", "2026-12-05", "Saturday 2026-12-05 (yesterday)"),
    ("Wat had ik zaterdag?", "2026-12-05", "Saturday 2026-12-05 (yesterday)"),
    # More than a week back can only be meant.
    ("Saturday two weeks ago", "2026-11-28", "Saturday 2026-11-28"),
    # No weekday said: the date stays.
    ("What's on the 5th?", "2026-12-05", "Saturday 2026-12-05 (yesterday)"),
])
async def test_a_weekday_is_the_coming_one(exposed, message, day, expected) -> None:
    hass = _hass({"calendar.home": ("Home", [])})
    out = await async_read_events(hass, {"day": day}, SUNDAY, user_message=message)
    assert out == f"No events on {expected} in Home."


# --- "When did I last ...?" ---------------------------------------------------
# "When did I go to the hairdresser the last time?" was answered with "I don't
# have any information", the visit being in the calendar (2026-12-28).

LAST = "When did I last go to the hairdresser?"


@pytest.mark.parametrize(("message", "past"), [
    ("When did I go to the hairdresser? Hairdresser the last time.", True),
    ("When was my last dentist appointment?", True),
    ("How long ago was I at the hairdresser?", True),
    ("Wann war ich das letzte Mal beim Friseur?", True),
    ("Wann war ich zuletzt beim Zahnarzt?", True),
    ("C'était quand, la dernière fois chez le coiffeur ?", True),
    ("¿Cuándo fue la última vez que fui al dentista?", True),
    ("Quando foi a última vez que fui ao dentista?", True),
    ("Kiedy ostatni raz byłem u fryzjera?", True),
    ("Wanneer was ik voor het laatst bij de kapper?", True),
    ("When is my dentist appointment?", False),
    ("Wann ist mein Friseurtermin?", False),
    ("What did I have on Saturday?", False),
    ("What's on this week?", False),
])
def test_asks_when_it_was(message: str, past: bool) -> None:
    assert asks_when_it_was(message) is past


async def test_the_last_time_is_looked_up_over_the_past_year(exposed) -> None:
    visit = _event("Hairdresser", datetime(2026, 10, 8, 14, 30, tzinfo=TZ))
    older = _event("Hairdresser", datetime(2026, 7, 1, 9, 0, tzinfo=TZ))
    coming = _event("Dentist", _at(29, 10))
    for arguments in ({}, {"day": "today", "days": 365}, {"day": "2026-11-01"}):
        out = await _ask(LAST, (older, visit, coming), [PLANTS], **arguments)
        assert out == (
            "Gone by, latest first:\n"
            "- Thursday 2026-10-08, 56 days ago: Hairdresser, 14:30 to 15:30\n"
            "Still to come:\n"
            "- Tuesday 2026-12-29: Dentist, 10:00 to 11:00\n"
            f"{HEADING}\n- reminder tomorrow (Friday) at 08:00: water the plants"
        )


async def test_the_visit_asked_for_is_not_cut_from_a_full_calendar(exposed) -> None:
    visit = _event("Hairdresser", datetime(2026, 3, 2, 14, 0, tzinfo=TZ))
    full = [
        _event(f"Meeting {i}", datetime(2026, 9, 1, 9, 0, tzinfo=TZ) + timedelta(days=i))
        for i in range(60)
    ]
    out = await _ask(LAST, (visit, *full))
    assert "276 days ago: Hairdresser" in out
    assert "Meeting 59" in out and "Meeting 0," not in out
    assert out.count("\n- ") == 30


async def test_nothing_in_the_past_year(exposed) -> None:
    out = await _ask(LAST)
    assert out == "No events on Tuesday 2025-12-02 to Saturday 2027-01-02 in Home."


async def test_a_calendar_that_fails_is_named_for_the_past_too(exposed) -> None:
    visit = _event("Hairdresser", datetime(2026, 10, 8, 14, 30, tzinfo=TZ))
    hass = _hass({"calendar.home": ("Home", [visit]), "calendar.work": ("Work", [])})
    get = hass.data["calendar"].get_entity
    hass.data["calendar"].get_entity = lambda eid: None if eid == "calendar.work" else get(eid)
    out = await async_read_events(hass, {}, NOW, user_message=LAST)
    assert "Hairdresser, 14:30 to 15:30 (Home)" in out and out.endswith("Could not read: Work.")


@pytest.mark.parametrize(("message", "span"), [
    ("What did I do last week?", (date(2026, 11, 23), 7)),
    ("Was hatte ich letzte Woche?", (date(2026, 11, 23), 7)),
    ("Was war in der vergangenen Woche?", (date(2026, 11, 23), 7)),
    ("Qu'ai-je fait la semaine dernière ?", (date(2026, 11, 23), 7)),
    ("¿Qué tuve la semana pasada?", (date(2026, 11, 23), 7)),
    ("O que tive na semana passada?", (date(2026, 11, 23), 7)),
    ("Co miałem w zeszłym tygodniu?", (date(2026, 11, 23), 7)),
    ("Wat had ik vorige week?", (date(2026, 11, 23), 7)),
    ("What was on last weekend?", (date(2026, 11, 28), 2)),
    ("¿Qué hice el fin de semana pasado?", (date(2026, 11, 28), 2)),
    ("What did I do last month?", (date(2026, 11, 1), 30)),
    ("What's on this week?", None),
    ("What's on next week?", None),
    ("What's on in the last week of January?", None),
    ("What did I have last Saturday?", None),
])
def test_last_span_said(message: str, span) -> None:
    assert last_span_said(message, NOW.date()) == span


async def test_last_week_is_read_and_not_the_coming_one(exposed) -> None:
    gym = _event("Gym", datetime(2026, 11, 25, 18, 0, tzinfo=TZ))
    out = await _ask("What did I do last week?", (gym, TOMORROW_VIEWING), days=7)
    assert out.startswith("Events on Monday 2026-11-23 to Sunday 2026-11-29")
    assert "- Gym, 18:00 to 19:00 (already over)" in out and "House viewing" not in out
