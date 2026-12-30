"""Reading the calendars for the exact days the user asked about.

Home Assistant's own calendar tool reads one calendar at a time, from now
until the end of today or for the coming week. Asked "what's on tomorrow",
a model has to pick tomorrow's events out of a week, and small models read
today's events out as tomorrow's (reported on a fork, 2026-12-03). This tool
reads every calendar shared with Assist for whole days, from the day asked
for as many days as asked, and gives each day its date and each event its
time, so there is nothing left to work out.

Only calendars exposed to Assist are read, as for adding and removing.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
import logging
import re
from typing import Any

from ..scheduler.tools import reminders_beside_calendar
from ..scheduler.when import (
    WhenError,
    asks_when,
    asks_when_it_was,
    coming_day,
    last_span_said,
    names_a_day,
    on_weekday_said,
    parse_day,
    relative_day_said,
    weekday_said,
)

from .calendar_owner import CalendarChoice

_LOGGER = logging.getLogger(__name__)

READ_TOOL_NAME = "read_calendar"
# Home Assistant's own calendar tool, under its names before and after
# 2026.12. Left out while this one is offered: two ways to read the same
# calendar invite the model to take the one that cannot say "tomorrow".
HA_CALENDAR_TOOLS = frozenset({"calendar_get_events", "calendar__get_events"})
_MAX_DAYS = 31
# More than this is not read out by voice anyway; the rest is counted.
_MAX_EVENTS = 30
_MAX_LOCATION = 60
# How far back "when did I last go to the hairdresser?" is looked up.
_DAYS_BACK = 366

READ_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": READ_TOOL_NAME,
        "description": (
            "Read the calendar: 'what's on tomorrow', 'do I have anything on "
            "Friday', 'what's on this week'. Reads every calendar for whole "
            "days and gives each event its date and time. Also for what has "
            "been: 'when did I last go to the dentist'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "day": {
                    "type": "string",
                    "description": (
                        "First day to read: 'today', 'tomorrow', a weekday such as "
                        "'friday', or YYYY-MM-DD. Default today."
                    ),
                },
                "days": {
                    "type": "integer",
                    "description": (
                        "How many days from that day. Default 1. 'this week' or "
                        "'next week': 7. 'this weekend': day 'saturday', days 2."
                    ),
                },
                "calendar": {
                    "type": "string",
                    "description": "Calendar name, only when the user named one.",
                },
            },
            "required": [],
        },
    },
}


def _readable_calendars(hass) -> list[tuple[str, str]]:
    """(entity_id, name) of every calendar exposed to Assist."""
    from ..shortcuts import registry  # noqa: PLC0415

    return [
        (state.entity_id, state.attributes.get("friendly_name") or state.entity_id)
        for state in hass.states.async_all("calendar")
        if registry.is_exposed(hass, state.entity_id)
    ]


def _days(value: object) -> int:
    """The number of days asked for, kept between 1 and 31."""
    try:
        days = int(value) if value not in (None, "") else 1
    except (TypeError, ValueError):
        return 1
    return min(max(days, 1), _MAX_DAYS)


def _local(value: date | datetime, tz) -> datetime:
    """An event start or end as a local datetime; a date is its midnight."""
    if isinstance(value, datetime):
        return value.astimezone(tz) if value.tzinfo is not None else value.replace(tzinfo=tz)
    return datetime.combine(value, time.min, tzinfo=tz)


def _day_name(day: date, today: date) -> str:
    """'Saturday 2026-12-06 (tomorrow)': the date with how far off it is."""
    offset = (day - today).days
    near = {0: " (today)", 1: " (tomorrow)", -1: " (yesterday)"}.get(offset, "")
    return f"{day.strftime('%A')} {day.isoformat()}{near}"


def _describe(event, calendar: str | None, first: date, now: datetime) -> str:
    """One event, without its day: the day is the heading it sits under."""
    tz = now.tzinfo
    summary = (getattr(event, "summary", None) or "").strip() or "(no title)"
    start, end = event.start, event.end
    if isinstance(start, datetime):
        start_local, end_local = _local(start, tz), _local(end, tz) if end else None
        if start_local.date() < first:
            when = f"began {_day_name(start_local.date(), now.date())} at {start_local.strftime('%H:%M')}"
        else:
            when = start_local.strftime("%H:%M")
        if end_local is not None and end_local > start_local:
            if end_local.date() == start_local.date():
                when += f" to {end_local.strftime('%H:%M')}"
            else:
                when += f" until {_day_name(end_local.date(), now.date())} {end_local.strftime('%H:%M')}"
        over = end_local is not None and end_local <= now
    else:
        when = "all day"
        # An all-day event's end is exclusive: a one-day event ends the next day.
        last = (end - timedelta(days=1)) if isinstance(end, date) and end > start else start
        if start < first:
            when += f", began {_day_name(start, now.date())}"
        if last > max(start, first):
            when += f", until {_day_name(last, now.date())}"
        over = last < now.date()
    text = f"{summary}, {when}"
    location = (getattr(event, "location", None) or "").strip()
    if location:
        text += f", at {location[:_MAX_LOCATION]}"
    if calendar:
        text += f" ({calendar})"
    if over:
        text += " (already over)"
    return text


def _reminders(scheduler, start, end, user_message: str) -> str:
    """What reminders to add below the events, or nothing.

    "When is my scan?" names no day and may be about any reminder. A question
    about certain days gets the reminders due on them, also next to events:
    "What's on this week?" named a public holiday and not the scan (2026-12-27).
    """
    if scheduler is None:
        return ""
    any_day = bool(user_message) and not names_a_day(user_message)
    lines = reminders_beside_calendar(scheduler, start, end, any_day=any_day)
    # Headed "Reminders, which are not in the calendar", "What time is my scan?"
    # was answered "I couldn't find a scan on your calendar for today", with
    # the reminder listed (2026-12-27).
    return f"\nReminders that are set:\n{lines}" if lines else ""


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.casefold()) if len(w) > 3}


def _when_it_was(found: list, user_message: str, several: bool, now: datetime) -> str:
    """The past year, latest first, and what is still to come.

    Of an event that repeats only the latest is given, and those that share a
    word with the question are never the ones cut from a full calendar.
    """
    asked = _words(user_message)

    def _line(day: date, name: str, event, note: str) -> str:
        text = _describe(event, name if several else None, day, now)
        return f"- {_day_name(day, now.date())}{note}: {text.removesuffix(' (already over)')}"

    past, coming, seen = [], [], set()
    for key, _, name, event in found:
        begins = _local(event.start, now.tzinfo)
        (past if begins <= now else coming).append((key[2], begins.date(), name, event))
    past.reverse()
    lines = []
    for heading, entries in (("Gone by, latest first", past), ("Still to come", coming)):
        seen.clear()
        once = []
        for entry in entries:
            what = (entry[2], (getattr(entry[3], "summary", None) or "").strip().casefold())
            if what not in seen:
                seen.add(what)
                once.append(entry)
        # A sort keeps the order of equals: the asked-for ones first, the rest by date.
        kept = sorted(
            once, key=lambda e: not asked & _words(getattr(e[3], "summary", None) or "")
        )[:_MAX_EVENTS]
        if not kept:
            continue
        lines.append(f"{heading}:")
        for entry in once:
            if entry in kept:
                ago = (now.date() - entry[1]).days
                lines.append(_line(entry[1], entry[2], entry[3], f", {ago} days ago" if ago > 1 else ""))
    return "\n".join(lines)


async def async_read_events(
    hass,
    arguments: dict[str, Any],
    now: datetime,
    user_message: str = "",
    language: str | None = None,
    speaker: str | None = None,
    context: str = "",
    scheduler=None,
) -> str:
    """The events on the days asked for, day by day. Never raises; errors go
    back to the model. "My calendar" leaves out the other people's, when it is
    known who is speaking (``speaker``, a person entity). With a ``scheduler``,
    the reminders are given too."""
    calendars = _readable_calendars(hass)
    if not calendars:
        return (
            "[No calendar is shared with you. Tell the user a calendar has to be "
            "exposed to Assist first.]"
        )
    note = ""
    choice = CalendarChoice(
        hass, calendars, arguments, speaker=speaker, user_message=user_message,
        context=context, language=language,
    )
    calendars = choice.for_reading()
    if unknown := choice.unknown_name():
        note = f"There is no calendar called {unknown!r}; these are all calendars. "
    elif choice.whose_is_unclear():
        note = (
            "It is not known who is speaking, so this is everyone's: say whose "
            "calendar each event is in. "
        )

    days = _days(arguments.get("days"))
    today = now.date()
    try:
        first = parse_day(arguments.get("day") or "today", today)
    except WhenError as exc:
        return f"[Not read: {exc}]"
    # The model works out dates and sometimes miscounts: the weekday the user
    # named wins, as when adding an event. Not next to "today" or "tomorrow",
    # which can make it unclear which day was meant.
    said = weekday_said(user_message)
    if (
        days == 1
        and said is not None
        and not relative_day_said(user_message)
        and first.weekday() != said
    ):
        first = on_weekday_said(first, said, today)
    if days == 1:
        first = coming_day(first, user_message, today)
    # "When is the dentist?" is looked up over the whole month at once. Left to
    # itself the model read today, then a week, and could give up before the
    # day the event was on; what it asks for beyond that month is read as asked.
    month_end = today + timedelta(days=_MAX_DAYS)
    if asks_when(user_message) and today <= first and first + timedelta(days=days) <= month_end:
        first, days = today, _MAX_DAYS
    # "What did I do last week?" came as 7 days from today, and the answer was
    # that there had been nothing (replay, 2026-12-28).
    if weekday_said(user_message) is None and (span := last_span_said(user_message, today)):
        first, days = span
    # "When did I last go to the hairdresser?" was read from today on, or not
    # at all, with the visit in the calendar eight weeks back (2026-12-28).
    # What is still to come is read too: "when was my dentist appointment
    # again?" can mean the next one.
    looking_back = asks_when_it_was(user_message)
    if looking_back:
        first, days = today - timedelta(days=_DAYS_BACK), _DAYS_BACK + _MAX_DAYS
    last = first + timedelta(days=days - 1)
    start = datetime.combine(first, time.min, tzinfo=now.tzinfo)
    end = datetime.combine(last + timedelta(days=1), time.min, tzinfo=now.tzinfo)

    found = []  # (sort key, day it is listed under, calendar name, event)
    unreadable = []
    for entity_id, name in calendars:
        entity = hass.data["calendar"].get_entity(entity_id)
        if entity is None:
            unreadable.append(name)
            continue
        try:
            events = await entity.async_get_events(hass, start, end)
        except Exception:  # noqa: BLE001
            _LOGGER.exception("AI Plugin: reading %s failed", entity_id)
            unreadable.append(name)
            continue
        for event in events:
            begins = _local(event.start, now.tzinfo)
            listed = max(begins.date(), first)
            # All-day events first on their day, then by start time.
            key = (listed, isinstance(event.start, datetime), begins)
            found.append((key, listed, name, event))

    span = _day_name(first, today) if days == 1 else (
        f"{_day_name(first, today)} to {_day_name(last, today)}"
    )
    names = ", ".join(name for _, name in calendars)
    cant = f" Could not read: {', '.join(unreadable)}." if unreadable else ""
    if not found:
        if len(unreadable) == len(calendars):
            return f"[The calendar could not be read just now ({names}). Tell the user.]"
        return f"{note}No events on {span} in {names}.{cant}" + _reminders(
            scheduler, start, end, user_message
        )

    found.sort(key=lambda f: f[0])
    if looking_back:
        return f"{note}{_when_it_was(found, user_message, len(calendars) > 1, now)}{cant}" + _reminders(
            scheduler, start, end, user_message
        )
    shown, rest = found[:_MAX_EVENTS], len(found) - _MAX_EVENTS
    several = len(calendars) > 1
    lines, current = [], None
    for _, listed, name, event in shown:
        if listed != current:
            current = listed
            lines.append(f"{_day_name(listed, today)}:")
        lines.append(f"- {_describe(event, name if several else None, first, now)}")
    empty_days = days - len({f[1] for f in found})
    tail = []
    if rest > 0:
        tail.append(f"and {rest} more events")
    if days > 1 and empty_days > 0:
        tail.append("days not listed have no events")
    footer = f" ({'; '.join(tail)})" if tail else ""
    return f"{note}Events on {span}{footer}:\n" + "\n".join(lines) + cant + _reminders(
        scheduler, start, end, user_message
    )
