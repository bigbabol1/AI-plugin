"""The scheduler as the model sees it. The descriptions are load-bearing: they
are the whole of what a small model knows about which of these to call."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import logging
from datetime import datetime, timedelta
from typing import Any

from ..i18n import SUPPORTED_LANGS, L
from ..satellite_speech import satellite_in_area
from . import device_watch
from .engine import (
    HOME_ZONE,
    KIND_ALARM,
    KIND_COMMAND,
    KIND_REMINDER,
    ON_ARRIVE,
    ON_LEAVE,
    PLACE_REMINDER_DAYS,
    Scheduler,
)
from .when import (
    REPEATS,
    WhenError,
    describe,
    describe_day,
    next_occurrence,
    on_weekday_said,
    relative_day_said,
    resolve,
    weekday_said,
)

_LOGGER = logging.getLogger(__name__)

_WHEN_PROPS: dict[str, Any] = {
    "at": {
        "type": "string",
        "description": "Clock time, 24-hour HH:MM. 'at 7 in the evening' is 19:00.",
    },
    "day": {
        "type": "string",
        "description": (
            "'today', 'tomorrow', a weekday such as 'friday', or YYYY-MM-DD. "
            "OMIT for the next time that clock time comes."
        ),
    },
    "in_minutes": {
        "type": "number",
        "description": "Minutes from now, for 'in 30 minutes' or 'in 2 hours' (120). Instead of at.",
    },
    "repeat": {
        "type": "string",
        "enum": list(REPEATS),
        "description": "Only when the user said so, such as 'every day'. Needs at.",
    },
}

_AREA_PROP = {
    "area": {
        "type": "string",
        "description": "Room to play it in, only when the user named one. OMIT for this room.",
    },
}


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOL_SCHEMAS: list[dict] = [
    _tool(
        "set_alarm",
        "Set an alarm for a clock time: 'set an alarm for 6', 'wake me up at 7'. "
        "It rings until someone says stop or snooze. For a length of time "
        "('set a timer for 5 minutes') use start_timer instead. It only speaks: "
        "to wake up to music use schedule_action with the command 'play music'.",
        {
            **_WHEN_PROPS,
            "label": {
                "type": "string",
                "description": (
                    "What to say when it rings, in the user's language, only if "
                    "the user said what the alarm is for: 'for the pasta' is 'The "
                    "pasta is ready'. OMIT for a plain 'set an alarm' or 'wake me up'."
                ),
            },
            **_AREA_PROP,
        },
        [],
    ),
    _tool(
        "set_reminder",
        "Remind the user of something later: 'remind me to take out the trash "
        "tomorrow at 6'. Spoken once here and sent to their phone. For someone "
        "else, 'remind Anna to buy milk', it goes to that person's phone. For a "
        "place instead of a time, 'remind me to pack the bag when I get home': "
        "arrive_at 'home' and no time. For a device instead of a time, 'tell me "
        "when the dishwasher is done': device 'dishwasher', event 'finished' and no time.",
        {
            "text": {
                "type": "string",
                "description": (
                    "What to remind them of, without the time or the name: 'buy milk'. "
                    "With device: the news to say then, in the user's language, "
                    "'The dishwasher is done', not their request."
                ),
            },
            "person": {
                "type": "string",
                "description": "Name, only when it is for someone else. OMIT for 'remind me'.",
            },
            **_WHEN_PROPS,
            "arrive_at": {
                "type": "string",
                "description": "Instead of a time, for 'when I get home': 'home', or another place by name.",
            },
            "leave_from": {
                "type": "string",
                "description": "Instead of a time, for 'when I leave work': the place being left.",
            },
            "device": {
                "type": "string",
                "description": "Instead of a time, for 'let me know when the window opens': the device, 'window'.",
            },
            "event": {
                "type": "string",
                "enum": list(device_watch.EVENTS),
                "description": "Only with device: what to wait for.",
            },
            "value": {
                "type": "number",
                "description": "Only with event 'above' or 'below': the number.",
            },
            **_AREA_PROP,
        },
        ["text"],
    ),
    _tool(
        "schedule_action",
        "Do something to the home LATER: 'turn off the lights in 30 minutes', "
        "'at 10 dim the lights'. Never carry it out now and never start a timer for it.",
        {
            "command": {
                "type": "string",
                "description": (
                    "The command alone in the user's words, without the time: "
                    "'turn off the lights'."
                ),
            },
            **_WHEN_PROPS,
        },
        ["command"],
    ),
    _tool(
        "list_scheduled",
        "List alarms, reminders and scheduled actions: 'what alarms do I have', "
        "'what have I scheduled'. Not for timers: use timer_status.",
        {},
        [],
    ),
    _tool(
        "cancel_scheduled",
        "Cancel an alarm, reminder or scheduled action: 'cancel my alarm', "
        "'forget the trash reminder'. If several match, ask which from the result.",
        {
            "kind": {"type": "string", "enum": [KIND_ALARM, KIND_REMINDER, KIND_COMMAND]},
            "text": {"type": "string", "description": "A word from its text, such as 'trash'."},
            "number": {"type": "integer", "description": "Its number from list_scheduled."},
            "all": {"type": "boolean", "description": "Only when the user said all of them."},
        },
        [],
    ),
]

TOOL_NAMES = frozenset(s["function"]["name"] for s in TOOL_SCHEMAS)
# Device names listed when none or several match "tell me when ...".
_MAX_NAMED = 12
_NOT_A_PURPOSE = frozenset({
    "alarm", "the alarm", "wecker", "der wecker", "alarme", "alarma", "budzik", "wekker", "réveil",
})
# Tools that change something, so that a retry never runs them twice.
WRITE_TOOL_NAMES = ("set_alarm", "set_reminder", "schedule_action", "cancel_scheduled")


def _names_no_alarm_time(message: str, lang: str) -> bool:
    """True when the whole message only asks for an alarm: "Wake me."."""
    text = (message or "").strip().lower()
    return any(rx.match(text) for rx in L.pattern_list("alarm_no_time", lang))


def names_later_time(message: str, lang: str) -> bool:
    """True when the words put a command in the future: "in 30 minutes"."""
    text = (message or "").lower()
    return any(rx.search(text) for rx in L.pattern_list("later_time", lang))


def asks_for_phrase_routine(message: str, lang: str) -> bool:
    """True for "when I say good night, ...": something that cannot be set yet.
    Left to the model it answered "I have scheduled that" with no tool at all."""
    text = (message or "").strip().lower()
    return any(rx.match(text) for rx in L.pattern_list("phrase_routine", lang))


def strip_later_time(command: str, lang: str) -> str:
    """The command without its time, so running it later cannot re-schedule it."""
    text = str(command or "")
    for rx in L.pattern_list("later_time", lang):
        text = rx.sub("", text)
    return " ".join(text.split()).strip(" ,.;:")


def _spoken_duration_minutes(message: str) -> float | None:
    """The duration the user said, which beats the model's arithmetic: small
    models mis-fill the unit ("in 2 hours" as in_minutes=2)."""
    from ..tools.ha_local.timers import _parse_utterance_duration  # noqa: PLC0415

    parsed = _parse_utterance_duration(message or "")
    if not parsed:
        return None
    return (
        parsed.get("hours", 0) * 60 + parsed.get("minutes", 0) + parsed.get("seconds", 0) / 60
    ) or None


def _alarm_label(raw: object, user_message: str, lang: str) -> str:
    """What an alarm says when it rings, spoken every 10 seconds, so not left
    to the model alone. In replay it turned "wake me up" into "Wake me up" and
    a plain alarm into "Alarm in 30 seconds"."""
    message = (user_message or "").lower()
    if any(rx.search(message) for rx in L.pattern_list("alarm_wake_request", lang)):
        return L.template("alarm_wake", lang)
    from ..tools.ha_local.timers import _parse_utterance_duration  # noqa: PLC0415

    label = str(raw or "").strip()
    if (
        label.strip(" .!").lower() in _NOT_A_PURPOSE
        or names_later_time(label, lang)
        or _parse_utterance_duration(label)
    ):
        return ""
    return label


def place_label(job, scheduler=None) -> str:
    """'when Anna arrives at Home' or 'when Printer is finished' for a
    reminder that waits for a place or a device."""
    if getattr(job, "entity_id", None) and getattr(job, "event", None):
        hass = getattr(scheduler, "_hass", None)
        state = hass.states.get(job.entity_id) if hass is not None else None
        name = (state.attributes.get("friendly_name") if state is not None else None) or (
            job.entity_id.split(".", 1)[-1].replace("_", " ")
        )
        return "when " + device_watch.describe(str(name), job.event, job.value)
    if not getattr(job, "place", None):
        return ""
    hass = getattr(scheduler, "_hass", None)
    if job.place == HOME_ZONE:
        name = "Home"
    else:
        name = scheduler.zone_state(job.place) if scheduler is not None else job.place
    person = hass.states.get(job.person_id) if hass is not None and job.person_id else None
    who = (person.attributes.get("friendly_name") if person is not None else None) or (
        (job.person_id or "someone").split(".", 1)[-1].replace("_", " ").title()
    )
    if job.on == ON_ARRIVE:
        return f"when {who} arrives at {name}"
    return f"when {who} leaves {name}"


def _entry(job, now, scheduler=None) -> str:
    kind = {KIND_COMMAND: "scheduled action"}.get(job.kind, job.kind)
    text = f": {job.text}" if job.text else ""
    repeat = f", repeats {job.repeat}" if job.repeat else ""
    due = job.due.astimezone(now.tzinfo)
    when = place_label(job, scheduler) or describe(due, now)
    if job.repeat == "biweekly":
        # "Saturday at 09:00, repeats biweekly" was read out as "biweekly on
        # Saturdays", with no word on which one (2026-12-27). The time comes
        # last: before the repeat, the model gave the date and left it out.
        when = f"{describe_day(due, now, dated=True)}, then every 2 weeks, at {due:%H:%M}"
        repeat = ""
    return f"{kind} {when}{repeat}{text}"


def _listing(jobs, now, scheduler=None) -> str:
    return "\n".join(f"{i}. {_entry(job, now, scheduler)}" for i, job in enumerate(jobs, 1))


def reminders_beside_calendar(scheduler, start, end, *, any_day: bool) -> str:
    """The reminders to give along with a calendar that was read from ``start``
    to ``end``: all of them, or only those due in that time. Asked "when is my
    ultrasonic scan?", the model read the calendar and answered that there was
    none, with a reminder set for it (2026-12-27)."""
    now, lines = scheduler.now(), []
    for job in scheduler.jobs():
        if job.kind != KIND_REMINDER:
            continue
        if not any_day:
            if job.waits_for_event:
                continue
            due = job.due
            if due < start and job.repeat:
                due = next_occurrence(due, job.repeat, start - timedelta(seconds=1), job.clock)
            if not start <= due < end:
                continue
            # Without its repeat, unless it is due again in that time: "What's on
            # this week?" left out the one that said "then every 2 weeks"
            # (2026-12-27).
            again = job.repeat and next_occurrence(due, job.repeat, due, job.clock) < end
            job = replace(job, due=due, repeat=job.repeat if again else None)
        lines.append(f"- {_entry(job, now, scheduler)}")
    return "\n".join(lines)


async def async_call_tool(
    scheduler: Scheduler,
    hass,
    name: str,
    arguments: dict[str, Any],
    *,
    device_id: str | None,
    user_id: str | None,
    person_id: str | None,
    language: str | None,
    user_message: str = "",
    resolve_person: Callable[[str], str | None] | None = None,
    is_exposed: Callable[[str], bool] | None = None,
) -> str:
    """Run one scheduler tool. Never raises; errors go back to the model."""
    try:
        if name == "list_scheduled":
            jobs = scheduler.jobs()
            return _listing(jobs, scheduler.now(), scheduler) if jobs else "Nothing is scheduled."
        if name == "cancel_scheduled":
            return await _async_cancel(scheduler, arguments)
        return await _async_add(
            scheduler, hass, name, arguments, device_id, user_id, person_id,
            language or "en", user_message, resolve_person, is_exposed,
        )
    except WhenError as exc:
        return f"[Not set: {exc}]"
    except Exception as exc:  # noqa: BLE001
        _LOGGER.exception("AI Plugin scheduler tool %s failed", name)
        return f"[{name} failed: {exc}]"


async def _async_add(
    scheduler, hass, name, arguments, device_id, user_id, person_id, language, user_message,
    resolve_person, is_exposed=None,
) -> str:
    lang = language.split("-")[0].lower()
    # "Wake me." got an alarm for 06:00 tomorrow that nobody asked for
    # (2026-11-03): the model fills in a time rather than asking.
    if name == "set_alarm" and _names_no_alarm_time(user_message, lang):
        return "[Not set: the user named no time. Ask what time the alarm should ring.]"
    # A reminder for someone else goes to them, not to whoever is speaking.
    for_name = str(arguments.get("person") or "").strip() if name == "set_reminder" else ""
    someone_else = False
    if for_name:
        found = resolve_person(for_name) if resolve_person is not None else None
        if found is None:
            return f"[Not set: I do not know who {for_name} is. Ask who it is for.]"
        someone_else = found != person_id
        person_id = found
    if name == "set_reminder" and (arguments.get("arrive_at") or arguments.get("leave_from")):
        return await _async_add_place_reminder(
            scheduler, hass, arguments, device_id, user_id, person_id, language,
            for_name if someone_else else "",
        )
    if name == "set_reminder" and arguments.get("device"):
        return await _async_add_device_alert(
            scheduler, hass, arguments, device_id, user_id, person_id, language,
            for_name if someone_else else "", is_exposed, user_message,
        )
    in_minutes = arguments.get("in_minutes")
    if in_minutes not in (None, ""):
        in_minutes = _spoken_duration_minutes(user_message) or in_minutes
    now = scheduler.now()
    repeat = arguments.get("repeat") or None
    due = resolve(
        now, at=arguments.get("at"), day=arguments.get("day"),
        in_minutes=in_minutes, repeat=repeat,
    )
    due = _on_the_weekday_said(due, now, arguments, user_message, in_minutes, repeat)
    when = describe(due, now)
    fields: dict[str, Any] = {
        "user_id": user_id,
        "person_id": person_id,
        "language": language,
        "repeat": repeat,
        "clock": due.strftime("%H:%M") if repeat else None,
    }
    if name == "schedule_action":
        command = strip_later_time(arguments.get("command") or "", lang)
        if not command:
            return "[Not scheduled: 'command' must say what to do, without the time.]"
        await scheduler.async_add(KIND_COMMAND, due, text=command, device_id=device_id, **fields)
        return f"Scheduled for {when}: {command}."

    target = device_id
    room = str(arguments.get("area") or "").strip()
    if room:
        target = satellite_in_area(hass, room)
        if target is None:
            return f"[Not set: there is no satellite in {room}. Tell the user.]"
    if name == "set_alarm":
        if not target:
            return "[Not set: an alarm has to ring on a satellite. Ask which room.]"
        label = _alarm_label(arguments.get("label"), user_message, lang)
        await scheduler.async_add(KIND_ALARM, due, text=label, device_id=target, **fields)
        return f"Alarm set for {when}."

    text = str(arguments.get("text") or "").strip()
    if not text:
        return "[Not set: 'text' must say what to remind them of.]"
    if someone_else and not room:
        from ..shortcuts.phone import phones_of  # noqa: PLC0415

        # Their phone, not this room. Without a phone, this room is all there is.
        if phones_of(hass, person_id):
            target = None
    if not target and not person_id:
        return "[Not set: nowhere to deliver it. Ask which room.]"
    await scheduler.async_add(KIND_REMINDER, due, text=text, device_id=target, **fields)
    for_whom = f" for {for_name}" if someone_else else ""
    return f"Reminder set{for_whom} for {when}: {text}."


# Words for home in the supported languages: "when I get home" is zone.home.
_HOME_WORDS = frozenset({
    "home", "my home", "the house", "house", "zuhause", "zu hause", "nach hause", "daheim",
    "heim", "haus", "maison", "la maison", "chez moi", "casa", "a casa", "thuis", "naar huis",
    "huis", "dom", "do domu",
})


def _find_zone(hass, place: str) -> str | None:
    """The zone entity for a place the user named, or None."""
    wanted = " ".join(place.casefold().split()).strip(" .,'\"")
    if wanted in _HOME_WORDS or wanted in ("zone.home",):
        return HOME_ZONE
    for state in hass.states.async_all("zone"):
        names = {
            str(state.attributes.get("friendly_name") or "").casefold(),
            state.entity_id.casefold(),
            state.entity_id.split(".", 1)[-1].replace("_", " ").casefold(),
        }
        if wanted in names:
            return state.entity_id
    return None


async def _async_add_place_reminder(
    scheduler, hass, arguments, device_id, user_id, person_id, language, for_name,
) -> str:
    """A reminder for arriving at or leaving a place instead of a time."""
    arrive = str(arguments.get("arrive_at") or "").strip()
    place_said = arrive or str(arguments.get("leave_from") or "").strip()
    on = ON_ARRIVE if arrive else ON_LEAVE
    text = str(arguments.get("text") or "").strip()
    if not text:
        return "[Not set: 'text' must say what to remind them of.]"
    zone = _find_zone(hass, place_said)
    if zone is None:
        return (
            f"[Not set: there is no place called {place_said}. Only home and places "
            "set up as zones in Home Assistant work. Tell the user.]"
        )
    if not person_id:
        return (
            "[Not set: I do not know who this is for, so I cannot tell when they "
            "arrive or leave. Ask who it is for.]"
        )
    who = for_name or "the user"
    state = hass.states.get(person_id)
    where = getattr(state, "state", None)
    if where in (None, "", "unknown", "unavailable"):
        return (
            f"[Not set: Home Assistant does not know where {who} is, so it cannot "
            "tell when they arrive or leave. Tell the user.]"
        )
    # Only arriving home is said in the room it was asked in; anywhere else
    # nobody is there to hear it, so it goes to the phone alone.
    target = device_id if (on == ON_ARRIVE and zone == HOME_ZONE) else None
    await scheduler.async_add(
        KIND_REMINDER,
        scheduler.now() + timedelta(days=PLACE_REMINDER_DAYS),
        text=text, device_id=target, user_id=user_id, person_id=person_id,
        language=language, place=zone, on=on,
    )
    zone_name = "Home" if zone == HOME_ZONE else scheduler.zone_state(zone)
    event = f"arrives at {zone_name}" if on == ON_ARRIVE else f"leaves {zone_name}"
    note = ""
    if on == ON_ARRIVE and where.casefold() == scheduler.zone_state(zone).casefold():
        note = f" ({who} is there now, so it comes the next time they arrive.)"
    elif on == ON_LEAVE and where.casefold() != scheduler.zone_state(zone).casefold():
        note = f" ({who} is not there now, so it comes after they next get there and leave.)"
    for_whom = f" for {for_name}" if for_name else ""
    return f"Reminder set{for_whom} for when {who} {event}: {text}.{note}"


async def _async_add_device_alert(
    scheduler, hass, arguments, device_id, user_id, person_id, language, for_name, is_exposed,
    user_message,
) -> str:
    """'Tell me when the printer is done': a reminder for a device's event."""
    from ..tools.ha_local.timers import asks_time_left  # noqa: PLC0415

    said = str(arguments.get("device") or "").strip()
    event = str(arguments.get("event") or "").strip().lower()
    if not device_watch.is_event(event):
        return (
            f"[Not set: 'event' must be one of {', '.join(device_watch.EVENTS)}. If none "
            "of them is what the user means, tell them you cannot watch for that.]"
        )
    value = None
    if event in device_watch.NUMBER_EVENTS:
        try:
            value = float(arguments.get("value"))
        except (TypeError, ValueError):
            return f"[Not set: '{event}' needs 'value', the number. Ask for it if none was said.]"
    text = str(arguments.get("text") or "").strip()
    if not text:
        return "[Not set: 'text' must be the sentence to say then.]"
    among = device_watch.candidates(hass, event, is_exposed) if is_exposed else []
    found = device_watch.matching(said, among)
    if event == device_watch.FINISHED:
        found = device_watch.best_for_finished(hass, found)
    if len(found) != 1:
        # Names can be in another language than the request: with the list the
        # model finds "Fenster" for "window" itself.
        names = "; ".join(f.name for f in (found or among)[:_MAX_NAMED])
        if found:
            return (
                f"[Not set yet: several devices match {said}: {names}. Call again with "
                "the one the user named, or ask which.]"
            )
        if not among:
            return (
                f"[Not set: no device you can see reports that it is {event}, so "
                "this cannot be watched. Tell the user.]"
            )
        return (
            f"[Not set yet: no device called {said} reports that it is {event}. These do: "
            f"{names}. The names can be in another language: if one of them means {said}, "
            "call set_reminder again with exactly that name as device. Only if none does, "
            "tell the user it cannot be watched.]"
        )
    device = found[0]
    if event == device_watch.FINISHED and asks_time_left(user_message):
        # "Wie lange braucht der Drucker noch?" came here too (replay, 2026-12-24).
        return (
            "[Not set: the user asked how long it still needs, not to be told later. "
            "Look it up with timer_status and its name, and answer that.]"
        )
    state = hass.states.get(device.entity_id)
    happened = device_watch.has_happened(state, event, value)
    what = device_watch.describe(device.name, event, value)
    if happened is None:
        return f"[Not set: {device.name} gives no reading right now. Tell the user.]"
    if happened:
        return f"[Not set: this is the case already: {what}. Tell the user.]"
    target = device_id
    if for_name:
        from ..shortcuts.phone import phones_of  # noqa: PLC0415

        # Their phone, not this room, as for any reminder for someone else.
        if phones_of(hass, person_id):
            target = None
    room = str(arguments.get("area") or "").strip()
    if room:
        # A small model puts the device's room here; that is no reason to fail.
        target = satellite_in_area(hass, room) or target
    if not target and not person_id:
        return "[Not set: nowhere to deliver it. Ask which room.]"
    await scheduler.async_add(
        KIND_REMINDER,
        scheduler.now() + timedelta(days=PLACE_REMINDER_DAYS),
        text=text, device_id=target, user_id=user_id, person_id=person_id,
        language=language, entity_id=device.entity_id, event=event, value=value,
    )
    for_whom = f" for {for_name}" if for_name else ""
    return f"Set{for_whom}, for one time: when {what}, you will say: {text}"


def _on_the_weekday_said(due, now, arguments, user_message, in_minutes, repeat):
    """The weekday the user named wins over the model's day, as for calendar
    events (a walk said for Saturday was put on Friday, 2026-11-12).

    Not for "in 10 minutes", a daily repeat, a weekday inside what is to be
    said or done ("buy flowers for Sunday"), or when the user also said today
    or tomorrow: then the weekday may be about something else.
    """
    if in_minutes not in (None, "") or repeat not in (None, "weekly", "biweekly"):
        return due
    said = weekday_said(user_message)
    if said is None or due.weekday() == said or relative_day_said(user_message):
        return due
    payload = " ".join(str(arguments.get(k) or "") for k in ("text", "command", "label"))
    if weekday_said(payload) is not None:
        return due
    day = on_weekday_said(due.date(), said, now.date())
    moved = datetime.combine(day, due.time(), tzinfo=now.tzinfo)
    return moved + timedelta(days=7) if moved <= now else moved


def _matches_any_language(key: str, text: str) -> bool:
    lowered = (text or "").strip().lower()
    return any(
        rx.search(lowered) for code in SUPPORTED_LANGS for rx in L.pattern_list(key, code)
    )


def claims_schedule_changed(reply: str) -> bool:
    """True when a reply says a reminder or an alarm was updated or moved."""
    return _matches_any_language("schedule_changed_claim", reply) and _matches_any_language(
        "schedule_thing", reply
    )


def claims_schedule_set(reply: str) -> bool:
    """True when a reply says a reminder or alarm was set, or that the
    assistant will remind: "I'll remind you when you get home." with nothing
    set was stored in the diary as a reminder that never came (2026-12-07)."""
    return _matches_any_language("schedule_set_claim", reply)


def claims_alert_set(reply: str) -> bool:
    """True when a reply promises to say when something happens: "I'll let you
    know when the printer is done", which nobody will if nothing was set."""
    return _matches_any_language("alert_set_claim", reply)


def _same_scheduled_thing(old, new) -> bool:
    """True when ``new`` is the same reminder, alarm or command as ``old`` at
    another time. The model words a reminder afresh, so one text may hold the other."""
    if old.kind != new.kind or old.repeat != new.repeat:
        return False
    if new.kind == KIND_REMINDER and (old.person_id or new.person_id):
        if old.person_id != new.person_id:
            return False
    elif old.device_id != new.device_id:
        return False
    a, b = old.text.strip().lower(), new.text.strip().lower()
    return a == b or bool(a and b and (a in b or b in a))


def replaced_jobs(
    scheduler: Scheduler, jobs_before: set[str], message: str, reply: str, lang: str,
    *, conservative: bool = False,
) -> list:
    """What this turn's new jobs replace, without touching it.

    There is no tool to move a reminder, and the model does not cancel the old
    one first: "My bad, it's at 4:30" got "I've updated the reminders" with both
    the old and the new ones left to ring (2026-11-05).
    """
    message = (message or "").strip().lower()
    if any(rx.search(message) for rx in L.pattern_list("schedule_keep_both", lang)):
        return []
    if not conservative and not (
        any(rx.search(message) for rx in L.pattern_list("schedule_correction", lang))
        or _matches_any_language("schedule_changed_claim", reply)
    ):
        return []
    jobs = scheduler.jobs()
    new = [j for j in jobs if j.id not in jobs_before]
    return [
        j for j in jobs
        if j.id in jobs_before and any(_same_scheduled_thing(j, n) for n in new)
    ]


async def async_drop_replaced(
    scheduler: Scheduler, jobs_before: set[str], message: str, reply: str, lang: str
) -> list:
    """Cancel what this turn's new jobs replace, and return it.

    In code, so that the tool descriptions the voice model is tuned on stay as
    they are.
    """
    replaced = replaced_jobs(scheduler, jobs_before, message, reply, lang)
    if replaced:
        await scheduler.async_cancel(replaced)
    return replaced


async def _async_cancel(scheduler, arguments) -> str:
    jobs = scheduler.jobs()
    now = scheduler.now()
    number = arguments.get("number")
    if number not in (None, ""):
        try:
            chosen = [jobs[int(number) - 1]]
        except (ValueError, TypeError, IndexError):
            return f"[There is no number {number}. Scheduled:\n{_listing(jobs, now, scheduler)}]"
    else:
        kind = arguments.get("kind")
        word = str(arguments.get("text") or "").strip().lower()
        chosen = [
            j for j in jobs
            if (not kind or j.kind == kind) and (not word or word in j.text.lower())
        ]
        if not chosen:
            return "Nothing matching is scheduled."
        if len(chosen) > 1 and arguments.get("all") is not True:
            return f"Several match; ask which:\n{_listing(chosen, now, scheduler)}"
    await scheduler.async_cancel(chosen)
    return "Cancelled:\n" + _listing(chosen, now, scheduler)
