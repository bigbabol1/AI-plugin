"""Reminders for arriving at or leaving a place ("when I get home")."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from .test_conversation import _voice_orch_with_intent  # noqa: F401  isort: skip (stubs HA first)

from custom_components.ai_plugin.scheduler import engine
from custom_components.ai_plugin.scheduler.engine import (
    HOME_ZONE,
    KIND_REMINDER,
    ON_ARRIVE,
    ON_LEAVE,
    Job,
    Scheduler,
)
from custom_components.ai_plugin.scheduler.tools import (
    async_call_tool,
    claims_schedule_set,
    place_label,
)

TZ = ZoneInfo("Europe/Berlin")
NOW = datetime(2026, 12, 9, 10, 0, tzinfo=TZ)
SAT = "sat-hall"
ANNA = "person.anna"


def _state(entity_id, state, **attrs):
    return SimpleNamespace(entity_id=entity_id, state=state, attributes=attrs)


def _scheduler(where="not_home", zones=(("zone.work", "Work"),)) -> Scheduler:
    hass = MagicMock()
    hass.services.async_call = AsyncMock()
    states = {ANNA: _state(ANNA, where, friendly_name="Anna")}
    states.update({eid: _state(eid, "0", friendly_name=name) for eid, name in zones})
    hass.states.get = lambda eid: states.get(eid)
    hass.states.async_all = lambda domain: [s for e, s in states.items() if e.startswith(domain + ".")]
    hass._states = states
    scheduler = Scheduler(hass, "e1")
    scheduler.now = lambda: NOW
    return scheduler


@pytest.fixture
def track():
    with patch.object(engine, "async_track_point_in_utc_time", MagicMock()), patch.object(
        engine, "async_track_state_change_event", MagicMock()
    ) as watch:
        yield watch


@pytest.fixture
def deliver():
    """Where a fired reminder went: spoken on a satellite, pushed to a phone."""
    sent: list[tuple] = []

    async def _announce(hass, device_id, key, lang, label=""):
        sent.append(("spoken", device_id, label))
        return "spoken"

    async def _notify(hass, person_id, title, text):
        sent.append(("phone", person_id, text))
        return True

    with patch.object(engine.satellite_speech, "async_announce", _announce), patch(
        "custom_components.ai_plugin.shortcuts.phone.async_notify_person", _notify
    ):
        yield sent


async def _set(scheduler, args, person_id=ANNA):
    return await async_call_tool(
        scheduler, scheduler._hass, "set_reminder", args,
        device_id=SAT, user_id="u1", person_id=person_id, language="en-US",
        user_message="remind me",
    )


async def _settle(scheduler) -> None:
    while scheduler._tasks:
        await asyncio.gather(*list(scheduler._tasks), return_exceptions=True)


async def _move(scheduler, old, new, person=ANNA) -> None:
    event = SimpleNamespace(data={
        "entity_id": person,
        "old_state": None if old is None else _state(person, old),
        "new_state": None if new is None else _state(person, new),
    })
    await scheduler._async_on_person_moved(event)
    await _settle(scheduler)


# ── setting one ──────────────────────────────────────────────────────────────


async def test_when_i_get_home(track) -> None:
    scheduler = _scheduler()
    reply = await _set(scheduler, {"text": "pack the spare parts bag", "arrive_at": "home"})
    (job,) = scheduler.jobs()
    assert (job.place, job.on, job.person_id, job.device_id) == (HOME_ZONE, ON_ARRIVE, ANNA, SAT)
    assert job.due == NOW + timedelta(days=engine.PLACE_REMINDER_DAYS)
    assert reply == "Reminder set for when the user arrives at Home: pack the spare parts bag."
    track.assert_called_with(scheduler._hass, [ANNA], scheduler._async_on_person_moved)


@pytest.mark.parametrize("word", ["zuhause", "Zu Hause", "daheim", "my home"])
async def test_home_in_other_words(track, word) -> None:
    scheduler = _scheduler()
    await _set(scheduler, {"text": "x", "arrive_at": word})
    assert scheduler.jobs()[0].place == HOME_ZONE


async def test_leaving_a_zone_by_its_name_goes_to_the_phone_only(track) -> None:
    scheduler = _scheduler(where="Work")
    reply = await _set(scheduler, {"text": "buy milk", "leave_from": "work"})
    (job,) = scheduler.jobs()
    assert (job.place, job.on, job.device_id) == ("zone.work", ON_LEAVE, None)
    assert reply == "Reminder set for when the user leaves Work: buy milk."


async def test_already_there_says_it_comes_next_time(track) -> None:
    scheduler = _scheduler(where="home")
    reply = await _set(scheduler, {"text": "x", "arrive_at": "home"})
    assert "is there now, so it comes the next time" in reply


async def test_unknown_place_is_not_set(track) -> None:
    scheduler = _scheduler()
    reply = await _set(scheduler, {"text": "x", "arrive_at": "the gym"})
    assert reply.startswith("[Not set: there is no place called the gym")
    assert scheduler.jobs() == []


async def test_nobody_known_is_not_set(track) -> None:
    scheduler = _scheduler()
    reply = await _set(scheduler, {"text": "x", "arrive_at": "home"}, person_id=None)
    assert reply.startswith("[Not set: I do not know who this is for")
    assert scheduler.jobs() == []


@pytest.mark.parametrize("where", ["unknown", "unavailable"])
async def test_location_unknown_is_not_set(track, where) -> None:
    scheduler = _scheduler(where=where)
    reply = await _set(scheduler, {"text": "x", "arrive_at": "home"})
    assert reply.startswith("[Not set: Home Assistant does not know where")
    assert scheduler.jobs() == []


async def test_a_clock_reminder_is_unchanged(track) -> None:
    scheduler = _scheduler()
    reply = await _set(scheduler, {"text": "trash", "at": "18:00"})
    (job,) = scheduler.jobs()
    assert job.place is None and job.on is None
    assert reply.startswith("Reminder set for today at 18:00")


# ── firing ───────────────────────────────────────────────────────────────────


async def test_arriving_home_fires_once(track, deliver) -> None:
    scheduler = _scheduler()
    await _set(scheduler, {"text": "pack the bag", "arrive_at": "home"})
    await _move(scheduler, "not_home", "home")
    assert deliver == [("spoken", SAT, "pack the bag"), ("phone", ANNA, "pack the bag")]
    assert scheduler.jobs() == []
    await _move(scheduler, "not_home", "home")
    assert len(deliver) == 2


async def test_leaving_fires(track, deliver) -> None:
    scheduler = _scheduler(where="Work")
    await _set(scheduler, {"text": "buy milk", "leave_from": "Work"})
    await _move(scheduler, "Work", "not_home")
    assert deliver == [("phone", ANNA, "buy milk")]


@pytest.mark.parametrize(
    ("old", "new"),
    [("unavailable", "home"), ("unknown", "home"), (None, "home"), ("home", "home"),
     ("not_home", "Work"), ("home", "not_home")],
)
async def test_what_is_not_arriving_home(track, deliver, old, new) -> None:
    scheduler = _scheduler()
    await _set(scheduler, {"text": "x", "arrive_at": "home"})
    await _move(scheduler, old, new)
    assert deliver == []
    assert len(scheduler.jobs()) == 1


async def test_someone_else_arriving_does_not_fire(track, deliver) -> None:
    scheduler = _scheduler()
    await _set(scheduler, {"text": "x", "arrive_at": "home"})
    await _move(scheduler, "not_home", "home", person="person.ben")
    assert deliver == []


async def test_it_lapses_unused(track, deliver) -> None:
    scheduler = _scheduler()
    await _set(scheduler, {"text": "x", "arrive_at": "home"})
    scheduler.now = lambda: NOW + timedelta(days=31)
    await scheduler._async_on_timer()
    await _settle(scheduler)
    assert deliver == [] and scheduler.jobs() == []


async def test_watched_again_after_a_restart(track) -> None:
    scheduler = _scheduler()
    await _set(scheduler, {"text": "x", "arrive_at": "home"})
    fresh = _scheduler()
    fresh._store = scheduler._store
    track.reset_mock()
    await fresh.async_load()
    assert fresh.jobs()[0].place == HOME_ZONE
    track.assert_called_with(fresh._hass, [ANNA], fresh._async_on_person_moved)


async def test_lapsed_while_down_is_dropped_on_load(track) -> None:
    scheduler = _scheduler()
    await _set(scheduler, {"text": "x", "arrive_at": "home"})
    fresh = _scheduler()
    fresh._store = scheduler._store
    fresh.now = lambda: NOW + timedelta(days=40)
    await fresh.async_load()
    assert fresh.jobs() == []


def test_old_stored_jobs_still_load() -> None:
    raw = {"id": "a1", "kind": KIND_REMINDER, "due": NOW.isoformat(), "text": "trash"}
    job = Job.from_dict(raw)
    assert job.place is None and not job.waits_for_place


async def test_no_watch_once_nothing_waits(track) -> None:
    scheduler = _scheduler()
    undo = MagicMock()
    track.return_value = undo
    await _set(scheduler, {"text": "x", "arrive_at": "home"})
    await scheduler.async_cancel(scheduler.jobs())
    undo.assert_called_once()


# ── listing and the claim check ──────────────────────────────────────────────


async def test_listing_names_the_place(track) -> None:
    scheduler = _scheduler()
    await _set(scheduler, {"text": "pack the bag", "arrive_at": "home"})
    listing = await async_call_tool(
        scheduler, scheduler._hass, "list_scheduled", {},
        device_id=SAT, user_id=None, person_id=ANNA, language="en",
    )
    assert listing == "1. reminder when Anna arrives at Home: pack the bag"
    assert place_label(scheduler.jobs()[0], scheduler) == "when Anna arrives at Home"


@pytest.mark.parametrize(
    "reply",
    [
        "I'll remind you to pack the bag when you get home.",
        "Okay, I will remind you.",
        "I've set a reminder for when you arrive.",
        "Ich erinnere dich daran, wenn du nach Hause kommst.",
        "Ich werde dich daran erinnern.",
        "Ich habe dir eine Erinnerung gestellt.",
        "Je te le rappellerai.",
        "Te lo recordaré.",
        "Ik herinner je eraan.",
    ],
)
def test_promises_are_recognised(reply) -> None:
    assert claims_schedule_set(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "You have a reminder set for 7.",
        "Your reminder is for tomorrow at 6.",
        "Du hast eine Erinnerung um 7.",
        "When should I remind you?",
        "Nothing is scheduled.",
    ],
)
def test_listings_and_questions_are_not_promises(reply) -> None:
    assert not claims_schedule_set(reply)
