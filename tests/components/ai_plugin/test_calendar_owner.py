"""Each person's events go into, and come out of, their own calendar."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from custom_components.ai_plugin.shortcuts import registry
from custom_components.ai_plugin.tools.calendar_events import async_add_event, async_remove_event
from custom_components.ai_plugin.tools.calendar_read import async_read_events

TZ = ZoneInfo("Europe/Berlin")
NOW = datetime(2026, 11, 2, 10, 0, tzinfo=TZ)
ARNE, NINA = "person.arne", "person.nina"


def _state(entity_id, name, features=7):
    return SimpleNamespace(
        entity_id=entity_id, attributes={"friendly_name": name, "supported_features": features}
    )


def _event(summary, hour):
    return SimpleNamespace(
        summary=summary, uid=summary, rrule=None, recurrence_id=None, location=None,
        start=datetime(2026, 11, 2, hour, tzinfo=TZ), end=datetime(2026, 11, 2, hour + 1, tzinfo=TZ),
    )


def _hass(*names, events=None):
    """Calendars by name, in a home with Arne and Nina."""
    calendars = [_state(f"calendar.c{i}", n) for i, n in enumerate(names)]
    people = [_state(ARNE, "Arne Berg"), _state(NINA, "Nina")]
    hass = MagicMock()
    hass.states.async_all = lambda domain=None: people if domain == "person" else calendars
    hass.by_name = {
        n: SimpleNamespace(
            async_create_event=AsyncMock(),
            async_delete_event=AsyncMock(),
            async_get_events=AsyncMock(return_value=(events or {}).get(n, [])),
        )
        for n in names
    }
    entities = {f"calendar.c{i}": hass.by_name[n] for i, n in enumerate(names)}
    hass.data = {"calendar": SimpleNamespace(get_entity=entities.get)}
    return hass


@pytest.fixture(autouse=True)
def exposed():
    with patch.object(registry, "is_exposed", return_value=True):
        yield


async def _added_to(hass, message, speaker, calendar=None, **kw) -> str | None:
    args = {"summary": "Dentist", "day": "tomorrow", "at": "10:00"}
    if calendar:
        args["calendar"] = calendar
    out = await async_add_event(hass, args, NOW, user_message=message, speaker=speaker, **kw)
    used = [n for n, e in hass.by_name.items() if e.async_create_event.await_count]
    assert len(used) <= 1 and bool(used) == out.startswith("Added"), out
    return used[0] if used else None


@pytest.mark.parametrize(
    ("message", "speaker", "calendar", "expected"),
    [
        ("Put the dentist on my calendar for tomorrow", NINA, None, "Nina's"),
        ("Put the dentist on my calendar for tomorrow", ARNE, None, "Arne's"),
        ("Put the dentist on the calendar", NINA, "my calendar", "Nina's"),
        # The model copied the calendar from an earlier reply.
        ("Add the dentist tomorrow at ten", NINA, "Arne's", "Nina's"),
        # The calendar the user names wins over who is speaking.
        ("Put the dentist in Arne's calendar", NINA, "Arne's", "Arne's"),
        ("Put the dentist in Nina's calendar", ARNE, None, "Nina's"),
        ("Put it in Mina's calendar", ARNE, "Mina's", "Nina's"),
        # A name in the event is not a calendar.
        ("Put Nina's birthday on my calendar", ARNE, "Nina's", "Arne's"),
        ("Put lunch with Nina on my calendar", ARNE, None, "Arne's"),
        ("Put on my calendar Nina's birthday", ARNE, None, "Arne's"),
        # Nobody knows whose: asked.
        ("Put the dentist on my calendar", None, None, None),
        ("Put the dentist on my calendar", None, "Arne's", None),
        ("Put the dentist in the hiking calendar", NINA, "hiking", None),
    ],
)
async def test_where_an_event_goes(message, speaker, calendar, expected) -> None:
    assert await _added_to(_hass("Arne's", "Nina's"), message, speaker, calendar) == expected


@pytest.mark.parametrize(
    ("message", "lang"),
    [("Trag den Zahnarzt in Ninas Kalender ein", "de"), ("Mets-le dans l'agenda de Nina", "fr"),
     ("Zet het in de agenda van Nina", "nl")],
)
async def test_a_calendar_named_in_other_languages(message, lang) -> None:
    hass = _hass("Arnes Kalender", "Ninas Kalender")
    assert await _added_to(hass, message, ARNE, language=lang) == "Ninas Kalender"


async def test_a_calendar_shared_by_all_and_one_calendar_alone() -> None:
    assert await _added_to(_hass("Arne's", "Family"), "Add the dentist", NINA) == "Family"
    assert await _added_to(_hass("Arne's", "Family"), "Add the dentist", ARNE) == "Arne's"
    work = _hass("Arne's", "Work")
    assert await _added_to(work, "Put it in my work calendar", ARNE, "work") == "Work"
    # With a single calendar there is nothing to choose.
    assert await _added_to(_hass("Arne's"), "Add the dentist", None) == "Arne's"


async def test_the_answer_to_a_question_keeps_the_calendar() -> None:
    asked = "Put the dentist in Nina's calendar tomorrow At what time?"
    hass = _hass("Arne's", "Nina's")
    assert await _added_to(hass, "At ten", ARNE, "Nina's", context=asked) == "Nina's"


def _busy():
    return _hass(
        "Arne's", "Nina's", "Holidays",
        events={"Arne's": [_event("Dentist", 15)], "Nina's": [_event("Yoga", 18)]},
    )


async def _read(message, speaker, **args) -> str:
    return await async_read_events(_busy(), args, NOW, user_message=message, speaker=speaker)


async def test_reading_my_calendar_leaves_out_the_others() -> None:
    out = await _read("What's on my calendar today?", NINA)
    assert "Yoga" in out and "Dentist" not in out
    out = await _read("Do I have anything today?", ARNE)
    assert "Dentist" in out and "Yoga" not in out
    out = await _read("What's on the calendar today?", NINA)
    assert "Dentist" in out and "Yoga" in out
    out = await _read("What's on Arne's calendar today?", NINA, calendar="Arne's")
    assert "Dentist" in out and "Yoga" not in out


async def test_reading_my_calendar_with_an_unknown_voice_says_whose_it_is() -> None:
    out = await _read("What's on my calendar today?", None)
    assert "not known who is speaking" in out and "(Arne's)" in out and "(Nina's)" in out


async def test_removing_from_someone_elses_calendar_is_asked_first() -> None:
    hass = _busy()
    args = {"summary": "Dentist", "day": "today"}
    out = await async_remove_event(
        hass, args, NOW, user_message="Cancel the dentist today", speaker=NINA
    )
    assert out.startswith("[Not removed") and "in Arne's" in out
    hass.by_name["Arne's"].async_delete_event.assert_not_awaited()
    question = "The dentist is in Arne's calendar. Should I remove it there?"
    out = await async_remove_event(
        hass, {**args, "calendar": "Arne's"}, NOW, user_message="Yes",
        previous_reply=question, context=f"Cancel the dentist today {question}", speaker=NINA,
    )
    assert out.startswith("Removed from Arne's")


async def test_removing_takes_the_speakers_own_of_two_alike() -> None:
    hass = _hass("Arne's", "Nina's", events={n: [_event("Dentist", 15)] for n in ("Arne's", "Nina's")})
    out = await async_remove_event(
        hass, {"summary": "Dentist"}, NOW, user_message="Cancel the dentist", speaker=NINA
    )
    assert out.startswith("Removed from Nina's")
    hass.by_name["Arne's"].async_delete_event.assert_not_awaited()


@pytest.mark.parametrize(
    ("tool", "function"),
    [("add_calendar_event", "async_add_event"), ("read_calendar", "async_read_events"),
     ("remove_calendar_event", "async_remove_event")],
)
async def test_the_orchestrator_hands_over_who_is_speaking(tool, function) -> None:
    from custom_components.ai_plugin.orchestrator import core

    from .test_conversation import _baseline_orch

    orch = _baseline_orch()
    orch._hass = _hass("Arne's", "Nina's")
    orch._scheduler = MagicMock()
    orch._turn_speakers = {"sat1": NINA}
    called = AsyncMock(return_value="ok")
    token = core._OPEN_QUESTION.set("Add the dentist. At what time?")
    try:
        with patch.object(core, function, called):
            await orch._dispatch_tool(tool, {}, None, user_message="At ten.", device_id="sat1")
    finally:
        core._OPEN_QUESTION.reset(token)
    assert called.await_args.kwargs["speaker"] == NINA
    assert called.await_args.kwargs["context"] == "Add the dentist. At what time?"


@pytest.mark.parametrize(
    ("reply", "expected"),
    [("At what time?", "Put it in Nina's calendar. At what time?"), ("Added to Arne's.", "")],
)
async def test_only_an_open_question_carries_over(reply, expected) -> None:
    from custom_components.ai_plugin.orchestrator import core

    from .test_conversation import _baseline_orch

    orch = _baseline_orch()
    seen = []

    async def _complete(*_a, **_k):
        seen.append(core._OPEN_QUESTION.get())
        return reply

    orch._provider = MagicMock()
    orch._provider.async_complete = _complete
    await orch.async_process("Put it in Nina's calendar.", "c1", "en")
    await orch.async_process("At ten.", "c1", "en")
    assert seen[0] == "" and seen[-1] == expected


async def test_a_shared_word_does_not_take_the_wrong_event() -> None:
    """2026-12-18: "Delete the yoga test" removed the speaker's plumber test."""
    hass = _hass("Arne's", "Nina's", events={
        "Arne's": [_event("Plumber test", 10)], "Nina's": [_event("yoga test", 11)],
    })
    args = {"summary": "yoga test", "day": "today"}
    out = await async_remove_event(
        hass, args, NOW, user_message="Delete the yoga test today", speaker=ARNE
    )
    assert out.startswith("[Not removed") and "yoga test" in out and "in Nina's" in out

    # Not in anyone's calendar: the near one is asked about, then goes on a yes.
    alone = _hass("Arne's", events={"Arne's": [_event("Plumber test", 10)]})
    out = await async_remove_event(
        alone, args, NOW, user_message="Delete the yoga test today", speaker=ARNE
    )
    assert out.startswith("[Not removed") and "Plumber test" in out
    for h in (hass, alone):
        for entity in h.by_name.values():
            entity.async_delete_event.assert_not_awaited()
    out = await async_remove_event(
        alone, args, NOW, user_message="Yes", previous_reply="Do you mean the plumber test?",
        speaker=ARNE,
    )
    assert out.startswith("Removed from Arne's: Plumber test")
