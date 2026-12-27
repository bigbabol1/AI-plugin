""""Tell me when the printer is done": reminders for a device's event."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from .test_conversation import _voice_orch_with_intent  # noqa: F401  isort: skip (stubs HA first)

from custom_components.ai_plugin.scheduler import device_watch, engine
from custom_components.ai_plugin.scheduler.engine import KIND_REMINDER, Job, Scheduler
from custom_components.ai_plugin.scheduler.tools import (
    async_call_tool,
    claims_alert_set,
    place_label,
)
from custom_components.ai_plugin.tools.ha_local.timers import asks_time_left

TZ = ZoneInfo("Europe/Berlin")
NOW = datetime(2026, 12, 24, 20, 0, tzinfo=TZ)
SAT = "sat-hall"
ANNA = "person.anna"
PRINT = "sensor.p1_remaining"
WASHER = "sensor.washer_status"
WINDOW = "binary_sensor.kitchen_window"
HALL = "sensor.hall_temperature"


def _state(entity_id, state, **attrs):
    return SimpleNamespace(entity_id=entity_id, state=state, attributes=attrs)


def _home() -> dict:
    states = [
        _state(PRINT, "0.5", friendly_name="Printer remaining time",
               device_class="duration", unit_of_measurement="h"),
        _state("sensor.p1_elapsed", "2.0", friendly_name="Printer total usage",
               device_class="duration", unit_of_measurement="h", state_class="total_increasing"),
        _state(WASHER, "running", friendly_name="Washer status", device_class="enum",
               options=["off", "running", "finished"]),
        _state("sensor.washer_door", "locked", friendly_name="Washer door state",
               device_class="enum", options=["locked", "unlocked"]),
        _state(WINDOW, "off", friendly_name="Kitchen window", device_class="window"),
        _state("binary_sensor.bath_window", "off", friendly_name="Bathroom window",
               device_class="window"),
        _state(HALL, "21.0", friendly_name="Hall temperature",
               device_class="temperature", unit_of_measurement="°C"),
        _state("climate.office", "heat", friendly_name="Office heater", current_temperature=19.0),
        _state("lock.front", "locked", friendly_name="Front door"),
        _state("switch.printer", "on", friendly_name="Printer plug"),
        _state("vacuum.robby", "cleaning", friendly_name="Robby"),
        _state("cover.garage", "closed", friendly_name="Garage door"),
        _state(ANNA, "home", friendly_name="Anna"),
    ]
    return {s.entity_id: s for s in states}


@pytest.fixture
def scheduler():
    hass = MagicMock()
    hass.services.async_call = AsyncMock()
    states = _home()
    hass.states.get = states.get
    hass.states.async_all = lambda domain=None: list(states.values())
    hass._states = states
    sched = Scheduler(hass, "e1")
    sched.now = lambda: NOW
    with patch.object(engine, "async_track_point_in_utc_time", MagicMock()), patch.object(
        engine, "async_track_state_change_event", MagicMock()
    ) as sched.track, patch.object(
        device_watch, "_entity_words",
        lambda _hass, s: (
            s.attributes["friendly_name"],
            f"{s.entity_id} {s.attributes['friendly_name']}".replace("_", " ").casefold(),
        ),
    ), patch.object(device_watch, "SETTLE_S", 0.01):
        yield sched


@pytest.fixture
def deliver():
    sent: list[tuple] = []

    async def _announce(hass, device_id, key, lang, label=""):
        sent.append((key, device_id, label))
        return "spoken"

    async def _notify(hass, person_id, title, text):
        sent.append(("phone", person_id, text))
        return True

    with patch.object(engine.satellite_speech, "async_announce", _announce), patch(
        "custom_components.ai_plugin.shortcuts.phone.async_notify_person", _notify
    ):
        yield sent


async def _set(scheduler, exposed=lambda _e: True, person_id=ANNA, resolve=None, device_id=SAT, **args):
    args = {"text": "It is done", **args}
    return await async_call_tool(
        scheduler, scheduler._hass, "set_reminder", args,
        device_id=device_id, user_id="u1", person_id=person_id, language="en-US",
        user_message="tell me when", is_exposed=exposed, resolve_person=resolve,
    )


async def _change(scheduler, entity_id, state, **attrs) -> None:
    old = scheduler._hass._states[entity_id]
    new = _state(entity_id, state, **{**old.attributes, **attrs})
    scheduler._hass._states[entity_id] = new
    await scheduler._async_on_device_changed(
        SimpleNamespace(data={"entity_id": entity_id, "old_state": old, "new_state": new})
    )


async def _settle(scheduler) -> None:
    while scheduler._tasks:
        await asyncio.gather(*list(scheduler._tasks), return_exceptions=True)


# ── setting one ──────────────────────────────────────────────────────────────


async def test_when_the_printer_is_done(scheduler) -> None:
    reply = await _set(scheduler, device="printer", event="finished", text="The printer is done")
    (job,) = scheduler.jobs()
    assert (job.kind, job.entity_id, job.event, job.device_id) == (
        KIND_REMINDER, PRINT, "finished", SAT)
    assert job.due == NOW + timedelta(days=engine.PLACE_REMINDER_DAYS)
    assert reply == (
        "Set, for one time: when Printer remaining time is finished, "
        "you will say: The printer is done"
    )
    scheduler.track.assert_called_with(
        scheduler._hass, [PRINT], scheduler._async_on_device_changed)


@pytest.mark.parametrize(
    ("args", "entity"),
    [
        ({"device": "the 3D printer", "event": "finished"}, PRINT),
        ({"device": "washer", "event": "finished"}, WASHER),
        ({"device": "Robby", "event": "finished"}, "vacuum.robby"),
        ({"device": "kitchen window", "event": "open"}, WINDOW),
        ({"device": "garage", "event": "open"}, "cover.garage"),
        ({"device": "front door", "event": "unlocked"}, "lock.front"),
        ({"device": "printer", "event": "off"}, "switch.printer"),
        ({"device": "hall", "event": "below", "value": 18}, HALL),
        ({"device": "office", "event": "above", "value": "20"}, "climate.office"),
    ],
)
async def test_which_entity_is_meant(scheduler, args, entity) -> None:
    reply = await _set(scheduler, **args)
    assert not reply.startswith("["), reply
    assert [j.entity_id for j in scheduler.jobs()] == [entity]


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ({"device": "window", "event": "open"}, "several devices match window: Bathroom window; Kitchen window"),
        ({"device": "Fenster", "event": "open"}, "no device called Fenster reports that it is open. These do: "),
        ({"device": "hall", "event": "below"}, "needs 'value'"),
        ({"device": "hall", "event": "raining"}, "'event' must be one of"),
        ({"device": "printer"}, "'event' must be one of"),
        ({"device": "kitchen window", "event": "closed"}, "this is the case already: Kitchen window is closed"),
        ({"device": "hall", "event": "above", "value": 20}, "this is the case already: Hall temperature is above 20"),
        ({"device": "printer", "event": "finished", "text": " "}, "'text' must be"),
    ],
)
async def test_not_set_says_why(scheduler, args, expected) -> None:
    reply = await _set(scheduler, **args)
    assert reply.startswith("[Not set") and expected in reply
    assert scheduler.jobs() == []


async def test_only_exposed_devices_are_watched_or_named(scheduler) -> None:
    reply = await _set(scheduler, exposed=lambda e: e == WASHER, device="printer", event="finished")
    assert scheduler.jobs() == []
    assert "Washer status" in reply and "Printer" not in reply
    reply = await _set(scheduler, exposed=lambda e: False, device="printer", event="finished")
    assert "no device you can see" in reply
    reply = await _set(scheduler, exposed=None, device="printer", event="finished")
    assert "no device you can see" in reply


async def test_no_reading_is_not_set(scheduler) -> None:
    scheduler._hass._states[PRINT].state = "unavailable"
    reply = await _set(scheduler, device="printer", event="finished")
    assert "gives no reading right now" in reply and scheduler.jobs() == []


async def test_for_someone_else_goes_to_their_phone(scheduler) -> None:
    with patch("custom_components.ai_plugin.shortcuts.phone.phones_of", lambda h, p: ["x"]):
        reply = await _set(
            scheduler, device="printer", event="finished", person="Ben",
            resolve=lambda n: "person.ben",
        )
    (job,) = scheduler.jobs()
    assert (job.person_id, job.device_id) == ("person.ben", None)
    assert reply.startswith("Set for Ben, for one time")


async def test_the_devices_room_in_area_does_not_fail(scheduler) -> None:
    with patch("custom_components.ai_plugin.scheduler.tools.satellite_in_area", lambda h, a: None):
        await _set(scheduler, device="kitchen window", event="open", area="kitchen")
    assert scheduler.jobs()[0].device_id == SAT


async def test_listed_with_its_event(scheduler) -> None:
    await _set(scheduler, device="hall", event="below", value=18, text="It is cold")
    out = await async_call_tool(
        scheduler, scheduler._hass, "list_scheduled", {}, device_id=SAT, user_id=None,
        person_id=None, language="en",
    )
    assert out == "1. reminder when Hall temperature is below 18: It is cold"
    out = await async_call_tool(
        scheduler, scheduler._hass, "cancel_scheduled", {"text": "cold"}, device_id=SAT,
        user_id=None, person_id=None, language="en",
    )
    assert out == "Cancelled:\n1. reminder when Hall temperature is below 18: It is cold"
    assert scheduler.jobs() == [] and scheduler._watched_devices == frozenset()


def test_label_without_the_entity() -> None:
    job = Job("1", KIND_REMINDER, NOW, entity_id="sensor.gone_time", event="finished")
    assert place_label(job) == "when gone time is finished"


# ── firing ───────────────────────────────────────────────────────────────────


async def test_done_is_said_once_as_its_own_sentence(scheduler, deliver) -> None:
    await _set(scheduler, device="printer", event="finished", text="The printer is done")
    await _change(scheduler, PRINT, "0.1")
    await _settle(scheduler)
    assert deliver == []
    await _change(scheduler, PRINT, "0.0")
    await _change(scheduler, PRINT, "0.0")
    await _settle(scheduler)
    assert deliver == [
        ("scheduled_say", SAT, "The printer is done"), ("phone", ANNA, "The printer is done")]
    assert scheduler.jobs() == []


async def test_a_short_zero_is_not_done(scheduler, deliver) -> None:
    await _set(scheduler, device="printer", event="finished")
    await _change(scheduler, PRINT, "0.0")
    await _change(scheduler, PRINT, "1.5")
    await _settle(scheduler)
    assert deliver == [] and len(scheduler.jobs()) == 1
    await _change(scheduler, PRINT, "0")
    await _settle(scheduler)
    assert len(deliver) == 2


async def test_unavailable_is_not_an_event_but_what_follows_can_be(scheduler, deliver) -> None:
    await _set(scheduler, device="washer", event="finished")
    for state in ("unavailable", "unknown", "running"):
        await _change(scheduler, WASHER, state)
    await _settle(scheduler)
    assert deliver == []
    await _change(scheduler, WASHER, "unavailable")
    await _change(scheduler, WASHER, "finished")
    await _settle(scheduler)
    assert len(deliver) == 2


async def test_a_door_opened_for_a_moment_counts(scheduler, deliver) -> None:
    await _set(scheduler, device="kitchen window", event="open")
    await _change(scheduler, WINDOW, "on")
    await _change(scheduler, WINDOW, "off")
    await _settle(scheduler)
    assert len(deliver) == 2


async def test_a_heaters_own_temperature(scheduler, deliver) -> None:
    await _set(scheduler, device="office", event="above", value=20)
    await _change(scheduler, "climate.office", "heat", current_temperature=20.0)
    await _settle(scheduler)
    assert deliver == []
    await _change(scheduler, "climate.office", "heat", current_temperature=20.5)
    await _settle(scheduler)
    assert len(deliver) == 2


async def test_other_devices_and_cancelled_alerts_stay_quiet(scheduler, deliver) -> None:
    await _set(scheduler, device="printer", event="finished")
    await _change(scheduler, WASHER, "finished")
    await _change(scheduler, PRINT, "0")
    await scheduler.async_cancel(scheduler.jobs())
    await _settle(scheduler)
    assert deliver == []


async def test_two_alerts_on_one_device(scheduler, deliver) -> None:
    await _set(scheduler, device="hall", event="below", value=20, text="a")
    await _set(scheduler, device="hall", event="below", value=18, text="b")
    await _change(scheduler, HALL, "19")
    await _settle(scheduler)
    assert [j.text for j in scheduler.jobs()] == ["b"]
    assert {d[2] for d in deliver} == {"a"}


async def test_kept_over_a_restart_and_told_if_it_happened_meanwhile(scheduler, deliver) -> None:
    await _set(scheduler, device="printer", event="finished", text="The printer is done")
    stored = {"jobs": [j.to_dict() for j in scheduler.jobs()]}
    scheduler._hass._states[PRINT].state = "0"
    again = Scheduler(scheduler._hass, "e1")
    again.now = lambda: NOW + timedelta(hours=1)
    again._store = MagicMock(async_load=AsyncMock(return_value=stored), async_save=AsyncMock())
    with patch.object(engine, "AFTER_RESTART_S", 0.02):
        await again.async_load()
        assert deliver == []
        await _settle(again)
    assert deliver[0] == ("scheduled_say", SAT, "The printer is done")
    assert again.jobs() == []


async def test_lapses_unused(scheduler, deliver) -> None:
    await _set(scheduler, device="printer", event="finished")
    scheduler.now = lambda: NOW + timedelta(days=engine.PLACE_REMINDER_DAYS, minutes=1)
    await scheduler._async_on_timer()
    await _settle(scheduler)
    assert deliver == [] and scheduler.jobs() == []


async def test_unload_stops_watching(scheduler) -> None:
    await _set(scheduler, device="printer", event="finished")
    undo = scheduler._device_unsub
    scheduler.async_unload()
    undo.assert_called_once()
    assert scheduler._device_unsub is None


def test_jobs_stored_before_still_load() -> None:
    job = Job.from_dict({"id": "1", "kind": KIND_REMINDER, "due": NOW.isoformat(), "text": "x"})
    assert not job.waits_for_event


# ── what a state says ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("entity", "state", "event", "expected"),
    [
        ("cover.a", "opening", "open", False), ("cover.a", "open", "open", True),
        ("cover.a", "closed", "closed", True), ("lock.a", "open", "unlocked", True),
        ("lock.a", "unlocking", "unlocked", False), ("media_player.a", "playing", "on", True),
        ("media_player.a", "standby", "off", True), ("vacuum.a", "docked", "finished", True),
        ("vacuum.a", "returning", "finished", False), ("sensor.a_status", "Program-Finished", "finished", True),
        ("light.a", "unavailable", "off", None),
    ],
)
def test_states(entity, state, event, expected) -> None:
    assert device_watch.has_happened(_state(entity, state), event) is expected


# ── the words ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("reply", [
    "I'll let you know when the printer is done.",
    "I will tell you once the washer has finished.",
    "Ich sage dir Bescheid, wenn der Drucker fertig ist.",
    "Je te préviendrai quand la machine aura fini.",
    "Te avisaré cuando termine la impresora.",
    "Vou avisar-te quando terminar.",
    "Dam ci znać, gdy drukarka skończy.",
    "Ik laat het je weten zodra de printer klaar is.",
])
def test_a_promise_to_tell(reply) -> None:
    assert claims_alert_set(reply)


@pytest.mark.parametrize("reply", [
    "The printer is done.", "Let me know when you are ready.", "Der Drucker ist fertig.",
    "I told Anna when dinner is.", "Sag mir Bescheid, wenn du etwas brauchst.",
])
def test_no_promise(reply) -> None:
    assert not claims_alert_set(reply)


@pytest.mark.parametrize("message", [
    "How much longer is the printer running?", "How much time is left for the print?",
    "When will the washer be done?", "Wie lange braucht der Drucker noch?",
    "Wann ist die Wäsche fertig?", "Combien de temps reste-t-il ?", "¿Cuánto le falta?",
    "Quanto tempo falta?", "Ile czasu jeszcze?", "Hoe lang duurt het nog?",
])
def test_asks_for_the_time_left(message) -> None:
    assert asks_time_left(message)


@pytest.mark.parametrize("message", [
    "Is the printer on?", "Turn on the printer", "How warm is it?", "Ist der Drucker an?",
])
def test_does_not_ask_for_it(message) -> None:
    assert not asks_time_left(message)


@pytest.mark.parametrize("message", [
    "Tell me when the printer is done", "Sag mir Bescheid, wenn der Drucker fertig ist",
    "Préviens-moi quand la machine a fini", "Avísame cuando termine la impresora",
    "Avisa-me quando a impressora terminar", "Daj mi znać, kiedy drukarka skończy",
    "Laat me weten wanneer de printer klaar is",
])
def test_asking_to_be_told_is_not_asking_how_long(message) -> None:
    assert not asks_time_left(message)


async def test_how_long_still_sets_no_alert(scheduler) -> None:
    """The model set one for "Wie lange braucht der Drucker noch?" in replay."""
    reply = await async_call_tool(
        scheduler, scheduler._hass, "set_reminder",
        {"text": "The printer is done", "device": "printer", "event": "finished"},
        device_id=SAT, user_id="u1", person_id=ANNA, language="de-DE",
        user_message="Wie lange braucht der Drucker noch?", is_exposed=lambda _e: True,
    )
    assert reply.startswith("[Not set: the user asked how long") and "timer_status" in reply
    assert scheduler.jobs() == []


# ── in a whole turn ──────────────────────────────────────────────────────────


def _turn(*responses):
    from custom_components.ai_plugin.providers import ChatResponse, ToolCall

    from .test_scheduler import _chatting, _wired

    orch, _ = _wired()
    _chatting(orch, *[
        ChatResponse(content=None, tool_calls=[ToolCall(id="c", name=r[0], arguments=r[1])])
        if isinstance(r, tuple) else ChatResponse(content=r, tool_calls=[])
        for r in responses
    ])
    return orch


async def test_a_promise_with_nothing_set_is_not_kept(scheduler) -> None:
    from custom_components.ai_plugin.i18n import L

    orch = _turn(*["I'll let you know when the printer is done."] * 4)
    reply = await orch.async_process("Tell me when the printer is done", "a1", "en")
    assert reply == L.template("schedule_not_set", "en")


@pytest.mark.parametrize("why", ["job", "timer"])
async def test_a_promise_something_will_keep_stays(scheduler, why) -> None:
    orch = _turn(*["I'll let you know when the printer is done."] * 4)
    if why == "job":
        await orch._scheduler.async_add(KIND_REMINDER, NOW, text="x", entity_id=PRINT, event="finished")
    with patch(
        "custom_components.ai_plugin.orchestrator.core.timer_store.all_timers",
        lambda h: ["t"] if why == "timer" else [],
    ):
        reply = await orch.async_process("Will you tell me?", "a2", "en")
    assert reply == "I'll let you know when the printer is done."


@pytest.mark.parametrize(
    ("message", "name", "args", "led"),
    [
        ("How much longer is the printer running?", "GetLiveContext", {"name": "printer"}, True),
        ("How much longer is the printer running?", "search_entities", {"query": "printer"}, True),
        ("Is the printer on?", "GetLiveContext", {"name": "printer"}, False),
        ("How much longer is the printer running?", "GetLiveContext", {}, False),
        ("How much longer is the printer running?", "HassTurnOn", {"name": "printer"}, False),
    ],
)
def test_a_lookup_is_led_by_the_time_left(message, name, args, led) -> None:
    from custom_components.ai_plugin.providers import tool_ok

    orch = _turn("x")
    orch._ha_local = SimpleNamespace(
        time_sensors_named=lambda n: ["Print time: 34 min"] if n == "printer" else []
    )
    out = orch._with_time_left(name, args, message, "[no such device]")
    if led:
        assert out == "Time left: Print time: 34 min.\n\n[no such device]" and tool_ok(out)
    else:
        assert out == "[no such device]"


def test_a_whole_word_beats_its_stem() -> None:
    among = [
        device_watch.Found("light.a", "Swirly", "light a 3d printed light"),
        device_watch.Found("switch.b", "3D Drucker", "3d drucker 3d printer"),
    ]
    assert [f.entity_id for f in device_watch.matching("the printer", among)] == ["switch.b"]
