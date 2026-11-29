"""'What did you just say?' after an automation spoke quotes that announcement."""

from __future__ import annotations

from datetime import datetime
from unittest.mock import AsyncMock

import pytest

from custom_components.ai_plugin.activity import ActivityLog
from custom_components.ai_plugin.announcements import (
    AnnouncementLog,
    asks_what_was_said,
    spoken_text,
)

_LAUNDRY_LINK = (
    "media-source://tts/tts.home_assistant_cloud?message=W%C3%A4sche+ist+fertig."
    "&language=de-DE&voice=ElkeNeural"
)


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _log() -> tuple[AnnouncementLog, _Clock]:
    clock = _Clock()
    log = AnnouncementLog(clock=clock, wall_clock=lambda: datetime(2026, 11, 26, 20, 49))
    return log, clock


# --- which service calls speak --------------------------------------------


def test_a_ui_automation_playing_a_tts_link_is_heard() -> None:
    """The shape the automation editor stores: the link inside ``media``."""
    data = {
        "entity_id": ["media_player.kitchen", "media_player.hall"],
        "media": {"media_content_id": _LAUNDRY_LINK, "media_content_type": "audio/mp3"},
    }
    assert spoken_text("media_player", "play_media", data) == "Wäsche ist fertig."


@pytest.mark.parametrize(
    ("domain", "service", "data", "said"),
    [
        ("media_player", "play_media", {"media_content_id": _LAUNDRY_LINK}, "Wäsche ist fertig."),
        ("tts", "speak", {"message": "The door is open."}, "The door is open."),
        ("tts", "cloud_say", {"message": "Dinner is ready."}, "Dinner is ready."),
        ("assist_satellite", "announce", {"message": "Time for bed."}, "Time for bed."),
        ("assist_satellite", "start_conversation", {"start_message": "Shall I lock up?"}, "Shall I lock up?"),
        ("music_assistant", "play_announcement", {"url": _LAUNDRY_LINK}, "Wäsche ist fertig."),
    ],
)
def test_speaking_services_are_heard(domain, service, data, said) -> None:
    assert spoken_text(domain, service, data) == said


@pytest.mark.parametrize(
    ("domain", "service", "data"),
    [
        ("media_player", "play_media", {"media_content_id": "http://radio.example/stream.mp3"}),
        ("media_player", "play_media", {"media_content_id": "/api/tts_proxy/abc.mp3"}),
        ("media_player", "volume_set", {"volume_level": 0.2}),
        ("tts", "clear_cache", {}),
        ("tts", "speak", {"message": "   "}),
        ("light", "turn_on", {"entity_id": "light.hall"}),
        ("notify", "mobile_app_phone", {"message": "Laundry is done."}),
    ],
)
def test_other_calls_are_not(domain, service, data) -> None:
    """The assistant's own replies play from a rendered file (tts_proxy) and
    must not count; a phone notification is not heard in the room."""
    assert spoken_text(domain, service, data) is None


# --- the question ----------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("What did you just say?", "en"),
        ("Sorry, what did you say?", "en"),
        ("What was that?", "en"),
        ("What was that announcement?", "en"),
        ("Can you repeat that?", "en"),
        ("Say that again, please.", "en"),
        ("Was hast du gerade gesagt?", "de"),
        ("Was hast du gesagt?", "de"),
        ("Was war das eben?", "de"),
        ("Was wurde da gerade durchgesagt?", "de"),
        ("Kannst du das nochmal sagen?", "de"),
        ("Wie bitte?", "de"),
        ("Qu'est-ce que tu as dit ?", "fr"),
        ("Tu as dit quoi ?", "fr"),
        ("¿Qué dijiste?", "es"),
        ("Wat zei je net?", "nl"),
        ("Co powiedziałeś?", "pl"),
        ("O que você disse?", "pt"),
    ],
)
def test_asking_what_was_said(text: str, lang: str) -> None:
    assert asks_what_was_said(text, lang)


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("What did you say about the weather tomorrow?", "en"),
        ("What did I say yesterday?", "en"),
        ("What was that song called?", "en"),
        ("Repeat that every morning at seven.", "en"),
        ("Was hast du gestern über das Wetter gesagt?", "de"),
        ("Was war das für ein Lied?", "de"),
        ("", "en"),
    ],
)
def test_other_questions_are_not(text: str, lang: str) -> None:
    assert not asks_what_was_said(text, lang)


# --- the log ---------------------------------------------------------------


def test_the_announcement_is_quoted_with_its_time() -> None:
    log, _ = _log()
    log.heard("Wäsche ist fertig.")
    assert (
        log.answer("What did you just say?", "dev-bath", "en")
        == 'That was an announcement at 20:49: "Wäsche ist fertig."'
    )
    assert (
        log.answer("Was hast du gerade gesagt?", "dev-bath", "de")
        == "Das war eine Durchsage um 20:49: „Wäsche ist fertig.“"
    )


def test_our_own_later_reply_on_that_satellite_is_what_was_said() -> None:
    log, clock = _log()
    log.heard("Wäsche ist fertig.")
    clock.now += 30
    log.replied("dev-bath")
    assert log.answer("What did you just say?", "dev-bath", "en") is None


def test_a_reply_on_another_satellite_does_not_count() -> None:
    log, clock = _log()
    log.heard("Wäsche ist fertig.")
    clock.now += 30
    log.replied("dev-kitchen")
    assert log.answer("What did you just say?", "dev-bath", "en") is not None


def test_a_reply_before_the_announcement_does_not_hide_it() -> None:
    log, clock = _log()
    log.replied("dev-bath")
    clock.now += 30
    log.heard("Wäsche ist fertig.")
    assert log.answer("What did you just say?", "dev-bath", "en") is not None


def test_an_old_announcement_is_not_just_said() -> None:
    log, clock = _log()
    log.heard("Wäsche ist fertig.")
    clock.now += 11 * 60
    assert log.answer("What did you just say?", "dev-bath", "en") is None


def test_nothing_heard_leaves_the_question_to_the_model() -> None:
    log, _ = _log()
    assert log.answer("What did you just say?", "dev-bath", "en") is None


def test_the_newest_announcement_is_quoted() -> None:
    log, clock = _log()
    log.heard("The door is open.")
    clock.now += 60
    log.heard("Wäsche ist fertig.")
    assert "Wäsche ist fertig." in log.answer("What was that?", None, "en")


def test_one_call_on_many_speakers_is_one_sentence() -> None:
    log, clock = _log()
    log.heard("Wäsche ist fertig.")
    clock.now += 1
    log.heard("Wäsche ist fertig.")
    assert len(log._said) == 1


def test_a_turn_in_the_activity_log_counts_as_our_reply() -> None:
    """The setup listens to the activity log; a turn with a reply is ours."""
    from custom_components.ai_plugin.announcements import async_setup_announcement_log

    class _Bus:
        def async_listen(self, *_a, **_k):
            return lambda: None

    class _Hass:
        bus = _Bus()

    log, clock = _log()
    activity = ActivityLog()
    undo = async_setup_announcement_log(_Hass(), log, activity)
    log.use_wall_clock(lambda: datetime(2026, 11, 26, 20, 49))
    log.heard("Wäsche ist fertig.")
    clock.now += 5
    activity.record(text="Hi", reply="Hello.", seconds=1.0, device="dev-bath")
    assert log.answer("What did you just say?", "dev-bath", "en") is None
    undo()


def test_the_bus_listener_notes_a_speaking_call() -> None:
    from custom_components.ai_plugin.announcements import async_setup_announcement_log

    seen = {}

    class _Bus:
        def async_listen(self, event_type, handler, event_filter=None):
            seen["handler"], seen["filter"] = handler, event_filter
            return lambda: None

    class _Hass:
        bus = _Bus()

    log, _ = _log()
    async_setup_announcement_log(_Hass(), log)
    log.use_wall_clock(lambda: datetime(2026, 11, 26, 20, 49))

    class _Event:
        data = {
            "domain": "media_player",
            "service": "play_media",
            "service_data": {"media": {"media_content_id": _LAUNDRY_LINK}},
        }

    assert seen["filter"](_Event.data)
    assert not seen["filter"]({"domain": "light", "service": "turn_on"})
    seen["handler"](_Event())
    assert log.answer("What was that?", None, "en") is not None


# --- in the turn -----------------------------------------------------------


async def test_the_question_is_answered_without_the_model() -> None:
    from .test_tool_switches import _off, _scheduled_orch, _text

    orch = _scheduled_orch(_off(), [])
    log, _ = _log()
    log.heard("Wäsche ist fertig.")
    orch._announcements = log
    orch._provider.async_chat = AsyncMock(
        side_effect=[_text("I haven't said anything yet in this conversation.")]
    )
    reply = await orch.async_process(
        "What did you just say?", "c-recall", "en", device_id="dev-bath"
    )
    assert reply == 'That was an announcement at 20:49: "Wäsche ist fertig."'
    orch._provider.async_chat.assert_not_awaited()


async def test_with_no_announcement_the_model_answers() -> None:
    from .test_tool_switches import _off, _scheduled_orch, _text

    orch = _scheduled_orch(_off(), [])
    log, _ = _log()
    orch._announcements = log
    orch._provider.async_chat = AsyncMock(side_effect=[_text("I said it is 20:49.")])
    reply = await orch.async_process(
        "What did you just say?", "c-recall2", "en", device_id="dev-bath"
    )
    assert reply == "I said it is 20:49."
    orch._provider.async_chat.assert_awaited()


def test_the_event_filter_is_a_callback(monkeypatch) -> None:
    """Home Assistant raises on an event filter not marked @callback; that
    raise once left the log empty on the live install (2026-11-26)."""
    import sys

    from custom_components.ai_plugin.announcements import async_setup_announcement_log

    def _callback(func):
        func._hass_callback = True
        return func

    monkeypatch.setattr(sys.modules["homeassistant.core"], "callback", _callback)

    class _Bus:
        def async_listen(self, event_type, handler, event_filter=None):
            if event_filter is not None and not getattr(event_filter, "_hass_callback", False):
                raise RuntimeError("Event filter is not a callback")
            return lambda: None

    class _Hass:
        bus = _Bus()

    log, _ = _log()
    async_setup_announcement_log(_Hass(), log)()
