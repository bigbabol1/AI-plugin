"""What the house said lately, so "what did you just say?" has an answer.

An automation that speaks ("Laundry is done." on every speaker) sounds like
the assistant, but its words never pass through the conversation agent. Asked
"what did you just say?" right after one, the model answered "I haven't said
anything yet" (2026-11-26), which was true for the model and wrong for the
person who heard it.

This module keeps the last few sentences that Home Assistant was asked to
speak by service call: ``tts.speak`` and the older ``tts.*_say`` services,
``assist_satellite.announce`` and ``start_conversation``, and a
``media_player.play_media`` of a ``media-source://tts/`` link. It also notes
when the assistant last replied on each satellite. When someone asks what was
just said and an announcement came after the assistant's last reply there,
the announcement is quoted in code. Otherwise the model answers as before,
from its own history.

The assistant's own replies are not recorded here: the voice pipeline plays
them from a rendered TTS file, not through these services.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import logging
import re
import time
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

from .i18n import L, SUPPORTED_LANGS

_LOGGER = logging.getLogger(__name__)

# How many sentences to keep, and how old one may be to count as "just said".
_KEEP = 8
_MAX_AGE_S = 10 * 60
# One call that plays on several speakers is one sentence; so is the same
# sentence sent again a moment later by a second automation step.
_SAME_SENTENCE_S = 5.0
_MAX_TEXT = 300

_TTS_LINK = "media-source://tts/"
# Home Assistant's EVENT_CALL_SERVICE.
_EVENT_CALL_SERVICE = "call_service"
_EDGE_RE = re.compile(r"^[\s,.!?…¿¡]+|[\s,.!?…]+$")
_SPACE_RE = re.compile(r"[\s,]+")


@dataclass(frozen=True)
class Announcement:
    text: str
    at: float  # time.monotonic()
    when: datetime  # local wall clock, for the spoken answer


def _tts_link_message(link: Any) -> str | None:
    """The sentence in a ``media-source://tts/<engine>?message=...`` link."""
    if not isinstance(link, str) or not link.startswith(_TTS_LINK):
        return None
    values = parse_qs(urlsplit(link).query).get("message")
    return values[0] if values else None


def spoken_text(domain: str, service: str, data: dict[str, Any] | None) -> str | None:
    """The sentence a service call makes a speaker say, or None."""
    data = data or {}
    text: Any = None
    if domain == "tts" and (service == "speak" or service.endswith("_say")):
        text = data.get("message")
    elif domain == "assist_satellite" and service == "announce":
        text = data.get("message") or _tts_link_message(data.get("media_id"))
    elif domain == "assist_satellite" and service == "start_conversation":
        text = data.get("start_message") or _tts_link_message(data.get("start_media_id"))
    elif domain == "media_player" and service == "play_media":
        media = data.get("media")
        link = data.get("media_content_id")
        if link is None and isinstance(media, dict):
            link = media.get("media_content_id")
        text = _tts_link_message(link)
    elif domain == "music_assistant" and service == "play_announcement":
        text = _tts_link_message(data.get("url"))
    if not isinstance(text, str):
        return None
    text = " ".join(text.split())
    if not text:
        return None
    return text if len(text) <= _MAX_TEXT else text[: _MAX_TEXT - 1] + "…"


def _normalized(text: str | None) -> str:
    return _SPACE_RE.sub(" ", _EDGE_RE.sub("", (text or "").lower())).strip()


def asks_what_was_said(text: str | None, lang: str | None = None) -> bool:
    """True when the whole message asks what was just said, in ``lang`` or,
    with no language given, in any language we have."""
    norm = _normalized(text)
    if not norm:
        return False
    codes = [lang] if lang in SUPPORTED_LANGS else SUPPORTED_LANGS
    return any(rx.search(norm) for code in codes for rx in L.pattern_list("what_was_said", code))


class AnnouncementLog:
    """The last sentences the house spoke, and the assistant's last reply per
    satellite."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._clock = clock
        self._wall_clock = wall_clock or (lambda: datetime.now().astimezone())
        self._said: deque[Announcement] = deque(maxlen=_KEEP)
        self._replied: dict[str | None, float] = {}

    def use_wall_clock(self, wall_clock: Callable[[], datetime]) -> None:
        """Read the spoken time from ``wall_clock`` (Home Assistant's zone)."""
        self._wall_clock = wall_clock

    def heard(self, text: str) -> None:
        """Note one sentence the house was asked to speak."""
        now = self._clock()
        last = self._said[-1] if self._said else None
        if last is not None and last.text == text and now - last.at < _SAME_SENTENCE_S:
            return
        self._said.append(Announcement(text, now, self._wall_clock()))

    def replied(self, device: str | None) -> None:
        """Note that the assistant just answered on ``device``."""
        self._replied[device] = self._clock()

    def last_unanswered(self, device: str | None) -> Announcement | None:
        """The newest announcement still "just said" and newer than the
        assistant's last reply on ``device``, or None."""
        if not self._said:
            return None
        newest = self._said[-1]
        if self._clock() - newest.at > _MAX_AGE_S:
            return None
        if self._replied.get(device, float("-inf")) >= newest.at:
            return None
        return newest

    def answer(self, message: str, device: str | None, lang: str) -> str | None:
        """The reply to "what did you just say?" when an announcement is the
        answer, else None for the model to answer."""
        if not asks_what_was_said(message, lang):
            return None
        said = self.last_unanswered(device)
        if said is None:
            return None
        return L.template(
            "what_was_said", lang, time=said.when.strftime("%H:%M"), text=said.text
        )


def async_setup_announcement_log(hass, log: AnnouncementLog, activity=None) -> Callable[[], None]:
    """Fill ``log`` from service calls and, when given, the activity log's
    turns. Returns the undo."""
    from homeassistant.core import callback  # noqa: PLC0415

    try:
        from homeassistant.util import dt as dt_util  # noqa: PLC0415

        log.use_wall_clock(dt_util.now)
    except (ImportError, AttributeError):
        pass

    @callback  # Home Assistant refuses an event filter that is not one
    def _speaks(event_data: dict[str, Any]) -> bool:
        return event_data.get("domain") in {
            "tts",
            "assist_satellite",
            "media_player",
            "music_assistant",
        }

    @callback
    def _on_call(event) -> None:
        try:
            text = spoken_text(
                str(event.data.get("domain") or ""),
                str(event.data.get("service") or ""),
                event.data.get("service_data"),
            )
            if text:
                log.heard(text)
        except Exception:  # noqa: BLE001 — never disturbs the call itself
            _LOGGER.debug("AI Plugin: announcement not noted", exc_info=True)

    undo_calls = hass.bus.async_listen(_EVENT_CALL_SERVICE, _on_call, event_filter=_speaks)

    undo_turns: Callable[[], None] = lambda: None
    if activity is not None:

        def _on_turn(turn: dict[str, Any]) -> None:
            if turn.get("reply"):
                log.replied(turn.get("device"))

        undo_turns = activity.add_listener(_on_turn)

    def _undo() -> None:
        undo_calls()
        undo_turns()

    return _undo
