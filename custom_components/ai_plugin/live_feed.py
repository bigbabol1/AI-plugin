"""Live feed of what the agent is doing, turn by turn.

An opt-in, in-memory event stream: a turn starts, the model is asked, tools
are called and answer, the reply streams out, the turn ends. The panel shows
it live and an admin websocket client can subscribe to it.

Levels (option ``live_feed``):

* ``off`` (default): nothing is built or stored.
* ``summary``: names, outcomes, timings, the device and the recognised
  speaker's name. No speech, replies, tool arguments or tool results.
* ``full``: also speech, the sanitised sentences streamed to the voice
  pipeline, tool arguments and results, redacted on a best-effort basis and
  size-capped. Redaction masks what it recognises (secret-looking keys, also
  inside JSON text and ``key=value`` text, bearer tokens, URL credentials,
  JWTs, long key-like runs); it cannot know every secret, so anything an
  admin must not see belongs at ``summary`` or ``off``.

Hidden model reasoning is never captured at any level. Events live in a ring
buffer in memory only; nothing is written to disk and payloads are never
logged. The speaker is a claim (a voice match or a login), never proof, so
``speaker_verified`` is always False.

This module is pure on purpose (no Home Assistant imports): the websocket
handler and the orchestrator stay thin and this logic is unit-tested.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

_LOGGER = logging.getLogger(__name__)

LIVE_LEVELS = ("off", "summary", "full")

EVENT_TYPES = frozenset(
    {
        "turn_started",
        "speaker",
        "model_request",
        "model_done",
        "reply_delta",
        "tool_call",
        "tool_result",
        "tool_skipped",
        "tool_limit",
        "turn_finished",
        "truncated",
        "closed",
    }
)

SPEAKER_BASES = ("voice_match", "ha_login")

RING_SIZE = 500
MAX_TURN_EVENTS = 200
MAX_TURN_DELTA_CHARS = 4000
MAX_REPLAY = 200
MAX_EVENT_BYTES = 8192
_MAX_OPEN_TURNS = 256

_TEXT_CAP = 400
_RESULT_CAP = 2000
_MAX_DEPTH = 6
_MAX_ITEMS = 30

REDACTED = "[redacted]"

# Keys that name hidden reasoning. Dropped at every level, at any depth.
_REASONING_KEY = re.compile(r"reasoning|think", re.IGNORECASE)
# Keys whose value is never shown at the summary level.
_SUMMARY_DROP = frozenset({"text", "reply", "arguments", "result", "speaker_score"})
# Secret key names are judged word by word (snake_case, kebab-case and
# camelCase are split), so "token" and "api_key" match while "max_tokens",
# "status_code", "author" or "bypass" do not.
_WORD_SPLIT = re.compile(r"[^A-Za-z0-9]+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SECRET_WORDS = frozenset(
    {
        "password", "passwd", "pwd", "pass", "passphrase", "passcode", "secret", "secrets",
        "token", "apikey", "auth", "authorization", "bearer", "cookie", "cookies", "session",
        "pin", "otp", "credential", "credentials",
    }
)
# A word that ends one of these is secret too ("wifipassword", "accesstoken").
_SECRET_SUFFIXES = ("password", "passwd", "passphrase", "secret", "token", "apikey", "credentials")
# "key" and "code" are only secret next to one of these words.
_KEY_QUALIFIERS = frozenset({"api", "private", "secret", "access", "auth", "ssh", "encryption", "signing", "master"})
_CODE_QUALIFIERS = frozenset(
    {"pin", "alarm", "access", "security", "verification", "verify", "auth", "door", "lock",
     "unlock", "secret", "login", "otp", "sms", "mfa", "2fa", "disarm", "arm", "passcode"}
)


def _is_secret_key(name: str) -> bool:
    """Whether a field called ``name`` holds a secret."""
    words = [w.lower() for w in _WORD_SPLIT.split(name[:80]) if w]
    for i, word in enumerate(words):
        if word in _SECRET_WORDS or word.endswith(_SECRET_SUFFIXES):
            return True
        before = words[i - 1] if i else ""
        if word == "key" and before in _KEY_QUALIFIERS:
            return True
        if word == "code" and (len(words) == 1 or before in _CODE_QUALIFIERS):
            return True
    return False


def _hides(value: Any) -> bool:
    """Whether a secret-keyed value carries anything worth masking."""
    return not (value is None or isinstance(value, bool) or value == "")


_BEARER = re.compile(r"(?i)\bbearer\s+\S+")
_USERINFO = re.compile(r"(?<=//)[^/\s:@]+:[^/\s@]+@")
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]*")
_HEX_RUN = re.compile(r"\b[0-9a-fA-F]{32,}\b")
_LONG_RUN = re.compile(r"[A-Za-z0-9+/=_-]{40,}")

# ``key=value``, ``key: value`` and ``"key": "value"`` inside text.
_KV_KEY = re.compile(r"""(?P<q>["']?)(?P<key>[A-Za-z][A-Za-z0-9_.\-]{0,63})(?P=q)\s*[:=]\s*""")
_KV_VALUE = re.compile(
    r"""\"(?:[^"\\]|\\.)*(?:"|$)|'(?:[^'\\]|\\.)*(?:'|$)"""
    r"""|(?:(?:Bearer|Basic|Digest|Token|Negotiate)\s+)?[^\s,;&"'}\])]+""",
    re.IGNORECASE,
)
_PLAIN_LITERAL = frozenset({"null", "none", "true", "false"})
_MAX_JSON_CHARS = 200_000

_Listener = Callable[[dict[str, Any]], None]


def _mask_pairs(text: str) -> str:
    """Mask the value after every secret-looking ``key=`` / ``key:`` in ``text``."""
    out: list[str] = []
    pos = 0
    while True:
        match = _KV_KEY.search(text, pos)
        if match is None:
            break
        end = match.end()
        if not _is_secret_key(match.group("key")):
            out.append(text[pos:end])
            pos = end
            continue
        value = _KV_VALUE.match(text, end)
        if (
            value is None
            or text.startswith(REDACTED, end)
            or value.group(0).lower() in _PLAIN_LITERAL
        ):
            out.append(text[pos:end])
            pos = end
            continue
        raw = value.group(0)
        quote = raw[0] if raw[0] in "\"'" else ""
        out.append(text[pos:end] + quote + REDACTED + (quote if len(raw) > 1 and raw[-1] == quote else ""))
        pos = value.end()
    out.append(text[pos:])
    return "".join(out)


def _scrub(value: str, cap: int) -> str:
    """Clip ``value`` to ``cap`` characters with secret-looking runs masked.

    The input is clipped first (with a margin so a token cut at the edge is
    still seen whole), so the cost stays bounded for any input size.
    """
    value = value[: cap + 256]
    value = _mask_pairs(value)
    value = _BEARER.sub(f"Bearer {REDACTED}", value)
    value = _USERINFO.sub(f"{REDACTED}@", value)
    value = _JWT.sub(REDACTED, value)
    value = _HEX_RUN.sub(REDACTED, value)

    def _mixed(match: re.Match[str]) -> str:
        run = match.group(0)
        # Mixed case plus digits: a key or token, not a snake_case entity id.
        if (
            any(c.isdigit() for c in run)
            and any(c.isupper() for c in run)
            and any(c.islower() for c in run)
        ):
            return REDACTED
        return run

    value = _LONG_RUN.sub(_mixed, value)
    return value if len(value) <= cap else value[: cap - 1] + "…"


_NOT_JSON = object()


def _parse_json_text(value: str, depth: int) -> Any:
    """The object inside a string that is JSON text, else ``_NOT_JSON``.

    Tool results often arrive as a JSON string; its secret keys are masked
    like those of a real dict. Broken or cut-off JSON falls back to the
    ``key=value`` masking in ``_scrub``.
    """
    if depth >= _MAX_DEPTH or len(value) > _MAX_JSON_CHARS:
        return _NOT_JSON
    text = value.lstrip()
    if not text or text[0] not in "{[":
        return _NOT_JSON
    try:
        parsed = json.loads(text)
    except (ValueError, RecursionError):
        return _NOT_JSON
    return parsed if isinstance(parsed, (dict, list)) else _NOT_JSON


def _clean(value: Any, level: str, cap: int, depth: int) -> Any:
    """A JSON-safe, redacted, size-capped copy of ``value``."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if value == value and value not in (float("inf"), float("-inf")) else None
    if isinstance(value, str):
        parsed = _parse_json_text(value, depth)
        if parsed is not _NOT_JSON:
            text = json.dumps(_clean(parsed, level, cap, depth + 1), ensure_ascii=False, default=str)
            return _scrub(text, cap)
        return _scrub(value, cap)
    if depth >= _MAX_DEPTH:
        return "…"
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in list(value.items())[:_MAX_ITEMS]:
            name = str(key)[:80]
            if _REASONING_KEY.search(name):
                continue
            if level == "summary" and name in _SUMMARY_DROP:
                continue
            if _is_secret_key(name) and _hides(item):
                out[name] = REDACTED
            else:
                out[name] = _clean(item, level, cap, depth + 1)
        return out
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_clean(item, level, cap, depth + 1) for item in list(value)[:_MAX_ITEMS]]
    return _scrub(str(value), cap)


def redact(value: Any, level: str = "full") -> Any:
    """Redact ``value`` for ``level`` (``summary`` or ``full``).

    Hidden-reasoning keys are removed at every level. ``summary`` also drops
    the keys that carry speech or tool data. ``full`` replaces the value of
    secret-looking keys with ``"[redacted]"`` (also inside strings that hold
    JSON, and after ``key=`` or ``key:`` in plain text) and masks bearer
    tokens, URL credentials, JWTs and long hex or base64-like runs in
    strings, then caps string length: 400 characters, 2000 for a ``result``.
    This is best effort: it masks what it recognises, not every secret.
    """
    level = "summary" if level == "summary" else "full"
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in list(value.items())[:_MAX_ITEMS]:
            name = str(key)[:80]
            if _REASONING_KEY.search(name):
                continue
            if level == "summary" and name in _SUMMARY_DROP:
                continue
            cap = _RESULT_CAP if name == "result" else _TEXT_CAP
            if _is_secret_key(name) and _hides(item):
                out[name] = REDACTED
            else:
                out[name] = _clean(item, level, cap, 1)
        return out
    return _clean(value, level, _TEXT_CAP, 0)


def speaker_claim(
    *,
    checked: bool,
    identity_name: str | None = None,
    identity_person_id: str | None = None,
    identity_score: float | None = None,
    login_name: str | None = None,
    login_person_id: str | None = None,
) -> dict[str, Any]:
    """The speaker fields for an event.

    A voice match wins; otherwise a login linked to a person is the basis.
    Either is a claim about who probably spoke, not an authentication, so
    ``speaker_verified`` is always False.
    """
    if identity_name or identity_person_id:
        name, person, basis = identity_name, identity_person_id, "voice_match"
        score = identity_score
    elif login_name or login_person_id:
        name, person, basis = login_name, login_person_id, "ha_login"
        score = None
    else:
        name = person = basis = None
        score = None
    claim: dict[str, Any] = {
        "speaker_name": name,
        "speaker_person_id": person,
        "speaker_basis": basis,
        "speaker_checked": bool(checked),
        "speaker_verified": False,
    }
    if score is not None:
        claim["speaker_score"] = round(float(score), 3)
    return claim


class _Turn:
    """Bookkeeping for one open turn."""

    __slots__ = ("device", "conversation", "events", "delta_chars", "truncated", "delta_truncated")

    def __init__(self, device: str | None, conversation: str | None) -> None:
        self.device = device
        self.conversation = conversation
        self.events = 0
        self.delta_chars = 0
        self.truncated = False
        self.delta_truncated = False


class LiveFeed:
    """The ring buffer and listeners of one config entry."""

    def __init__(self, level: str = "off") -> None:
        self.level = level if level in LIVE_LEVELS else "off"
        self.seq = 0
        # Names this feed: a reloaded entry builds a new one that numbers its
        # events from 1 again, and a client must not mistake that for old news.
        self.epoch = uuid.uuid4().hex[:12]
        self._ring: deque[dict[str, Any]] = deque(maxlen=RING_SIZE)
        self._turns: OrderedDict[str, _Turn] = OrderedDict()
        self._listeners: list[tuple[_Listener, str | None]] = []
        self._closed = False

    @property
    def enabled(self) -> bool:
        return self.level != "off" and not self._closed

    def start_turn(
        self,
        *,
        conversation_id: str | None,
        device_id: str | None,
        text: str | None,
        source: str = "voice/text",
    ) -> str | None:
        """Open a turn and emit ``turn_started``; None when the feed is off."""
        if not self.enabled:
            return None
        try:
            turn_id = uuid.uuid4().hex[:12]
            self._turns[turn_id] = _Turn(device_id, conversation_id)
            while len(self._turns) > _MAX_OPEN_TURNS:
                self._turns.popitem(last=False)
            self.emit(turn_id, "turn_started", source=source, text=text or "")
            return turn_id
        except Exception:  # noqa: BLE001 — the feed never fails a turn
            _LOGGER.debug("AI Plugin: live feed could not start a turn", exc_info=True)
            return None

    def emit(self, turn_id: str | None, type: str, **fields: Any) -> None:  # noqa: A002
        """Record one event of an open turn. Never raises, never awaits."""
        if turn_id is None or not self.enabled or type not in EVENT_TYPES:
            return
        try:
            self._emit(turn_id, type, fields)
        except Exception:  # noqa: BLE001 — the feed never fails a turn
            _LOGGER.debug("AI Plugin: live feed emit failed", exc_info=True)

    def _emit(self, turn_id: str, type: str, fields: dict[str, Any]) -> None:
        turn = self._turns.get(turn_id)
        if turn is None:
            return
        finishing = type == "turn_finished"
        if type == "reply_delta":
            if self.level != "full" or turn.delta_truncated:
                return
        if turn.events >= MAX_TURN_EVENTS and not finishing:
            if not turn.truncated:
                turn.truncated = True
                self._publish(turn_id, turn, "truncated", {"reason": "turn_events"})
            return
        if type == "reply_delta":
            event_fields = self._clean_fields(fields)
            used = len(str(event_fields.get("text", "")))
            if turn.delta_chars + used > MAX_TURN_DELTA_CHARS:
                turn.delta_truncated = True
                self._publish(turn_id, turn, "truncated", {"reason": "reply_delta"})
                return
            turn.delta_chars += used
        self._publish(turn_id, turn, type, fields)
        if finishing:
            self._turns.pop(turn_id, None)

    def _clean_fields(self, fields: dict[str, Any]) -> dict[str, Any]:
        cleaned = redact(fields, self.level)
        if "speaker_verified" in cleaned or any(k.startswith("speaker_") for k in cleaned):
            cleaned["speaker_verified"] = False
        basis = cleaned.get("speaker_basis")
        if basis is not None and basis not in SPEAKER_BASES:
            cleaned["speaker_basis"] = None
        return cleaned

    def _publish(self, turn_id: str, turn: _Turn, type: str, fields: dict[str, Any]) -> None:  # noqa: A002
        body = self._clean_fields(fields)
        if type in ("speaker", "turn_finished"):
            body["speaker_verified"] = False
        turn.events += 1
        self.seq += 1
        event: dict[str, Any] = {
            "seq": self.seq,
            "epoch": self.epoch,
            "time": datetime.now(timezone.utc).isoformat(),
            "turn": turn_id,
            "type": type,
            "device": turn.device,
            "conversation": turn.conversation,
        }
        for key, value in body.items():
            if key not in event:
                event[key] = value
        event = self._fit(event)
        self._ring.append(event)
        self._deliver(event)

    @staticmethod
    def _size(event: dict[str, Any]) -> int:
        return len(json.dumps(event, ensure_ascii=False, default=str).encode("utf-8"))

    def _fit(self, event: dict[str, Any]) -> dict[str, Any]:
        """Keep one event under ``MAX_EVENT_BYTES``."""
        if self._size(event) <= MAX_EVENT_BYTES:
            return event
        heavy = [k for k in ("arguments", "result", "text", "reply") if k in event]
        for key in heavy:
            value = event[key]
            if not isinstance(value, str):
                value = json.dumps(value, ensure_ascii=False, default=str)
            event[key] = value[:1500] + "…"
            event["clipped"] = True
        if self._size(event) <= MAX_EVENT_BYTES:
            return event
        for key in heavy:
            event.pop(key, None)
        event["clipped"] = True
        return event

    def _deliver(self, event: dict[str, Any]) -> None:
        for listener, device in list(self._listeners):
            if device is not None and event["type"] != "closed" and event.get("device") != device:
                continue
            try:
                listener(event)
            except Exception:  # noqa: BLE001 — one listener never stops the others
                _LOGGER.debug("AI Plugin: live feed listener failed", exc_info=True)

    def subscribe(
        self,
        listener: _Listener,
        *,
        device_id: str | None = None,
        since_seq: int | None = None,
        epoch: str | None = None,
    ) -> Callable[[], None]:
        """Call ``listener(event)`` for new events; returns the undo.

        With ``since_seq`` the events newer than it still in the ring (at most
        ``MAX_REPLAY``, the most recent) are delivered first, in order.
        ``device_id`` limits delivery to that device's turns. ``epoch`` is the
        feed the client last saw. When it names another feed (a reload gave a
        new one), the client's numbers mean nothing here and everything this
        feed holds is new to it, so the replay starts from the beginning of
        this feed's ring, still capped at ``MAX_REPLAY``; the client tells the
        feeds apart by the ``epoch`` on each event. A client that sends none
        is trusted to be on this feed.
        """
        entry = (listener, device_id)
        if since_seq is not None:
            after = since_seq if epoch is None or epoch == self.epoch else 0
            backlog = [
                e
                for e in self._ring
                if e["seq"] > after and (device_id is None or e.get("device") == device_id)
            ][-MAX_REPLAY:]
            for event in backlog:
                try:
                    listener(event)
                except Exception:  # noqa: BLE001
                    _LOGGER.debug("AI Plugin: live feed listener failed", exc_info=True)
        if self._closed:
            return lambda: None
        self._listeners.append(entry)

        def unsubscribe() -> None:
            if entry in self._listeners:
                self._listeners.remove(entry)

        return unsubscribe

    def close(self) -> None:
        """Tell subscribers the feed is gone (once) and drop them."""
        if self._closed:
            return
        try:
            if self.level != "off":
                self.seq += 1
                event = {
                    "seq": self.seq,
                    "epoch": self.epoch,
                    "time": datetime.now(timezone.utc).isoformat(),
                    "turn": None,
                    "type": "closed",
                    "device": None,
                    "conversation": None,
                }
                self._ring.append(event)
                self._deliver(event)
        except Exception:  # noqa: BLE001
            _LOGGER.debug("AI Plugin: live feed close failed", exc_info=True)
        finally:
            self._closed = True
            self._listeners.clear()
            self._turns.clear()
