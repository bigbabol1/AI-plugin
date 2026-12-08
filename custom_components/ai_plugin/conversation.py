"""AI Plugin conversation entity — integrates with HA Assist pipeline."""

from __future__ import annotations

import asyncio
import logging
import re
import time

from homeassistant.components import conversation
from homeassistant.components.conversation import (
    ConversationEntityFeature,
    ConversationInput,
    ConversationResult,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers import (
    device_registry as dr,
    entity_registry as er,
    intent,
)
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.util import dt as dt_util, ulid as ulid_util

from .const import (
    CONF_FEEDBACK_LOOP_DEVICES,
    CONF_FOLLOW_UP_DELAY,
    CONF_CONVERSATION_MEMORY,
    CONF_OFFLINE_FALLBACK,
    CONF_LLM_WAIT_FILLER,
    CONF_LLM_WAIT_FILLER_TEXT,
    DEFAULT_LLM_WAIT_FILLER,
    DEFAULT_LLM_WAIT_FILLER_TEXT,
    CONF_SELF_ECHO_FILTER,
    CONVERSATION_CLOSE_PHRASES,
    DEFAULT_FOLLOW_UP_DELAY,
    DEFAULT_CONVERSATION_MEMORY,
    MAX_CONVERSATION_MEMORY,
    DEFAULT_OFFLINE_FALLBACK,
    DEFAULT_SELF_ECHO_FILTER,
    OFFLINE_RETRY_S,
    DOMAIN,
    ECHO_MATCH_THRESHOLD,
    ECHO_MIN_TOKENS,
    FOLLOW_UP_ALWAYS,
    FOLLOW_UP_AUTO,
    ends_with_question,
    follow_up_mode,
)
from .exceptions import BackendUnreachable, OrchestratorError, TurnOverheard
from .i18n import L
from .music_ducking import room_players
from .orchestrator import Orchestrator
from .orchestrator.textproc import _speak_degrees
from .shortcuts.farewell import says_leaving
from .satellite_speech import mic2mp_for, satellite_entity
from .shortcuts import looks_like_command
from .shortcuts.classify import short_talk_candidate, sounds_overheard
from .shortcuts.registry import names_something_here

_LOGGER = logging.getLogger(__name__)


# Collapse runs of non-word chars (punctuation, multiple spaces) into a single
# space so phrase matching survives STT trailing periods, commas, and so on.
# Unicode flag keeps umlauts (ü, ö, ä, ß) inside word characters.
_WORD_BREAK_RE = re.compile(r"\W+", re.UNICODE)

# Self-echo filter window: replies older than this can't be the STT echo
# currently arriving, and at most this many replies are kept per device.
_ECHO_WINDOW_S = 30.0
# A short turn within this long of the last turn on the same satellite
# continues that conversation and is never taken for talk in the room:
# "Just few here." answered the assistant 40 s after its reply (2026-12-04).
_CONTINUES_TURN_S = 120.0
_ECHO_HISTORY = 3

# Tail-echo window. The mic re-arms as TTS playback ends, so the fragment it
# catches is the reply's ENDING — but "when playback ends" depends on how long
# the reply is, and the timestamp we hold is from when it was GENERATED
# (synthesis and playback still have to happen). Allow a fixed slice for
# synthesis + STT finalisation plus the reply's own speaking time, capped so a
# stale reply can never justify dropping a turn. This rule fires below the
# bigram filter's minimum token count, where a fragment carries little
# evidence, so the bound stays as tight as playback physics allow.
_ECHO_TAIL_BASE_S = 5.0
_ECHO_TAIL_MAX_S = _ECHO_WINDOW_S
_TTS_WORDS_PER_S = 2.5
_ECHO_TAIL_TOKENS = 6

# Loop breaker. Garbled tails ("…areas and entities we have connected!" heard
# as "and I choose to be out connected") share too few word pairs with the
# reply for the bigram filter and are too long for the tail rule — no matcher
# can be trusted to catch them, so bound the chain instead. A turn is a chain
# link when it arrives while the previous reply could still have been playing;
# after this many consecutive links, stop offering a follow-up. A real
# dialogue that hits the cap just needs the wake word again.
_MAX_FOLLOW_UP_CHAIN = 4

# Delayed follow-up. A satellite reopens its microphone the moment ITS OWN
# playback ends, which on a TTS-rerouted setup is a second before the room
# goes quiet — nothing in the conversation API can move that. So take the
# job away from it: end the turn (mic stays shut), wait for the speakers to
# actually stop, wait the configured quiet gap, then reopen the microphone
# with assist_satellite.start_conversation (empty message, no preannounce =
# silent listen). Requires the satellite to advertise START_CONVERSATION.
_SATELLITE_START_CONVERSATION_FEATURE = 2
_PLAYBACK_POLL_S = 0.25
_PLAYBACK_WAIT_CAP_S = 90.0
# How long to wait for our reply to START playing before trusting the
# spoken-length estimate instead. TTS routed to a Cast speaker began 5.2 s after
# the reply was generated (2026-09-12); the quiet check ran before that, saw an
# idle room, and the microphone opened half a second into the answer.
_PLAYBACK_START_WAIT_S = 8.0
# Settle time after our reply stops playing, before the user's quiet gap. The
# follow-up used to reuse the echo rule's 6 s grace here, which added 6 s of
# silence nobody could configure: answer end -> reopen measured 8.1-8.2 s with a
# 2 s gap (2026-09-12). The grace still applies where it belongs — classifying a
# turn that ARRIVES shortly after playback — but the reopen only needs a short
# settle; anything longer is the "Quiet gap before listening again" setting.
# A 1 s settle still left the microphone shut for 2.45 s after the question
# ended, with a 0.5 s gap (2026-11-03): "How long?" was answered with "one minute"
# and only "1." arrived. Nothing sounds when the microphone opens, so people answer
# at once, and every part of this wait can cost them their first words.
_REOPEN_SETTLE_S = 0.3
# A delayed follow-up arrives as a NEW HA conversation, so the history key is
# remapped back to the conversation it continues for this long.
_FOLLOW_UP_CONTINUITY_S = 120.0


# Playback-overlap echo. Satellites that mirror their TTS to other speakers
# re-arm the mic when their OWN playback ends — about a second before the
# room actually goes quiet — so the first thing recorded is the tail of the
# reply. Recorded on this install: satellite listening at 15:25:21, external
# speakers idle at 15:25:22, voice detected at 15:25:22, and "…like Trumbull
# County!" reached the agent as "tremble down". No text matcher can catch
# that — STT invented both words — but HA's own state says the microphone
# was open while a speaker was still playing.
# Grace covers capture + VAD silence + STT latency between the speaker going
# quiet and the turn reaching us. Measured on the three recorded echoes:
# 2.9s, 3.1s and 3.9s.
_PLAYBACK_ECHO_GRACE_S = 6.0
_PLAYBACK_START_SLACK_S = 1.0
_PLAYBACK_IDLE_STATES = frozenset({"idle", "paused", "standby", "off", "unavailable"})


def _match_close_phrase(text: str | None) -> str | None:
    """Return the matched close phrase, or None.

    Matches a phrase if it appears as a word-bounded fragment in the STT
    text. Punctuation is normalised to whitespace before matching so that
    "Thanks Jarvis." and "thanks, Jarvis" both still match "thanks jarvis".
    Avoids spurious matches like "stop" inside "stopwatch".
    """
    if not text:
        return None
    normalized = f" {_WORD_BREAK_RE.sub(' ', text.lower()).strip()} "
    for phrase in CONVERSATION_CLOSE_PHRASES:
        norm_phrase = f" {_WORD_BREAK_RE.sub(' ', phrase.lower()).strip()} "
        if norm_phrase in normalized:
            return phrase
    return None


# STT writes numbers its own way: the reply "September 12, 2026" came back as
# "September 12th, 2026". "12" vs "12th" breaks BOTH word pairs that touch it,
# which on a six-word reply drops the bigram overlap from 5/5 to 3/5 — under
# ECHO_MATCH_THRESHOLD, so the echo ran as a fresh command (measured
# 2026-09-12). Reduce ordinal spellings to the bare number on both sides.
# German/Polish "12." already splits on the dot.
_ORDINAL_RE = re.compile(r"^(\d+)(?:st|nd|rd|th|er|re|e|ème|eme|º|ª)$")


def _echo_tokens(text: str) -> list[str]:
    """Lowercase word tokens for echo comparison (Unicode-aware).

    Ordinal suffixes on numbers are dropped ("12th" -> "12", "1er" -> "1") so
    an STT rendering of a number still matches the reply it echoes.
    """
    return [
        _ORDINAL_RE.sub(r"\1", tok)
        for tok in _WORD_BREAK_RE.sub(" ", (text or "").lower()).split()
    ]


def _is_self_echo(stt_text: str, recent_replies: list[str]) -> bool:
    """True when the STT input looks like the agent's own TTS fed back.

    A satellite whose reply audio plays through a separate speaker re-hears
    it and STT transcribes it as a fresh turn. We can't cancel that acoustic
    echo, but the agent knows what it just said — so we compare. The turn
    is echo when ECHO_MATCH_THRESHOLD of its word BIGRAMS appear in a
    recent reply. Order matters: an echo replays the reply's sequence,
    while a real command reusing the same vocabulary reorders it ("turn
    the living room light on" right after "The living room light is on"
    shares the words but not the adjacencies) — unordered overlap
    swallowed exactly those commands. STT is imperfect, so this is fuzzy
    containment, not equality. Short turns are never filtered
    (ECHO_MIN_TOKENS) so real follow-ups like "yes", "turn it off"
    always pass.
    """
    tokens = _echo_tokens(stt_text)
    if len(tokens) < ECHO_MIN_TOKENS:
        return False
    turn_bigrams = set(zip(tokens, tokens[1:]))
    if not turn_bigrams:
        return False
    for reply in recent_replies:
        r_tokens = _echo_tokens(reply)
        if len(r_tokens) < 2:
            continue
        reply_bigrams = set(zip(r_tokens, r_tokens[1:]))
        overlap = len(turn_bigrams & reply_bigrams) / len(turn_bigrams)
        if overlap >= ECHO_MATCH_THRESHOLD:
            return True
    return False


def _room_media_player_states(
    hass: HomeAssistant, device_id: str, include_caller: bool
) -> list:
    """States of the media players in the calling device's area.

    ``include_caller`` adds the caller's own players. The echo rule leaves
    them out (the satellite's player also plays the wake-word chime); the
    follow-up reopen wants them in, because a reply played on the satellite
    itself is still our reply. Raises on registry trouble — callers catch.
    """
    dev_reg = dr.async_get(hass)
    ent_reg = er.async_get(hass)
    dev = dev_reg.async_get(device_id)
    area_id = dev.area_id if dev else None
    if not area_id:
        for entry in er.async_entries_for_device(ent_reg, device_id):
            if entry.area_id:
                area_id = entry.area_id
                break
    if not area_id:
        return []
    states = []
    for eid, entry in ent_reg.entities.items():
        if not eid.startswith("media_player."):
            continue
        if entry.device_id == device_id:
            if not include_caller:
                continue
        else:
            entry_area = entry.area_id
            if not entry_area and entry.device_id:
                other = dev_reg.async_get(entry.device_id)
                entry_area = other.area_id if other else None
            if entry_area != area_id:
                continue
        state = hass.states.get(eid)
        if state is not None:
            states.append(state)
    return states


def _reply_playback_started(
    hass: HomeAssistant, device_id: str | None, reply_age: float
) -> bool:
    """True once our reply has begun playing somewhere in the caller's room.

    ``reply_age`` is seconds since the reply was generated. A player counts
    when it is playing and STARTED after the reply (so a TV already running
    does not), or when it changed to idle after the reply (it played our
    reply and has already finished). The caller's own players count here: a
    satellite that speaks the reply itself has started it too.
    """
    if not device_id or hass is None:
        return False
    try:
        now = dt_util.utcnow()
        for state in _room_media_player_states(hass, device_id, include_caller=True):
            since_change = (now - state.last_changed).total_seconds()
            if state.state == "playing" and since_change <= reply_age + _PLAYBACK_START_SLACK_S:
                return True
            if state.state in _PLAYBACK_IDLE_STATES and since_change <= reply_age:
                return True
    except Exception:  # noqa: BLE001 — never let this block the follow-up
        _LOGGER.debug("reply playback start check failed", exc_info=True)
    return False


def _routed_speaker(hass: HomeAssistant, satellite: str) -> str | None:
    """The speaker Mic to MediaPlayer plays this satellite's replies on, if any."""
    try:
        return getattr(mic2mp_for(hass, satellite), "media_player_entity_id", None)
    except Exception:  # noqa: BLE001 — never let this block the follow-up
        _LOGGER.debug("routed speaker lookup failed", exc_info=True)
        return None


def _routed_speaker_started(
    hass: HomeAssistant, speaker: str | None, reply_age: float
) -> bool:
    """False while the speaker that carries the reply has not begun it.

    The satellite's own player can finish before that speaker starts. Measured
    2026-11-08: the satellite was idle at 39.30 and the speaker played from 39.94
    to 41.90. That gap read as a quiet room, the microphone opened at 40.65 and
    recorded the end of the question as part of the answer. A speaker already
    playing counts as started: it is the reply, or music that would hide it.
    """
    if not speaker:
        return True
    state = hass.states.get(speaker)
    if state is None or state.state not in _PLAYBACK_IDLE_STATES:
        return True
    return (dt_util.utcnow() - state.last_changed).total_seconds() <= reply_age


def _reply_audio_active(
    hass: HomeAssistant, device_id: str | None, reply_age: float
) -> bool:
    """True while our reply still plays in the caller's room, or stopped less
    than _REOPEN_SETTLE_S ago.

    Used by the delayed follow-up to decide when the room is quiet. Unlike
    _speaker_was_playing() (the echo rule, 6 s grace, caller excluded), this
    counts the caller's own player and settles for only _REOPEN_SETTLE_S, so the
    configured quiet gap is the only other wait. Playback that started before
    the reply (a TV) never counts.
    """
    if not device_id or hass is None:
        return False
    try:
        now = dt_util.utcnow()
        for state in _room_media_player_states(hass, device_id, include_caller=True):
            since_change = (now - state.last_changed).total_seconds()
            if state.state == "playing" and since_change <= reply_age + _PLAYBACK_START_SLACK_S:
                return True
            if state.state in _PLAYBACK_IDLE_STATES and since_change <= min(_REOPEN_SETTLE_S, reply_age):
                return True
    except Exception:  # noqa: BLE001 — never let this block the follow-up
        _LOGGER.debug("reply audio check failed", exc_info=True)
    return False


def _speaker_was_playing(
    hass: HomeAssistant, device_id: str | None, reply_age: float
) -> bool:
    """True when a speaker in the caller's room was playing OUR reply.

    Only speakers OTHER than the calling device count: the satellite's own
    player is the one whose end re-arms the mic, and it also plays the
    wake-word chime, so including it would flag ordinary first turns.

    A player that is still playing only counts when it STARTED after we
    produced the reply (``reply_age`` seconds ago). Otherwise the living-room
    TV, or an hour-old music queue, would satisfy this for every follow-up in
    the room.
    """
    if not device_id or hass is None:
        return False
    try:
        now = dt_util.utcnow()
        for state in _room_media_player_states(hass, device_id, include_caller=False):
            since_change = (now - state.last_changed).total_seconds()
            if state.state == "playing":
                # Started after our reply → it is our TTS, not the TV.
                if since_change <= reply_age + _PLAYBACK_START_SLACK_S:
                    return True
                continue
            if (
                state.state in _PLAYBACK_IDLE_STATES
                and since_change <= _PLAYBACK_ECHO_GRACE_S
            ):
                return True
    except Exception:  # noqa: BLE001 — never let this block a real turn
        _LOGGER.debug("playback-overlap check failed", exc_info=True)
    return False


def _ordered_overlap(needle: list[str], hay: list[str]) -> int:
    """Length of the longest common subsequence (order-preserving) of tokens."""
    if not needle or not hay:
        return 0
    prev = [0] * (len(hay) + 1)
    for tok in needle:
        row = [0]
        for j, other in enumerate(hay):
            row.append(prev[j] + 1 if tok == other else max(prev[j + 1], row[j]))
        prev = row
    return prev[-1]


def _tail_echo_deadline(reply_tokens: int) -> float:
    """How long after generation a reply's tail can still be re-heard."""
    return min(
        _ECHO_TAIL_BASE_S + reply_tokens / _TTS_WORDS_PER_S, _ECHO_TAIL_MAX_S
    )


def _is_tail_echo(stt_text: str, recent_replies: list[tuple[float, str]]) -> bool:
    """True when a SHORT turn is the tail of a reply that just finished.

    The follow-up feedback loop nobody could kill: 'Listen for follow-up'
    re-arms the mic exactly as TTS playback ends, so it catches the last
    words of what was just spoken ("…all the lights in your home now!" →
    "home now"). Those fragments sit BELOW ECHO_MIN_TOKENS, so the bigram
    filter deliberately ignores them — they were run as fresh commands,
    answered, spoken, and the new reply's tail started the next round.

    ``recent_replies`` is [(age in seconds, reply text)]. Only the reply's
    last few words count, only while that reply could still be playing (or
    have just finished), and the fragment's words must appear IN ORDER (one
    may be lost to STT once the fragment is 3+ words). A single word is echo
    only when it is the reply's very last word, so one-word commands
    ("stop", "louder") still get through unless they are literally what was
    just said.
    """
    tokens = _echo_tokens(stt_text)
    if not tokens or len(tokens) >= ECHO_MIN_TOKENS:
        return False  # long turns are the bigram filter's job
    for age, reply in recent_replies:
        r_tokens = _echo_tokens(reply)
        if not r_tokens:
            continue
        if age > _tail_echo_deadline(len(r_tokens)):
            continue
        tail = r_tokens[-max(_ECHO_TAIL_TOKENS, 2 * len(tokens)):]
        if len(tokens) == 1:
            if tokens[0] == tail[-1]:
                return True
            continue
        needed = len(tokens) - (1 if len(tokens) >= 3 else 0)
        if _ordered_overlap(tokens, tail) >= needed:
            return True
    return False


def _echo_candidates(recent_replies: list[tuple[float, str]]) -> list[str]:
    """The replies a long turn may be an echo of.

    The newest reply counts for the whole echo window: reverb and a reply
    heard in several fragments arrive late. An older reply was followed by
    another one, so it has finished playing; it counts only while it could
    still be heard. Otherwise a user who repeats the agent's own question
    back ("What would you like me to add to the shopping list?" → "Add to
    the shopping list: butter") gets dropped as an echo of it (2026-10-27).
    """
    if not recent_replies:
        return []
    *older, (_age, newest) = recent_replies
    return [
        reply for age, reply in older
        if age <= _tail_echo_deadline(len(_echo_tokens(reply)))
    ] + [newest]


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up the AI Plugin conversation entity from a config entry."""
    entity = AIPluginConversationEntity(hass, config_entry)
    # Voice enrollment started from the settings screen reuses the entity's
    # delayed microphone reopen after speaking the first question.
    hass.data.get(DOMAIN, {}).get(config_entry.entry_id, {})["conversation_entity"] = entity
    async_add_entities([entity])


# HA's streaming TTS starts speaking once this many characters have arrived.
_FILLER_STREAM_THRESHOLD = 61


def _wait_filler(text: object) -> str:
    """The configured waiting message, ready for the TTS stream.

    Padded to the streaming threshold so it plays at once, and ended with a
    blank line so Piper treats it as its own sentence before the answer.
    """
    phrase = text.strip() if isinstance(text, str) else ""
    phrase = " ".join(phrase.split()) or DEFAULT_LLM_WAIT_FILLER_TEXT
    return (phrase + " ").ljust(_FILLER_STREAM_THRESHOLD) + "\n\n"


class AIPluginConversationEntity(conversation.ConversationEntity):
    """Conversation entity that routes HA Assist through AI Plugin."""

    _attr_has_entity_name = True
    _attr_name = None
    _attr_supported_languages = "*"
    _attr_supported_features = ConversationEntityFeature.CONTROL
    # The assist pipeline only taps chat-log deltas (early TTS) when the
    # agent declares streaming support.
    _attr_supports_streaming = True

    @property
    def supported_languages(self) -> list[str] | str:
        return "*"

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self.hass = hass
        self._entry = entry
        self._orchestrator = Orchestrator(hass, entry)
        self._attr_unique_id = entry.entry_id
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=entry.title,
        )
        # Per-device recent replies for the self-echo filter:
        # device_id -> list of (monotonic_ts, reply_text). Only replies
        # from the last _ECHO_WINDOW_S can be echo, so the list stays tiny.
        self._recent_replies: dict[str, list[tuple[float, str]]] = {}
        # Loop breaker state: device_id -> consecutive follow-up chain length.
        self._chain_turns: dict[str, int] = {}
        # Delayed follow-up: pending reopen task and the conversation it
        # continues, per device.
        self._follow_up_tasks: dict[str, asyncio.Task] = {}
        self._follow_up_convs: dict[str, tuple[float, str]] = {}

    def _echo_store(self) -> dict[str, list[tuple[float, str]]]:
        store = getattr(self, "_recent_replies", None)
        if store is None:
            store = {}
            self._recent_replies = store
        return store

    def _turn_was_just_now(self, device_id: str | None) -> bool:
        """True when a turn on this device ended in the last _CONTINUES_TURN_S."""
        last = (getattr(self, "_last_turn_at", None) or {}).get(device_id or "")
        return last is not None and time.monotonic() - last < _CONTINUES_TURN_S

    def _note_turn(self, device_id: str | None) -> None:
        if device_id:
            self.__dict__.setdefault("_last_turn_at", {})[device_id] = time.monotonic()

    def _remember_reply(self, device_id: str | None, reply: str) -> None:
        if not device_id or not reply.strip():
            return
        store = self._echo_store()
        now = time.monotonic()
        history = [
            (ts, txt)
            for ts, txt in store.get(device_id, [])
            if now - ts < _ECHO_WINDOW_S
        ]
        history.append((now, reply))
        store[device_id] = history[-_ECHO_HISTORY:]

    def _recent_replies_for(self, device_id: str | None) -> list[str]:
        if not device_id:
            return []
        return [txt for _age, txt in self._recent_replies_with_age(device_id)]

    def _recent_replies_with_age(
        self, device_id: str | None
    ) -> list[tuple[float, str]]:
        """[(age in seconds, reply)] for the tail-echo check's own deadline."""
        if not device_id:
            return []
        now = time.monotonic()
        return [
            (now - ts, txt)
            for ts, txt in self._echo_store().get(device_id, [])
            if now - ts < _ECHO_WINDOW_S
        ]

    def _count_chain_turn(self, device_id: str | None) -> int:
        """Length of the follow-up chain this turn belongs to, itself included.

        A turn continues the chain when the previous reply could still have
        been playing as it arrived — the only window in which a TTS echo can
        exist. Anything later is a fresh interaction and resets the count, so
        only a genuine chain (a feedback loop, or a very fast dialogue) ever
        reaches the cap. Measuring against playback rather than a flat gap
        matters: the chatty replies that feed these loops take 20-30s to
        speak, so every link looked "slow" by wall clock.
        """
        if not device_id:
            return 1
        store = getattr(self, "_chain_turns", None)
        if store is None:
            store = {}
            self._chain_turns = store
        count = store.get(device_id, 0) + 1 if self._is_chain_link(device_id) else 1
        store[device_id] = count
        return count

    def _last_reply_age(self, device_id: str | None) -> float | None:
        """Age of our most recent reply on this device, if it could still play."""
        recent = self._recent_replies_with_age(device_id)
        if not recent:
            return None
        age, reply = recent[-1]
        if age > _tail_echo_deadline(len(_echo_tokens(reply))):
            return None
        return age

    def _is_chain_link(self, device_id: str | None) -> bool:
        """True when our previous reply could still have been playing."""
        return self._last_reply_age(device_id) is not None

    def _reset_chain_turns(self, device_id: str | None) -> None:
        store = getattr(self, "_chain_turns", None)
        if store and device_id:
            store.pop(device_id, None)

    def _enrollment_active(self, device_id: str | None) -> bool:
        voice_id = getattr(self._orchestrator, "_voice_id", None)
        return voice_id is not None and voice_id.enrollment_active(device_id) is True

    def _satellite_for_device(self, device_id: str | None) -> str | None:
        """assist_satellite entity of the calling device, if it can be reopened."""
        hass = getattr(self, "hass", None)
        if not device_id or hass is None:
            return None
        try:
            for entry in er.async_entries_for_device(er.async_get(hass), device_id):
                if not entry.entity_id.startswith("assist_satellite."):
                    continue
                state = hass.states.get(entry.entity_id)
                features = (
                    state.attributes.get("supported_features", 0) if state else 0
                )
                if features & _SATELLITE_START_CONVERSATION_FEATURE:
                    return entry.entity_id
        except Exception:  # noqa: BLE001
            _LOGGER.debug("satellite lookup failed", exc_info=True)
        return None

    async def _reopen_after_quiet(
        self, device_id: str, satellite: str, reply: str, delay: float
    ) -> None:
        """Wait for our own TTS to finish, pause, then reopen the microphone."""
        hass = self.hass
        try:
            # Playback has not even started yet when we get here; hold until
            # the estimated end AND until every speaker in the room is quiet,
            # so a slow external speaker can't be cut short.
            spoken_for = len(_echo_tokens(reply)) / _TTS_WORDS_PER_S
            elapsed = 0.0
            # Phase 1: wait for the reply to actually START. TTS mirrored to
            # another speaker can begin seconds after generation; checking
            # "is anything playing?" before then sees a quiet room and opens
            # the microphone into the answer. Bounded, so a reply we never see
            # play (no media_player for the audio) falls back to the estimate.
            started = False
            speaker = _routed_speaker(hass, satellite)
            while elapsed < _PLAYBACK_START_WAIT_S:
                if _reply_playback_started(
                    hass, device_id, elapsed
                ) and _routed_speaker_started(hass, speaker, elapsed):
                    started = True
                    break
                await asyncio.sleep(_PLAYBACK_POLL_S)
                elapsed += _PLAYBACK_POLL_S
            if not started:
                _LOGGER.debug(
                    "AI Plugin: no playback of the reply seen within %.0fs on %s "
                    "— using the spoken-length estimate",
                    _PLAYBACK_START_WAIT_S, satellite,
                )
            # Phase 2: hold until the room is quiet. The spoken-length estimate
            # is only a floor when we never saw the reply play: it counts from
            # generation at 2.5 words/s + 1 s, and real TTS is faster, so as a
            # floor on OBSERVED playback it added 1-3 s of silence after the
            # answer had already ended (measured 4.0-4.6 s with a 2 s gap).
            if not started:
                estimated_end = min(spoken_for + 1.0, _PLAYBACK_WAIT_CAP_S)
                if elapsed < estimated_end:
                    await asyncio.sleep(estimated_end - elapsed)
                    elapsed = estimated_end
            quiet = False
            while elapsed < _PLAYBACK_WAIT_CAP_S:
                # `elapsed` is the age of our reply, so only playback that
                # started with it holds the microphone shut — a TV that was
                # already running must not stall the follow-up forever. Once
                # it stops, only a 1 s settle; the rest is the user's gap.
                if not _reply_audio_active(hass, device_id, elapsed):
                    quiet = True
                    break
                await asyncio.sleep(_PLAYBACK_POLL_S)
                elapsed += _PLAYBACK_POLL_S
            await asyncio.sleep(delay)

            state = hass.states.get(satellite)
            if state is not None and state.state != "idle":
                _LOGGER.debug(
                    "AI Plugin: %s is %s — not reopening the microphone",
                    satellite, state.state,
                )
                return
            _LOGGER.info(
                "AI Plugin: reopening %s for a follow-up (%.1fs after the room "
                "went quiet)", satellite, delay,
            )
            if quiet:
                self._reopened_store()[device_id] = time.monotonic()
            await hass.services.async_call(
                "assist_satellite",
                "start_conversation",
                {
                    "entity_id": satellite,
                    "start_message": "",
                    "preannounce": False,
                },
                blocking=False,
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            _LOGGER.warning(
                "AI Plugin: could not reopen %s for a follow-up", satellite,
                exc_info=True,
            )

    def _schedule_follow_up(
        self, device_id: str, satellite: str, reply: str, delay: float,
        conversation_id: str,
    ) -> None:
        """Replace the satellite's own re-arm with our delayed one."""
        self._cancel_follow_up(device_id)
        task = self.hass.async_create_task(
            self._reopen_after_quiet(device_id, satellite, reply, delay)
        )
        self._follow_up_store()[device_id] = task
        self._follow_up_conv_store()[device_id] = (time.monotonic(), conversation_id)

    def _follow_up_store(self) -> dict[str, asyncio.Task]:
        store = getattr(self, "_follow_up_tasks", None)
        if store is None:
            store = {}
            self._follow_up_tasks = store
        return store

    def _reopened_store(self) -> dict[str, float]:
        """When we last reopened each device's microphone into a quiet room."""
        store = getattr(self, "_reopened_at", None)
        if store is None:
            store = {}
            self._reopened_at = store
        return store

    def _follow_up_conv_store(self) -> dict[str, tuple[float, str]]:
        store = getattr(self, "_follow_up_convs", None)
        if store is None:
            store = {}
            self._follow_up_convs = store
        return store

    def _cancel_follow_up(self, device_id: str | None) -> None:
        task = self._follow_up_store().pop(device_id, None) if device_id else None
        if task is not None and not task.done():
            task.cancel()

    def _satellite_history_id(
        self,
        device_id: str | None,
        conversation_id: str,
        language: str | None = None,
    ) -> str:
        """Keep a satellite's conversation between turns: 15 minutes, or what
        the "Remember a satellite's conversation" option says.

        HA mints a new conversation after a few minutes of quiet, which took
        "and the bedroom?" away from what it followed. Only for satellites: an
        Assist panel that is reopened starts over on purpose.

        A change of pipeline language starts over too. The model only sees the
        text, so after German turns it kept answering an English pipeline in
        German, spoken by the English voice, and the user's natural German
        answer then reached English speech-to-text: "Eine Minute" became "I live
        in Utah" (2026-11-03). HA can reuse its conversation id across the
        switch, so the new history needs an id of its own.
        """
        if not self._orchestrator.is_voice_device(device_id):
            return conversation_id
        store = self.__dict__.setdefault("_satellite_conversations", {})
        now = time.monotonic()
        lang = (language or "en").split("-")[0].lower()
        last = store.get(device_id)
        if last is None or now - last[0] > self._conversation_memory_s():
            history_id = conversation_id
        elif last[2] == lang:
            history_id = last[1]
        else:
            history_id = f"{conversation_id}:{lang}"
        store[device_id] = (now, history_id, lang)
        return history_id

    def _conversation_memory_s(self) -> float:
        """The option in seconds; 0 leaves it to Home Assistant's own conversation."""
        try:
            minutes = float(
                self._entry.options.get(CONF_CONVERSATION_MEMORY, DEFAULT_CONVERSATION_MEMORY)
            )
        except (TypeError, ValueError):
            minutes = DEFAULT_CONVERSATION_MEMORY
        return max(0.0, min(minutes, MAX_CONVERSATION_MEMORY)) * 60.0

    def _continued_conversation_id(
        self, device_id: str | None, conversation_id: str
    ) -> str:
        """Map a delayed follow-up back onto the conversation it continues.

        Reopening the microphone starts a fresh HA conversation, so without
        this the follow-up would lose every turn of context — "and in the
        bedroom?" would arrive with nothing to attach to.
        """
        if not device_id:
            return conversation_id
        pending = self._follow_up_conv_store().get(device_id)
        if not pending:
            return conversation_id
        started, prior = pending
        if time.monotonic() - started > _FOLLOW_UP_CONTINUITY_S:
            self._follow_up_conv_store().pop(device_id, None)
            return conversation_id
        if prior != conversation_id:
            _LOGGER.debug(
                "AI Plugin: delayed follow-up continues conversation %s", prior
            )
        return prior

    async def _is_music_false_wake(
        self, user_input: ConversationInput, user_id: str | None
    ) -> bool:
        """True when music, not a person, woke the satellite and got transcribed.

        A reply here stops the music to answer nobody (2026-11-01: "Nothing."
        from 9.7 s of music). The voice alone cannot decide it: a stranger
        scores as low as music does, so a guest's question over music has to
        survive, and it does because it is several words in a few seconds.
        All of it has to hold: almost no words for the audio, not a command or
        an answer, music playing in the room, and a voice measured as nobody
        known. Without voice recognition there is no audio to measure, so
        nothing is ever dropped here.
        """
        voice_id = getattr(self._orchestrator, "_voice_id", None)
        text = user_input.text or ""
        device_id = user_input.device_id
        if (
            voice_id is None
            or voice_id.too_few_words_for_the_audio(text, device_id, user_id) is not True
        ):
            return False
        lang = (user_input.language or "en").split("-")[0].lower()
        if looks_like_command(text, lang):
            return False
        satellite = satellite_entity(self.hass, device_id)
        if satellite is None or not room_players(self.hass, satellite):
            return False
        return await voice_id.async_voice_is_unknown(text, device_id)

    def _is_playback_overlap_echo(self, user_input: ConversationInput) -> bool:
        """True when a short, meaningless turn was recorded over our own TTS.

        Last line of defence, for tails the text matchers cannot see: STT
        substitutes words wholesale ("Trumbull County" → "tremble down"), so
        there is nothing left to compare. Four conditions have to hold at
        once — the turn is one to three words, our own reply could still have
        been playing, a speaker in the room was playing (or had just
        stopped), and the words are not something the user could plausibly
        have said. A recognisable command or a bare "yes" is never dropped
        here, however the timing looks, and neither is a turn recorded on a
        microphone we reopened once the room was quiet.
        """
        text = user_input.text or ""
        tokens = _echo_tokens(text)
        if not tokens or len(tokens) >= ECHO_MIN_TOKENS:
            return False
        reply_age = self._last_reply_age(user_input.device_id)
        if reply_age is None:
            return False
        reopened = self._reopened_store().get(user_input.device_id)
        if reopened is not None and time.monotonic() - reopened < reply_age:
            # We opened this microphone ourselves, after every speaker in the
            # room had gone quiet following our latest reply, so nothing it
            # recorded can be that reply. The 6 s grace below still counted
            # the speaker's stop: "Maybe the festival?", said 3.8 s after the
            # reopen, was dropped and the conversation lost (2026-10-28).
            return False
        lang = (user_input.language or "en").split("-")[0].lower()
        if looks_like_command(text, lang):
            return False
        if not _speaker_was_playing(
            getattr(self, "hass", None), user_input.device_id, reply_age
        ):
            return False
        _LOGGER.info(
            "AI Plugin: %r arrived while a speaker in the room was still "
            "playing and means nothing on its own — treating as TTS echo",
            text[:60],
        )
        return True

    # Until this monotonic time, turns go straight to Home Assistant Assist.
    _backend_down_until: float = 0.0

    def _activity(self):
        """The entry's activity log for the sidebar panel, if set up."""
        hass = getattr(self, "hass", None)
        entry = getattr(self, "_entry", None)
        if hass is None or entry is None:
            return None
        data = (getattr(hass, "data", None) or {}).get(DOMAIN, {})
        data = data.get(entry.entry_id) if isinstance(data, dict) else None
        return data.get("activity") if isinstance(data, dict) else None

    def _log_activity(
        self,
        user_input,
        reply: str,
        started: float,
        kind: str,
        error: str | None,
        conversation_id: str | None = None,
    ) -> None:
        """Note the turn for the panel; never lets the turn fail on it."""
        activity = self._activity()
        if activity is None:
            return
        try:
            last = getattr(self._orchestrator, "last_turn", None) or {}
            if kind != "answered":
                last = {}
            activity.record(
                text=user_input.text,
                reply=reply,
                seconds=time.monotonic() - started,
                device=user_input.device_id,
                kind=kind,
                tools=list(last.get("tools") or []),
                safeguards=list(last.get("safeguards") or []),
                error=error,
                conversation_id=conversation_id,
            )
        except Exception:  # noqa: BLE001
            _LOGGER.debug("AI Plugin: activity log failed", exc_info=True)

    def _offline_fallback_on(self) -> bool:
        return bool(self._entry.options.get(CONF_OFFLINE_FALLBACK, DEFAULT_OFFLINE_FALLBACK))

    async def _ask_home_assistant(
        self, user_input: ConversationInput, conversation_id: str
    ) -> ConversationResult | None:
        """The turn answered by Home Assistant's built-in Assist agent, or None.

        Used while the model server is unreachable, so lights, timers and
        other built-in intents still work by voice."""
        _LOGGER.warning(
            "AI Plugin: model server unreachable, Home Assistant Assist answers %r",
            user_input.text[:80],
        )
        try:
            result = await conversation.async_converse(
                hass=self.hass,
                text=user_input.text,
                conversation_id=None,
                context=user_input.context,
                language=user_input.language,
                agent_id=getattr(conversation, "HOME_ASSISTANT_AGENT", "conversation.home_assistant"),
                device_id=user_input.device_id,
                satellite_id=getattr(user_input, "satellite_id", None),
            )
        except Exception:  # noqa: BLE001 — the plugin's own error reply follows
            _LOGGER.warning("AI Plugin: Home Assistant Assist fallback failed", exc_info=True)
            return None
        speech = (result.response.speech or {}).get("plain", {}).get("speech", "")
        if speech:
            self._remember_reply(user_input.device_id, speech)
        return ConversationResult(
            response=result.response,
            conversation_id=conversation_id,
            continue_conversation=False,
        )

    async def _async_handle_message(
        self, user_input: ConversationInput, chat_log
    ) -> ConversationResult:
        """Process a user message from HA Assist and return a reply.

        Called by the base ConversationEntity.async_process inside HA's
        chat-session context. Streaming: orchestrator deltas flow through a
        queue into chat_log.async_add_delta_content_stream so the voice
        pipeline can start TTS before generation finishes. The consumer
        task starts lazily on the first delta — turns that never stream
        (shortcuts, suppressed actuations) add no empty chat-log entry.
        """
        user_id: str | None = (
            getattr(user_input.context, "user_id", None) if user_input.context else None
        )
        # Honour HA's session conversation_id so history resets when the
        # Assist panel is reopened or a new session begins. Long-term memory
        # lives in the remember/recall tool, not in conversation history.
        started = time.monotonic()
        error_text: str | None = None
        conversation_id = (
            getattr(chat_log, "conversation_id", None)
            or user_input.conversation_id
            or ulid_util.ulid_now()
        )
        # A turn arrived, so any microphone reopen we still had pending for
        # this device is moot — the user (or an echo) got there first.
        self._cancel_follow_up(user_input.device_id)
        # A delayed follow-up arrives as a brand-new HA conversation; keep
        # writing history under the conversation it continues.
        history_id = self._satellite_history_id(
            user_input.device_id,
            self._continued_conversation_id(user_input.device_id, conversation_id),
            user_input.language,
        )
        _LOGGER.info(
            "AI Plugin: conv_id=%s user_id=%s input=%r",
            history_id, user_id, user_input.text[:80],
        )

        # Self-echo filter: if this "user" turn is really the satellite's
        # own TTS fed back through a separate speaker, drop it — do NOT run
        # it as a command, and speak nothing. We keep the session open
        # (normal follow-up rules below): the dropped turn produces no new
        # audio, so the loop dies on its own while a real follow-up still
        # lands. Recent replies are NOT cleared, so reverb/multi-fragment
        # echoes of the same reply are caught too.
        echo_filter = self._entry.options.get(
            CONF_SELF_ECHO_FILTER, DEFAULT_SELF_ECHO_FILTER
        )
        is_echo = echo_filter and (
            _is_self_echo(
                user_input.text,
                _echo_candidates(
                    self._recent_replies_with_age(user_input.device_id)
                ),
            )
            or _is_tail_echo(
                user_input.text,
                self._recent_replies_with_age(user_input.device_id),
            )
            # During voice enrollment people answer the moment the question
            # ends, while the speaker may still report playing: the
            # playback-overlap guess dropped a real answer there (2026-10-24).
            # The text-match checks above still catch genuine echoes.
            or (
                not self._enrollment_active(user_input.device_id)
                and self._is_playback_overlap_echo(user_input)
            )
        )
        if is_echo:
            _LOGGER.info(
                "AI Plugin: dropped self-echo turn on device %s: %r",
                user_input.device_id, user_input.text[:80],
            )
        # Not behind the echo filter: music waking a satellite has nothing to
        # do with a reply being heard again, so turning that off must not bring
        # this back. Voice recognition is what it depends on.
        elif (
            not self._enrollment_active(user_input.device_id)
            and await self._is_music_false_wake(user_input, user_id)
        ):
            _LOGGER.info(
                "AI Plugin: ignored a false wake from music on device %s: %r",
                user_input.device_id, user_input.text[:80],
            )
            is_echo = True
        # Talk in the room after a false wake: the TV or people talking to
        # each other. Only spoken turns: what is typed is meant.
        elif (
            user_input.device_id
            and not self._enrollment_active(user_input.device_id)
            and sounds_overheard(
                user_input.text or "",
                (user_input.language or "en").split("-")[0].lower(),
            )
        ):
            _LOGGER.info(
                "AI Plugin: ignored overheard talk after a false wake on device "
                "%s: %r",
                user_input.device_id, user_input.text[:80],
            )
            is_echo = True
        # A short turn can be talk in the room too ("Little white flowers on
        # it." after a false wake, 2026-12-05), but a few words cannot be told
        # from a short request by their shape. Such a turn is only a suspect:
        # on a satellite, with no turn there in the last two minutes (an answer
        # to the assistant is never talk in the room), naming nothing in the
        # home. It is dropped only if the model then calls no tool for it.
        overheard_suspect = bool(
            not is_echo
            and user_input.device_id
            and self._orchestrator.is_voice_device(user_input.device_id)
            and not self._enrollment_active(user_input.device_id)
            and not self._turn_was_just_now(user_input.device_id)
            and short_talk_candidate(
                user_input.text or "",
                (user_input.language or "en").split("-")[0].lower(),
            )
            and getattr(self, "hass", None) is not None
            and not names_something_here(self.hass, user_input.text or "")
        )
        chain_len = self._count_chain_turn(user_input.device_id)

        queue: asyncio.Queue[str | None] = asyncio.Queue()
        consumer: asyncio.Task | None = None
        agent_id = getattr(self, "entity_id", None) or DOMAIN

        async def _deltas():
            yield {"role": "assistant"}
            while (item := await queue.get()) is not None:
                yield {"content": item}

        async def _consume() -> None:
            try:
                async for _ in chat_log.async_add_delta_content_stream(
                    agent_id, _deltas()
                ):
                    pass
            except Exception:  # noqa: BLE001
                _LOGGER.debug("AI Plugin: chat-log delta stream failed", exc_info=True)

        # A satellite says "22°", not "22°C": some TTS engines spell the
        # scale out ("seventy-eight degrees eff"). History keeps the scale.
        on_satellite = self._orchestrator.is_voice_device(user_input.device_id)

        def _spoken(text: str) -> str:
            return _speak_degrees(text) if on_satellite else text

        def _on_delta(text: str) -> None:
            nonlocal consumer, final_streamed
            final_streamed = True
            queue.put_nowait(_spoken(text))
            if consumer is None:
                consumer = asyncio.get_running_loop().create_task(_consume())

        # A suspect's reply must not start playing before it is known
        # whether it is said at all.
        stream_capable = (
            hasattr(chat_log, "async_add_delta_content_stream") and not overheard_suspect
        )

        async def _sentence_trigger() -> str | None:
            # An automation with a sentence trigger ("I'm leaving") is the
            # user's own answer to those words. Home Assistant runs them only
            # for its own agent, so they are run here.
            handle = getattr(conversation, "async_handle_sentence_triggers", None)
            if handle is None:
                return None
            try:
                return await handle(self.hass, user_input, chat_log)
            except Exception:  # noqa: BLE001 — the turn goes on without it
                _LOGGER.warning("AI Plugin: sentence triggers failed", exc_info=True)
                return None

        offline = False
        offline_handled = False
        offline_handed: ConversationResult | None = None
        assist_spoke = False
        # This is intentionally not sent through _on_delta: that path uses
        # ChatLog.async_add_delta_content_stream and persists an assistant
        # message. HA currently exposes delta_listener for the streaming TTS
        # event itself, which lets this opt-in progress line remain audio-only.
        # It is an internal HA interface, so do nothing when it is absent.
        #
        # This does not call an announcement service: announcements are a
        # separate pipeline turn and can play outside this satellite's Assist
        # session. The listener only exists when HA has wired this turn to its
        # streaming-TTS pipeline, so the feature is necessarily best-effort.
        delta_listener = getattr(chat_log, "delta_listener", None)
        wait_filler_enabled = (
            self._entry.options.get(CONF_LLM_WAIT_FILLER, DEFAULT_LLM_WAIT_FILLER)
            and stream_capable
            and callable(delta_listener)
            and self._orchestrator.is_voice_device(user_input.device_id)
        )
        wait_filler_sent = False
        final_streamed = False

        def _on_llm_start() -> None:
            """Emit one transient streaming-TTS preamble for this LLM turn."""
            nonlocal wait_filler_sent
            if not wait_filler_enabled or wait_filler_sent:
                return
            wait_filler_sent = True
            try:
                # 61 characters clears HA's current streaming-TTS threshold.
                # Do not use async_add_delta_content_stream here: it would put
                # this preamble in the model-visible chat history.
                filler = _wait_filler(
                    self._entry.options.get(CONF_LLM_WAIT_FILLER_TEXT)
                )
                delta_listener(chat_log, {
                    "role": "assistant",
                    "content": filler,
                })
                # The filler is audible audio from this satellite, so it must
                # be an echo candidate just like the final reply. Keeping it
                # only in the per-device echo store avoids adding it to the
                # ChatLog or the model's conversation history.
                self._remember_reply(user_input.device_id, filler)
            except Exception:  # noqa: BLE001
                _LOGGER.debug("AI Plugin: LLM wait filler failed", exc_info=True)

        def _stream_final_if_needed(reply: str) -> None:
            """Complete HA's filler-started TTS stream for buffered replies."""
            nonlocal final_streamed
            # HA 2026.11 starts one TTS input stream as soon as the transient
            # preamble crosses its streaming threshold. From that point it does
            # not synthesize the returned plain speech separately. A buffered
            # OpenAI-compatible provider has no deltas of its own, and a safety
            # gate can deliberately withhold them, so put the authoritative
            # final reply on that same stream when it has not already done so.
            # This remains one persisted assistant message (the queue consumer),
            # while the filler stays out of both chat/model history.
            if wait_filler_sent and reply and not final_streamed:
                _on_delta(reply)
                final_streamed = True

        if is_echo:
            # Skip the LLM entirely; nothing to say, nothing to record.
            reply = ""
        elif self._offline_fallback_on() and time.monotonic() < self._backend_down_until:
            # The server failed moments ago: do not make this turn wait for it.
            reply = ""
            offline = True
        else:
            try:
                reply = await self._orchestrator.async_process(
                    message=user_input.text,
                    conversation_id=history_id,
                    language=user_input.language,
                    device_id=user_input.device_id,
                    user_id=user_id,
                    on_delta=_on_delta if stream_capable else None,
                    sentence_trigger=_sentence_trigger,
                    overheard_suspect=overheard_suspect,
                    on_llm_start=_on_llm_start if wait_filler_enabled else None,
                )
                _stream_final_if_needed(reply)
            except TurnOverheard:
                _LOGGER.info(
                    "AI Plugin: ignored overheard talk after a false wake on device "
                    "%s (short, nothing to do): %r",
                    user_input.device_id, user_input.text[:80],
                )
                reply = ""
                is_echo = True
            except OrchestratorError as exc:
                _LOGGER.error("AI Plugin error processing message: %s", exc)
                error_text = str(exc)
                _lang = (user_input.language or "en").split("-")[0].lower()
                reply = f"{L.template('err_process', _lang)} ({exc})"
                if (
                    isinstance(exc, BackendUnreachable)
                    and exc.nothing_done
                    and consumer is None
                    and self._offline_fallback_on()
                ):
                    self._backend_down_until = time.monotonic() + OFFLINE_RETRY_S
                    activity = self._activity()
                    if activity is not None:
                        activity.backend_down_until = self._backend_down_until
                    offline = True
                if offline and wait_filler_sent:
                    # The filler already started HA's TTS stream, and HA will
                    # not speak the returned plain speech separately. Run the
                    # Assist fallback now, before the consumer is closed, and
                    # put what it says (or the error text when it fails) on
                    # that same stream so the turn is never left silent.
                    offline_handed = await self._ask_home_assistant(
                        user_input, conversation_id
                    )
                    offline_handled = True
                    spoken = ""
                    handed_response = (
                        offline_handed.response if offline_handed is not None else None
                    )
                    if handed_response is not None:
                        spoken = (
                            ((handed_response.speech or {}).get("plain") or {}).get(
                                "speech"
                            )
                            or ""
                        )
                        if not spoken.strip():
                            spoken = ""
                    if not spoken and handed_response is not None:
                        # Assist can finish an action and leave the plain
                        # speech empty. HA keeps response_type "action_done"
                        # even when some targets failed (partial_action_done
                        # is deprecated), so confirm only when the type is
                        # action_done, no error code is set and failed_results
                        # is readable and empty. Anything else, including an
                        # unknown status, keeps the error text, so a failure
                        # is never announced as success.
                        response_type = getattr(handed_response, "response_type", None)
                        failed = getattr(handed_response, "failed_results", None)
                        if (
                            getattr(response_type, "value", response_type)
                            == "action_done"
                            and getattr(handed_response, "error_code", None) is None
                            and isinstance(failed, (list, tuple))
                            and not failed
                        ):
                            spoken = L.template(
                                "action_done",
                                (user_input.language or "en").split("-")[0].lower(),
                            )
                            self._remember_reply(user_input.device_id, spoken)
                    # Assist failed or had nothing safe to say: speak the
                    # error instead, which the common path below records.
                    assist_spoke = bool(spoken)
                    if not assist_spoke:
                        spoken = reply
                    if handed_response is not None:
                        # What is returned must match what was streamed.
                        handed_response.async_set_speech(spoken)
                    if spoken:
                        _on_delta(spoken)
                elif not offline:
                    _stream_final_if_needed(reply)
            finally:
                if consumer is not None:
                    queue.put_nowait(None)
                    try:
                        await consumer
                    except Exception:  # noqa: BLE001
                        _LOGGER.debug(
                            "AI Plugin: delta consumer failed", exc_info=True
                        )

            reply = _spoken(reply)
            # Record this reply so the next turn can recognise it as echo.
            # When Assist already answered on the filler-started stream, it
            # recorded what was actually spoken; the backend error text was
            # never heard and must not become the newest echo candidate.
            if not assist_spoke:
                self._remember_reply(user_input.device_id, reply)
            if not is_echo:
                self._note_turn(user_input.device_id)

        self._log_activity(
            user_input, reply, started,
            "echo" if is_echo else "offline" if offline
            else "error" if error_text else "answered",
            error_text,
            conversation_id,
        )
        if offline:
            handed = (
                offline_handed
                if offline_handled
                else await self._ask_home_assistant(user_input, conversation_id)
            )
            if handed is not None:
                return handed
            _lang = (user_input.language or "en").split("-")[0].lower()
            reply = reply or L.template("err_process", _lang)

        intent_response = intent.IntentResponse(language=user_input.language)
        intent_response.async_set_speech(reply)
        mode = follow_up_mode(self._entry.options)
        if mode == FOLLOW_UP_AUTO:
            # The model decides: a question keeps the microphone open, a
            # statement ends the turn. Every guard below still overrides.
            continue_conversation = ends_with_question(reply)
            _LOGGER.debug(
                "AI Plugin: follow-up auto — reply %s a question, %s",
                "ends with" if continue_conversation else "does not end with",
                "listening again" if continue_conversation else "ending the turn",
            )
        else:
            continue_conversation = mode == FOLLOW_UP_ALWAYS
        voice_id = getattr(self._orchestrator, "_voice_id", None)
        if voice_id is not None and voice_id.wants_follow_up(user_input.device_id) is True:
            # Voice enrollment is a question-and-answer session; keep the
            # microphone open between questions. The guards below still apply.
            continue_conversation = True
        # Satellites whose TTS is routed to a separate speaker (e.g. via
        # Mic to MediaPlayer) create an acoustic feedback loop: the mic
        # re-hears the spoken reply and re-recognises it as a new turn.
        # Until v0.9.31 this force-ended EVERY voice-satellite turn, which
        # silently disabled 'Listen for follow-up' on normal satellites
        # (own speaker + echo suppression, e.g. HA Voice PE). The guard is
        # now an explicit per-device list; everything else honours the
        # global toggle.
        feedback_devices = self._entry.options.get(CONF_FEEDBACK_LOOP_DEVICES) or []
        if user_input.device_id and user_input.device_id in feedback_devices:
            if continue_conversation:
                _LOGGER.debug(
                    "AI Plugin: device %s is in the feedback-loop guard list — "
                    "forcing continue_conversation=False",
                    user_input.device_id,
                )
            continue_conversation = False
        # During voice enrollment the answers are free speech ("…no, that's
        # all.") and the session has its own stop words, so a close phrase
        # must not end it.
        close_match = (
            None
            if self._enrollment_active(user_input.device_id)
            else _match_close_phrase(user_input.text)
            or ("leaving" if says_leaving(user_input.text) else None)
        )
        if close_match is not None:
            _LOGGER.info(
                "AI Plugin: close phrase '%s' detected in %r — ending conversation",
                close_match, user_input.text[:80],
            )
            continue_conversation = False
        if is_echo and continue_conversation:
            # Re-arming the mic after an echo just offers the reverb another
            # go — and a fragment we happen NOT to recognise restarts the
            # loop for real. End the session; the wake word is one word away.
            _LOGGER.info(
                "AI Plugin: self-echo on device %s — ending the session instead "
                "of listening again",
                user_input.device_id,
            )
            continue_conversation = False
        if continue_conversation and chain_len > _MAX_FOLLOW_UP_CHAIN:
            _LOGGER.warning(
                "AI Plugin: %d turns chained on device %s without a pause — "
                "ending the session to break a possible TTS feedback loop",
                chain_len, user_input.device_id,
            )
            continue_conversation = False
        if not continue_conversation:
            self._reset_chain_turns(user_input.device_id)
            self._follow_up_conv_store().pop(user_input.device_id or "", None)
        else:
            # Delayed follow-up: take the re-arm away from the satellite so
            # the microphone opens only once the room is genuinely quiet.
            delay = float(
                self._entry.options.get(CONF_FOLLOW_UP_DELAY, DEFAULT_FOLLOW_UP_DELAY)
                or 0.0
            )
            satellite = (
                self._satellite_for_device(user_input.device_id)
                if delay > 0 and reply.strip()
                else None
            )
            if satellite:
                self._schedule_follow_up(
                    user_input.device_id, satellite, reply, delay, history_id
                )
                continue_conversation = False
        return ConversationResult(
            response=intent_response,
            conversation_id=conversation_id,
            continue_conversation=continue_conversation,
        )

    async def async_added_to_hass(self) -> None:
        """Start keeping the voice prompt read in by the model."""
        await super().async_added_to_hass()
        self._orchestrator.async_start_warmup()

    async def async_will_remove_from_hass(self) -> None:
        """Close provider sessions when the entity is removed."""
        for device_id in list(getattr(self, "_follow_up_tasks", {})):
            self._cancel_follow_up(device_id)
        await self._orchestrator.async_close()
