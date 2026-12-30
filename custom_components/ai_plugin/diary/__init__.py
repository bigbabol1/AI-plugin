"""Conversation diary: what was talked about, kept across devices, restarts and days.

Home Assistant keeps a conversation for a few minutes and only on the device it
started on. "About the chicken stir fry you just suggested, tell me again how
to start" reached another satellite 22 minutes after the recipe and got "I
don't have any record" (2026-11-10). After a conversation goes quiet, the
model writes short notes about it; on later turns the notes closest to what is
said go into the prompt, and the model decides whether one fits. Replayed on
the voice model, 0 of 50 unrelated turns brought up an attached note and tool
calls were unchanged, while follow-ups answered from the right note 99 of 106
times when it was attached (2026-11-10).

Every note carries the person it came from. With sharing off, a person is
shown their own notes and those of unrecognised voices; with it on, everyone's.
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone
import logging
from pathlib import Path
import re
import time
from typing import Any
import uuid

_LOGGER = logging.getLogger(__name__)

STORAGE_VERSION = 1
BLOCK_MARKER = "[EARLIER CONVERSATIONS]"
RECALL_COUNT = 3
_MAX_NOTE_CHARS = 600
# A note below this similarity to what is said is left out. The model judges
# the rest; this only drops notes that share nothing with the turn. Unrelated
# turns score about 0.03-0.04; "How do I start the dish you suggested earlier?"
# scored 0.18 against the German note it meant (2026-11-10).
_MIN_SIMILARITY = 0.1
# No weighting by age. Tried 2026-11-12 (half-life 7 days, floor 0.5): the
# offline ranking improved, but on the voice model vague follow-ups ("the
# dinner you suggested" after two cooking chats) were answered from the right
# note 23 of 36 times against 27 without, because brand-new notes on other
# topics took slots from older ones that fit. The block already lists notes
# newest first.

# Notes say what was asked and answered then, not how things are now. Told
# only "answer from a note that answers it", the voice model gave last
# week's weekend forecast from a note for "Wie wird das Wetter am
# Wochenende?" without looking (3 of 3, 2026-12-09).
BLOCK_HEAD = (
    BLOCK_MARKER + "\n"
    "Notes from earlier conversations in this home, newest first. They may have "
    "nothing to do with what is said now. They tell what was said then, not how "
    "things are now: for weather, the time, the state of the home, prices or "
    "news always use the tools, even when a note holds an answer. When the user "
    "refers back to a note or asks again for something that does not change, "
    "such as a recommendation, a recipe or an explanation, answer from that note "
    "and do not search the web for it. Otherwise ignore them and never mention them."
)


# A question that refers back ("What were your thoughts again about
# Portugal?") is mostly words about remembering, and they drown the topic:
# the note on Portugal's floods scored 0.063, under _MIN_SIMILARITY, and
# 0.359 for the topic alone (2026-11-16). Such a question is matched on its
# other words. On the eval set (60 follow-ups) the right note came first 51
# times instead of 46, and no question without a cue changed.
_REFERS_BACK_RE = re.compile(
    r"\b(?:again|earlier|before|last\s+(?:time|week|weekend)"
    r"|you\s+(?:said|suggested|recommended|mentioned|wrote|told)"
    r"|your\s+(?:thoughts|opinion|views?|take)"
    r"|(?:did|have|had)\s+(?:i|we)|we\s+(?:said|talked|discussed|had|wanted|planned|thought)"
    r"|(?:do|did)\s+you\s+(?:still\s+)?remember|what\s+was"
    r"|nochmal|noch\s*mal|vorhin|gestern|letzte[nsm]?|hattest\s+du|hatten\s+wir"
    r"|wollten\s+wir|du\s+hast|habe\s+ich|hab\s+ich|was\s+war|wie\s+ging|wann\s+war"
    r"|erinnerst\s+du|deine\s+(?:gedanken|meinung))\b",
    re.IGNORECASE,
)
_RECALL_FILLER = frozenset("""
what were was is are am be been your my our his her their its thoughts thought
opinion again about regarding did do does we i you me us tell told say said talk
talked talking speak spoke discuss discussed mention mentioned remember recall
know knew the a an of to in on at for with and or that this those these there it
how why when where which who whom so then just still please can could would will
should
war waren ist sind deine dein deinen meine mein unsere gedanken meinung nochmal
noch mal über haben hatten hatte habe hab hast wir ich du dir mir uns erzählt
erzaehlt gesagt gesprochen geredet erinnerst erinnern dich weißt weisst der die
das den dem des ein eine einen einem und oder zu von im in am an auf für mit wie
warum wann wo welche welcher welches wer dass bitte kannst
""".split())


def _recall_query(text: str) -> str:
    """What a note is matched on: a question that refers back without its
    words about remembering, anything else as it is."""
    if not _REFERS_BACK_RE.search(text):
        return text
    kept = [w for w in re.findall(r"\w+", text) if w.lower() not in _RECALL_FILLER]
    return " ".join(kept) if kept else text


def _telling_words(text: str) -> set[str]:
    """Words that say what a turn is about, years and clock times included."""
    found = set(re.findall(r"\d{1,2}:\d{2}|\w{4,}", text.lower()))
    return found - _RECALL_FILLER - {"have", "time", "habe", "haben", "zeit"}


def follows_up_on(turn: str, home: list[str]) -> bool:
    """True when a turn is about the same thing as one of ``home``, turns that
    were answered from the home: two such words in common."""
    said = _telling_words(turn)
    return any(len(said & _telling_words(text)) >= 2 for text in home)


def _words(text: str) -> set[str]:
    """Longer words, cut to a stem-like prefix: "Linsensuppe" meets "Linsen"."""
    return {w[:6] for w in re.findall(r"\w+", text.lower()) if len(w) > 3}


class DiaryManager:
    """Notes per home, each with its owner. Created by async_setup_entry."""

    def __init__(self, hass, entry_id: str) -> None:
        self._hass = hass
        self._entry_id = entry_id
        self._store = None
        self._entries: list[dict[str, Any]] = []
        self._vectors: dict[str, Any] = {}
        self._encoder = None
        self._model_lock = asyncio.Lock()
        self.last_error: str | None = None

    # ── storage ──────────────────────────────────────────────────────────────

    async def async_load(self) -> None:
        from homeassistant.helpers.storage import Store  # noqa: PLC0415

        self._store = Store(self._hass, STORAGE_VERSION, f"ai_plugin_diary.{self._entry_id}")
        data = await self._store.async_load() or {}
        self._entries = list(data.get("entries") or [])

    async def _async_save(self) -> None:
        if self._store is not None:
            await self._store.async_save({"entries": self._entries})

    async def async_remove_storage(self) -> None:
        if self._store is not None:
            await self._store.async_remove()

    def entries(self) -> list[dict[str, Any]]:
        return list(self._entries)

    async def async_prune(self, days: float, now: datetime | None = None) -> int:
        """Drop notes older than ``days`` and notes whose until date has
        passed; returns how many went."""
        now = now or datetime.now(timezone.utc)
        cutoff = now - timedelta(days=days)
        keep = [
            e for e in self._entries if _when(e) >= cutoff and not _expired(e, now)
        ]
        gone = len(self._entries) - len(keep)
        if gone:
            kept = {e["id"] for e in keep}
            for e in self._entries:
                if e["id"] not in kept:
                    self._vectors.pop(e["id"], None)
            self._entries = keep
            await self._async_save()
        return gone

    async def async_add(
        self,
        notes: list[str],
        *,
        owner: str | None,
        owner_name: str | None,
        language: str,
        when: datetime,
        until: list[str | None] | None = None,
    ) -> list[dict[str, Any]]:
        """Store notes; ``until`` gives, by position, the ISO date after which
        a note no longer holds (None: it holds until the diary prunes it)."""
        added = []
        for i, text in enumerate(notes):
            text = re.sub(r"\s+", " ", str(text or "")).strip()[:_MAX_NOTE_CHARS]
            if not text:
                continue
            entry = {
                "id": uuid.uuid4().hex,
                "owner": owner,
                "owner_name": owner_name,
                "language": language,
                "time": when.astimezone(timezone.utc).isoformat(),
                "text": text,
            }
            if until and i < len(until) and until[i]:
                entry["until"] = until[i]
                if _expired(entry, when):
                    continue  # dated before the conversation: a misread date
            self._entries.append(entry)
            added.append(entry)
        if added:
            await self._async_save()
            if self._encoder is not None:
                for entry in added:
                    self._vectors[entry["id"]] = self._encoder.embed(entry["text"])
        return added

    async def async_edit(self, note_id: str, text: str, expected: str | None = None) -> bool:
        """Change one note's text (the sidebar panel's edit).

        With ``expected``, only while the note still reads that, so a note
        changed meanwhile is not overwritten. Its search vector is rebuilt.
        """
        text = re.sub(r"\s+", " ", str(text or "")).strip()[:_MAX_NOTE_CHARS]
        entry = next((e for e in self._entries if e.get("id") == note_id), None)
        if not text or entry is None or (expected is not None and entry.get("text") != expected):
            return False
        if entry["text"] == text:
            return True
        entry["text"] = text
        await self._async_save()
        if self._encoder is not None:
            encoder = self._encoder
            self._vectors[note_id] = await self._hass.async_add_executor_job(encoder.embed, text)
        else:
            self._vectors.pop(note_id, None)
        return True

    async def async_delete(self, note_id: str) -> bool:
        """Remove one note by its id (the sidebar panel's delete)."""
        keep = [e for e in self._entries if e.get("id") != note_id]
        if len(keep) == len(self._entries):
            return False
        self._entries = keep
        self._vectors.pop(note_id, None)
        await self._async_save()
        return True

    async def async_forget(self, owner: str | None) -> int:
        """Remove one person's notes (unrecognised voices: owner None)."""
        keep = [e for e in self._entries if e.get("owner") != owner]
        gone = len(self._entries) - len(keep)
        if gone:
            for e in self._entries:
                if e.get("owner") == owner:
                    self._vectors.pop(e["id"], None)
            self._entries = keep
            await self._async_save()
        return gone

    # ── model ────────────────────────────────────────────────────────────────

    def _model_dir(self) -> Path:
        return Path(self._hass.config.path(".storage", "ai_plugin_memory_model"))

    async def async_ensure_model(self) -> bool:
        """Download (first time) and load the model. False until it works."""
        if self._encoder is not None:
            return True
        async with self._model_lock:
            if self._encoder is not None:
                return True
            try:
                from homeassistant.helpers.aiohttp_client import (  # noqa: PLC0415
                    async_get_clientsession,
                )

                from .model import Encoder, async_download  # noqa: PLC0415

                await async_download(
                    async_get_clientsession(self._hass), self._model_dir(), self._hass
                )
                started = time.monotonic()
                encoder = await self._hass.async_add_executor_job(Encoder.load, self._model_dir())
                vectors = await self._hass.async_add_executor_job(
                    lambda: {e["id"]: encoder.embed(e["text"]) for e in self._entries}
                )
                self._encoder, self._vectors = encoder, vectors
                self.last_error = None
                _LOGGER.info(
                    "AI Plugin diary: model loaded in %.1f s (%d notes)",
                    time.monotonic() - started, len(self._entries),
                )
            except Exception as exc:  # noqa: BLE001 — offline, corrupt, numpy missing
                self.last_error = str(exc)
                _LOGGER.warning("AI Plugin diary: search model unavailable, using words: %s", exc)
                return False
        return True

    # ── recall ───────────────────────────────────────────────────────────────

    def visible(self, viewer: str | None, share: bool) -> list[dict[str, Any]]:
        """The notes this speaker may be shown; none past its until date,
        even before the daily prune has removed it."""
        now = datetime.now(timezone.utc)
        return [
            e for e in self._entries
            if (share or e.get("owner") in (viewer, None)) and not _expired(e, now)
        ]

    def recall(
        self, text: str, viewer: str | None, share: bool, count: int = RECALL_COUNT
    ) -> list[dict[str, Any]]:
        """The notes closest to ``text``, best first; words alone without the model."""
        pool = self.visible(viewer, share)
        if not pool or not text.strip():
            return []
        if self._encoder is not None:
            query = self._encoder.embed(_recall_query(text))
            if query is None:
                return []
            scored = []
            for e in pool:
                vec = self._vectors.get(e["id"])
                if vec is None:
                    continue
                score = float(vec @ query)
                if score >= _MIN_SIMILARITY:
                    scored.append((score, e))
        else:
            asked = _words(text)
            scored = [
                (len(asked & _words(e["text"])) / (len(asked) or 1), e) for e in pool
            ]
            scored = [(s, e) for s, e in scored if s > 0]
        scored.sort(key=lambda pair: -pair[0])
        return [e for _, e in scored[:count]]


def _expired(entry: dict[str, Any], now: datetime) -> bool:
    """True once the day after the note's until date has begun (UTC: a few
    hours either way do not matter for a note)."""
    until = entry.get("until")
    if not until:
        return False
    try:
        return date.fromisoformat(until) < now.astimezone(timezone.utc).date()
    except (TypeError, ValueError):
        return False


def _when(entry: dict[str, Any]) -> datetime:
    try:
        return datetime.fromisoformat(entry["time"])
    except (KeyError, TypeError, ValueError):
        return datetime.min.replace(tzinfo=timezone.utc)


def format_block(entries: list[dict[str, Any]], tz, household: str) -> str:
    """[EARLIER CONVERSATIONS] with whose conversation each note came from.

    Labelled so the model never presents someone else's conversation as the
    speaker's own; newest first, as the head says."""
    if not entries:
        return ""
    lines = []
    for e in sorted(entries, key=_when, reverse=True):
        when = _when(e).astimezone(tz)
        who = e.get("owner_name") or household
        lines.append(f"- Conversation with {who}, {when.strftime('%a %d %b %H:%M')}: {e['text']}")
    return BLOCK_HEAD + "\n" + "\n".join(lines)
