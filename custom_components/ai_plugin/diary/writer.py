"""Turning a finished conversation into diary notes, with the same model."""

from __future__ import annotations

import json
import logging
import re
from datetime import date
from typing import Any

_LOGGER = logging.getLogger(__name__)

MAX_NOTES = 3
_MAX_TURN_CHARS = 1500

LANGUAGES = {
    "en": "English", "de": "German", "fr": "French", "nl": "Dutch",
    "es": "Spanish", "pt": "Portuguese", "pl": "Polish",
}

# "In the language of the conversation" was not enough: an English recipe chat
# came out as a German note, after German earlier notes (replay, 2026-11-10).
# "The details given" got "received the recipe with ginger and garlic" without
# a single step, so the prompt asks for the details themselves.
# Weather, news and "what's on this weekend" were written down and recalled
# weeks later as if still true (2026-12-11), so they are left out, and a note
# that holds only until a known date carries that date and goes after it.
WRITER_PROMPT = (
    "You keep the diary of a home voice assistant. Today is {today}. Read the "
    "conversation below and write the notes worth remembering later: what the "
    "person asked about or planned, and the details the assistant gave them, "
    "written out so the note alone answers a later question: the steps in "
    "order, amounts, names, places, times, prices and decisions, not just that "
    "they were given. One note per topic, at most three, each at most three "
    "sentences, in {language}, about {who} in the third person. Leave out "
    "device commands (lights, music, volume, heating, timers, alarms, "
    "reminders, messages, shopping list), greetings, thanks and small talk, "
    "anything already in the earlier notes, the weather, and anything that is "
    "only true for a few days: news and current events, what is on today or "
    "this weekend, traffic and the state of the home. When a note stays true "
    "only until a known date, such as an event, an offer or a plan for a "
    "certain day, give that date as until. Answer only with JSON of this "
    'shape: {{"notes": [{{"text": "a note"}}, {{"text": "a note about a plan", '
    '"until": "YYYY-MM-DD"}}]}}. When nothing is worth keeping, answer '
    '{{"notes": []}}.'
)


# A conversation nobody was recognised in still got notes like "Anna was
# informed about today's news": the earlier notes the writer reads name the
# person, and the model copied the name (2026-12-06). Such notes are shown to
# everyone, so the guess is ruled out in the prompt and removed afterwards.
UNKNOWN_SPEAKER = (
    " It is not known who the person was, so never give them a name, not even "
    "one from the earlier notes."
)

THE_PERSON = {
    "en": "the person", "de": "die Person", "fr": "la personne", "nl": "de persoon",
    "es": "la persona", "pt": "a pessoa", "pl": "osoba",
}


def unname(notes: list[str], names: list[str], language: str = "en") -> list[str]:
    """Notes of an unrecognised speaker without a guessed name.

    A note that starts with the name of someone in the home has that name
    guessed for the speaker; it becomes "the person" all through that note.
    A name anywhere else ("gifts for his wife, Mia") is what was said and stays.
    """
    subject = THE_PERSON.get(language, THE_PERSON["en"])
    candidates = sorted({n.strip() for n in names if n and n.strip()}, key=len, reverse=True)
    out = []
    for note in notes:
        name = next(
            (n for n in candidates if re.match(rf"{re.escape(n)}(?:['\u2019]s)?\b", note)),
            None,
        )
        if name is not None:
            # "Anna Weber asked ...; Anna paid ..." : the full name, then the first.
            for guess in (name, name.split()[0]):
                note = re.sub(
                    rf"\b{re.escape(guess)}(?=(?:['\u2019]s)?\b)",
                    subject,
                    note,
                )
            note = note[0].upper() + note[1:]
        out.append(note)
    return out


def conversation_text(messages: list[dict[str, Any]]) -> str:
    """The user and assistant turns as plain lines; system blocks and tool
    traffic stay out, so recalled notes are not written down again."""
    lines = []
    for m in messages:
        role = m.get("role")
        content = m.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            continue
        content = content.strip()
        if not content:
            continue
        label = "Person" if role == "user" else "Assistant"
        lines.append(f"{label}: {content[:_MAX_TURN_CHARS]}")
    return "\n".join(lines)


def build_prompt(
    messages: list[dict[str, Any]],
    who: str | None,
    known: list[str],
    language: str = "en",
    today: date | None = None,
) -> list[dict[str, str]] | None:
    text = conversation_text(messages)
    if not text:
        return None
    today = today or date.today()
    system = WRITER_PROMPT.format(
        who=who or "the person",
        language=LANGUAGES.get(language, "English"),
        today=f"{today.strftime('%A')}, {today.isoformat()}",
    )
    if not who:
        system += UNKNOWN_SPEAKER
    if known:
        system += "\n\nEarlier notes:\n" + "\n".join(f"- {k}" for k in known)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "Conversation:\n" + text},
    ]


def parse_dated_notes(reply: str | None) -> list[tuple[str, str | None]]:
    """(note, until) pairs from the reply; tolerant of code fences and stray
    text around it, and of notes given as plain strings. ``until`` is an ISO
    date, or None when the note has none or a date that cannot be read."""
    if not reply:
        return []
    match = re.search(r"\{.*\}", reply, re.S)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return []
    notes = data.get("notes") if isinstance(data, dict) else None
    if not isinstance(notes, list):
        return []
    out: list[tuple[str, str | None]] = []
    for item in notes:
        if isinstance(item, dict):
            text, until = item.get("text"), _iso_date(item.get("until"))
        else:
            text, until = item, None
        if isinstance(text, str) and text.strip():
            out.append((text.strip(), until))
    return out[:MAX_NOTES]


def parse_notes(reply: str | None) -> list[str]:
    """The notes' text alone."""
    return [text for text, _until in parse_dated_notes(reply)]


def _iso_date(value: Any) -> str | None:
    try:
        return date.fromisoformat(str(value).strip()[:10]).isoformat()
    except ValueError:
        return None


def about_weather(note: str) -> bool:
    """True for a note about the weather, in any language the home speaks.

    The prompt leaves the weather out, but a note like "asked about the
    current weather conditions" still came through (2026-11-18), so this is
    checked in code as well."""
    from ..i18n import LOCALIZATIONS  # noqa: PLC0415

    return any(
        rx.search(note)
        for data in LOCALIZATIONS.values()
        for rx in data.pattern_re.get("diary_weather", [])
    )
