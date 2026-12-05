"""Is this short turn a real command, or the tail of our own TTS?

Used by the echo filter as a safety net: anything the deterministic
layers recognise is never dropped as echo.
"""

from __future__ import annotations

import re

from ..i18n import L
from .actions import _match_action_intent
from .media import _detect_media_command
from .sensors import _detect_attribute  # noqa: F401 — kept for callers
from .sweep import _parse_sweep_noun

# Short turns we must never swallow as echo: anything the deterministic
# layers would recognise as a command, plus bare answers to a question the
# agent just asked. Everything else in a one-to-three word turn carries no
# recoverable meaning, which is exactly what a mis-heard TTS tail looks like.
_ANSWER_WORDS_RE = re.compile(
    r"^(?:"
    r"yes|yeah|yep|yup|sure|please|ok|okay|no|nope|not\s+now|cancel|"
    r"louder|quieter|again|repeat|"
    r"ja|jawohl|klar|bitte|nein|ne|nö|abbrechen|lauter|leiser|nochmal|"
    r"oui|non|d'accord|plus\s+fort|encore|"
    r"s[ií]|no|vale|m[aá]s\s+alto|otra\s+vez|"
    r"sim|n[aã]o|est[aá]\s+bem|mais\s+alto|de\s+novo|"
    r"tak|nie|dobrze|g[lł]o[sś]niej|jeszcze\s+raz|"
    r"ja|nee|graag|ok[ée]|annuleer|harder|zachter|nog\s+een\s+keer|opnieuw"
    r")$",
    re.IGNORECASE,
)

def looks_like_command(message: str, lang: str = "en") -> bool:
    """True when a short turn is something the user could really have said.

    Used by the echo filter as a safety net before dropping a turn it
    suspects is the tail of the agent's own TTS: a recognisable command
    ("turn it off", "next"), or a bare answer ("yes", "louder"), is never
    treated as echo no matter how the timing looks.
    """
    msg = (message or "").strip().rstrip(".?!,").lower()
    if not msg:
        return False
    if _ANSWER_WORDS_RE.match(msg):
        return True
    for key in ("alarm_stop", "alarm_snooze"):
        if any(rx.match(msg) for rx in L.pattern_list(key, lang)):
            return True
    if _match_action_intent(msg, lang) is not None:
        return True
    if _detect_media_command(msg) is not None:
        return True
    if _parse_sweep_noun(msg) is not None:
        return True
    return False


# ── overheard speech ─────────────────────────────────────────────────────────
#
# The wake word fires on the TV or on people talking, and speech-to-text
# writes down whatever followed. A reply to that answers nobody and, when it
# ends on a question, reopens the microphone for more of the same: on
# 2026-11-30 three turns of a conversation in the room were answered in a
# row. What gives such a turn away is its shape: a long stretch of talk that
# neither asks anything nor tells the assistant to do anything. Measured on
# the 69 voice turns of 2026-11-24 to 2026-11-30: 4 of the 5 overheard turns
# have that shape, none of the 64 others does. A short overheard question
# ("Is it the old guy?") cannot be told from a real one by its words.

_OVERHEARD_MIN_WORDS = 10
# Two sentences or more of talk count from fewer words.
_OVERHEARD_MIN_WORDS_MULTI = 6

# The words that show a turn is said to the assistant come from every
# language's file (patterns talk_addressed_start, talk_addressed_anywhere and,
# for short turns, talk_social), whatever the pipeline's language: a German
# request on an English pipeline must not be taken for talk in the room. More
# words can only keep more turns, never drop one.


def _union(key: str) -> list[re.Pattern[str]]:
    from ..i18n import LOCALIZATIONS  # noqa: PLC0415

    return [rx for data in LOCALIZATIONS.values() for rx in data.pattern_re.get(key, [])]


def _said_to_assistant(text: str, lang: str) -> bool:
    """A question mark, polite asking, something the assistant looks after,
    a clause that starts like a question or an instruction, or a command
    the shortcuts know."""
    if "?" in text:
        return True
    if any(rx.search(text) for rx in _union("talk_addressed_anywhere")):
        return True
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]
    starts = _union("talk_addressed_start")
    if any(rx.match(c) for c in clauses for rx in starts):
        return True
    return looks_like_command(text, lang)


_CLAUSE_SPLIT_RE = re.compile(r"[.!?,;:]+\s*")


def sounds_overheard(message: str, lang: str = "en") -> bool:
    """True when a voice turn reads like talk in the room, not to the assistant.

    Long, no question, no instruction, nothing the assistant looks after:
    what speech-to-text makes of a TV or of people talking after a false
    wake. Anything with a question mark, a command the shortcuts know, or a
    clause that starts like a question or an instruction is kept.
    """
    text = (message or "").strip()
    if not text or "?" in text:
        return False
    words = len(text.split())
    sentences = [s for s in re.split(r"[.!?]+\s*", text) if s.strip()]
    if words < _OVERHEARD_MIN_WORDS and not (
        len(sentences) >= 2 and words >= _OVERHEARD_MIN_WORDS_MULTI
    ):
        return False
    return not _said_to_assistant(text, lang)


def short_talk_candidate(message: str, lang: str = "en") -> bool:
    """True when a short voice turn shows no sign of being said to the
    assistant: no question, no instruction, nothing it looks after, no
    greeting, thanks or talk about oneself ("I'm home").

    Only a candidate. A few words cannot be told apart from a short request
    by their shape alone ("Kitchen." looks like "Little white flowers on
    it."), so the caller also needs: nothing from the home named, no reply
    on that satellite just before, and the model calling no tool for it.
    """
    text = (message or "").strip()
    if not text or _said_to_assistant(text, lang):
        return False
    words = text.strip(" .,!?;:").lower()
    return not any(rx.match(words) for rx in _union("talk_social"))
