"""Which of a room's devices the user's words name.

Speech recognition drops or mangles the start of a device name: "Bed left
to 40%" arrived as "That left to 40%." and "But left to 40%." (2026-11-28).
The model then sent no name at all and the whole bedroom was set. What is
left of the name ("left") still picks out one lamp, through its alias "bed
left". This module scores each device by the words its names share with the
message and returns the best ones, or nothing when the words name none or
all of them.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

# Words for "a light" that people swap freely: "the table light" is the lamp
# called "Table lamp".
LIGHT_WORDS_RE = re.compile(
    r"\b(?:lights?|lamps?|lampen?|leuchten?|lichter|licht)\b", re.IGNORECASE
)

# Words that never pick out one device: what any on/off or light command says.
COMMON_WORDS = frozenset("""
    light the a an to set put make turn switch on off at of in my our this that
    these those it its side please now up down bright brighter dim dimmer darker
    lighter percent per cent level brightness all every and or but just one ones
    both two
    die der das den dem ein eine einen auf an aus im mach mache stell stelle
    setz setze schalte schalt bitte und oder prozent heller dunkler alle alles mal
    beide
""".split())
_MIN_WORD = 3


def norm_device_words(text: str) -> str:
    """Lower case, punctuation as spaces, every word for a light as 'light'."""
    text = re.sub(r"[^\w]+", " ", (text or "").lower())
    return re.sub(r"\s+", " ", LIGHT_WORDS_RE.sub("light", text))


def words(text: str) -> set[str]:
    """The words of ``text`` that can name something: three letters or more,
    no numbers."""
    return {
        w for w in norm_device_words(text).split()
        if len(w) >= _MIN_WORD and not w.isdigit()
    }


def has_phrase(text: str, phrase: str) -> bool:
    """True when ``phrase`` occurs in ``text`` as whole words."""
    p = norm_device_words(phrase).strip()
    return bool(p) and re.search(rf"\b{re.escape(p)}\b", norm_device_words(text)) is not None


def without_phrases(text: str, phrases: Iterable[str]) -> str:
    """``text`` (normalised) with each phrase taken out as whole words, the
    longest first. A room is a phrase: the bedroom's alias "bed room" must
    take "bed room" out of "the bed room lights", not the "bed" of "the bed
    lights in the bedroom" (2026-11-28)."""
    out = f" {norm_device_words(text)} "
    for phrase in sorted({norm_device_words(p).strip() for p in phrases if isinstance(p, str)}, key=len, reverse=True):
        if phrase:
            out = re.sub(rf"(?<= ){re.escape(phrase)}(?= )", " ", out)
    return re.sub(r"\s+", " ", out).strip()


def named_in(
    names: Mapping[str, Iterable[str]], message: str, ignore: Iterable[str] = ()
) -> list[str]:
    """The ids in ``names`` (id -> its names and aliases) whose names share
    the most words with ``message``, leaving out ``ignore`` (room names) and
    the common words. Empty when no device shares a word or all tie."""
    said = words(without_phrases(message, ignore)) - COMMON_WORDS
    if not said:
        return []
    scores = {}
    for key, labels in names.items():
        own: set[str] = set()
        for label in labels:
            if isinstance(label, str) and label:
                own |= words(label)
        scores[key] = len((own - COMMON_WORDS) & said)
    best = max(scores.values(), default=0)
    if best == 0:
        return []
    picked = [key for key, score in scores.items() if score == best]
    return picked if len(picked) < len(scores) else []
