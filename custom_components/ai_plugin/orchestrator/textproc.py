"""Cleaning up what the model wrote before it is spoken or shown.

Narration ("I'm checking the temperature…"), emoji and kaomoji, markdown
a TTS engine reads out as punctuation, and the filler sentence models
like to close on. All of it is post-processing on the reply text — none
of it changes what the model did.
"""

from __future__ import annotations

import logging
import re
import unicodedata

from ..i18n import L

_LOGGER = logging.getLogger(__name__)

def _strip_narration(text: str, lang: str = "en") -> str:
    """Remove tool-call narration from a model reply, in any supported
    language.

    Reads keyword + raw-pattern lists from L (i18n module). Sentence-
    granular, not line-granular: voice replies are single-line, so killing
    the whole line on a keyword hit destroys answers that share a sentence
    boundary with the narration ("I'm checking. It's 21 degrees." lost
    both). A sentence containing a digit is always kept — narration
    phrases co-occurring with concrete data ("I'm looking at the sensor —
    it reads 21 degrees") mean the model answered while narrating, and
    the answer outranks the style rule. When the entire reply is
    narration, the empty result triggers the 'I couldn't produce'
    fallback in async_process — see the empty-reply branch downstream.
    """
    if not text:
        return text
    cleaned = text
    keyword_re = L.keyword_re("narration", lang)
    if keyword_re is not None:
        out_lines = []
        for line in cleaned.splitlines():
            parts = _SENTENCE_SPLIT_RE.split(line)
            kept = [
                p for p in parts
                if not (keyword_re.search(p) and not re.search(r"\d", p))
            ]
            out_lines.append(" ".join(p for p in kept if p).strip())
        cleaned = "\n".join(out_lines)
    for pattern in L.pattern_list("narration_full", lang):
        cleaned = pattern.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned

# Strip emoji and pictographs. TTS either mispronounces or reads them
# ("smiling face with sunglasses"), and chatty models like qwen3 love
# sprinkling them into greetings. Unicode ranges cover emoji blocks,
# misc symbols, dingbats, transport, and common decorative chars.
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"   # symbols & pictographs, emoticons, transport, extended-A/B
    "\U00002300-\U000023FF"   # misc technical: alarm clock, hourglass, watch
    "\U00002600-\U000027BF"   # misc symbols, dingbats
    "\U0001F000-\U0001F2FF"   # mahjong, domino, playing cards, enclosed alphanumerics
    "\U0000FE00-\U0000FE0F"   # variation selectors
    "\U0001F1E6-\U0001F1FF"   # regional indicators (flags)
    "]",
    flags=re.UNICODE,
)

# Kaomoji ("(╯°□°）╯︵ ┻━┻", "(・_・)") are built from box-drawing, geometric,
# and CJK punctuation glyphs that sit outside the emoji ranges above, so they
# slip through and TTS reads them as garbage. Two-stage strip: bracketed
# groups containing such glyphs go first (this also removes enclosed ° and _
# that belong to the face), then any leftover glyphs of those classes.
# The degree sign itself is NOT a trigger — "21°C" must survive.
# ಠ/ಥ are Kannada letters that live almost exclusively in kaomoji when they
# appear in the plugin's shipped languages (en/de/fr/es/pt/pl); so do the
# Canadian syllabics used for flexing arms ("ᕦ(ò_ó)ᕤ", gemma-4 2026-10-26).
_KAOMOJI_TRIGGER = "─-◿︰-﹏・･ಠಥ᐀-ᙿ"

_KAOMOJI_GROUP_RE = re.compile(
    rf"[(（\[][^()（）\[\]]*[{_KAOMOJI_TRIGGER}][^()（）\[\]]*[)）\]]"
)

_KAOMOJI_CHAR_RE = re.compile(r"[─-◿︰-﹏᐀-ᙿ]+|[ಠಥ]\s*_\s*[ಠಥ]")

# Faces made of ordinary letters and punctuation: one glyph each side of an
# underscore ("(ò_ó)", "(T_T)", "(-_-)", "(>_<)") or two carets ("(^^)",
# "(^o^)"). Maths such as "(5^2)" has no caret pair and survives.
_KAOMOJI_FACE_RE = re.compile(r"[(（][^\s\w()（）]?[^\s()（）]_[^\s()（）][^\s\w()（）]?[)）]|[(（]\^.?\^[)）]")

# Faces whose tell-tale glyph is an emoji-range symbol ("(⌐‿⌓c)", "(⌐■_■)"),
# a tie ("‿"), a fullwidth tilde ("(‘～`)") or a katakana arm ("ヽ(…)ﾉ"). The
# emoji pass used to run first and take the "⌐", which left "(‿c)" and
# "(‿ wed)" to be spoken (gemma-4, 2026-11-13). Emoji are marked first, so a
# short bracket group with a mark or one of these glyphs goes whole; a long one
# is a sentence aside and keeps its words.
_FACE_MARK = "\ue000"
_FACE_GLYPHS = "\ue000\u203f\u2040\u2054\uff5e\uff61-\uff65\u30fd\u30fe\uff89\u30ce\u30c4"
_SHORT_FACE_GROUP_RE = re.compile(
    rf"[(（][^()（）\[\]]{{0,10}}[{_FACE_GLYPHS}][^()（）\[\]]{{0,10}}[)）]"
)
# "(°o°)": two degree signs and no digit is a face; "(21°C)" is not.
_DEGREE_FACE_RE = re.compile(
    r"[(（][^\d()（）\s]{0,4}°[^\d()（）\s]{0,4}°[^\d()（）\s]{0,4}[)）](?:[oOノﾉ](?=[\s.,!?]|$))?"
)
# The same glyphs left standing alone. Only in a reply in a Latin script:
# Japanese uses "ノ", "ツ" and "～" as letters and punctuation.
_FACE_GLYPH_CHAR_RE = re.compile(rf"[{_FACE_GLYPHS}]+")

# What is left of a face once the part between its arms has gone: "٩۶", "٩ⅴ",
# "⸜⸜". Gemma picks these from all over Unicode, so a list of them never ends
# (2026-11-05, spoken to TTS): a word made only of foreign digits and
# punctuation goes instead. These can be real digits and punctuation in a reply
# written in another script, which keeps them. Ordinary typography stays.
_STRAY_GLYPH_CATEGORIES = frozenset({"Nd", "Nl", "Pd", "Pe", "Pf", "Pi", "Po", "Ps"})
_KEPT_TYPOGRAPHY = frozenset("–—…«»„“”‘’‚‹›¿¡·•§†‰")
_WORD_RE = re.compile(r"(?:(?<=\s)|^)\S+(?=\s|$)")


# Letters shaped for one position in a word ("ﮩ" in "٩(◕ᗜ◕̤)ﮩ", gemma-4 2026-11-08).
# Arabic text doesn't use them, it's written with the plain letters, so finding
# one is what a face looks like. It also counted as a letter of a foreign reply,
# which switched the whole clean-up off, and each reply left "٩ﮩ" behind for the
# next one to copy.
_POSITIONAL_FORMS = ("<initial>", "<medial>", "<final>", "<isolated>")


def _is_positional_form(ch: str) -> bool:
    return unicodedata.decomposition(ch).startswith(_POSITIONAL_FORMS)


def _is_latin_letter(ch: str) -> bool:
    return ch.isalpha() and ord(ch) <= 0x24F


def _mostly_latin(text: str) -> bool:
    """True unless the reply is written in another script. A quoted foreign word
    doesn't change that: "Hello in Arabic is مرحبا"."""
    letters = [ch for ch in text if ch.isalpha() and not _is_positional_form(ch)]
    latin = sum(_is_latin_letter(ch) for ch in letters)
    return latin * 2 >= len(letters)


def _is_face_part(ch: str) -> bool:
    return not ch.isascii() and (unicodedata.category(ch) == "Nd" or _is_positional_form(ch))


def _is_stray_glyph_word(word: str) -> bool:
    word = word.strip(".,!?:;")
    if not word or any(
        ch.isascii() or ch in _KEPT_TYPOGRAPHY or _is_latin_letter(ch) for ch in word
    ):
        return False
    return any(_is_face_part(ch) for ch in word) or all(
        unicodedata.category(ch) in _STRAY_GLYPH_CATEGORIES for ch in word
    )


def _strip_emoji(text: str) -> str:
    """Remove emoji/pictographs/kaomoji. Safe for TTS and voice output."""
    if not text:
        return text
    cleaned = _EMOJI_RE.sub(_FACE_MARK, text)
    latin = _mostly_latin(cleaned)
    if latin:
        cleaned = _SHORT_FACE_GROUP_RE.sub("", cleaned)
        cleaned = _DEGREE_FACE_RE.sub("", cleaned)
    cleaned = cleaned.replace(_FACE_MARK, "")
    cleaned = _KAOMOJI_GROUP_RE.sub("", cleaned)
    cleaned = _KAOMOJI_CHAR_RE.sub("", cleaned)
    cleaned = _KAOMOJI_FACE_RE.sub("", cleaned)
    if latin:
        cleaned = _FACE_GLYPH_CHAR_RE.sub("", cleaned)
        cleaned = _WORD_RE.sub(
            lambda m: "" if _is_stray_glyph_word(m.group()) else m.group(), cleaned
        )
        # The same glyphs joined to a word: "today?٩ﮩ".
        cleaned = "".join(ch for ch in cleaned if not _is_face_part(ch))
    # Collapse residual double-spaces introduced by stripped glyphs.
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()

# Trailing "check X for details" / "you can find more at Y" filler sentences.
# Models love padding factual answers with redirects to external sites; the
# system prompt forbids it but small local models still emit them. Strip them
# out post-hoc to keep replies tight.
_FILLER_CLOSING_RE = re.compile(
    r"(?:^|(?<=[.!?]\s))"
    r"(?:"
    # English patterns
    r"check\s+(?:the\s+|local\s+|specific\s+|out\s+)?"
    r"(?:event\s+)?(?:calendars?|listings?|details?|websites?|sites?|news\s+links?|providers?)"
    r"[^\n]*"
    r"|(?:specific\s+|detailed?\s+|more\s+|further\s+|additional\s+)?"
    r"(?:details?|information|info)\s+(?:can\s+be\s+found|are\s+available|is\s+available)"
    r"[^\n]*"
    r"|(?:you\s+(?:can|may|might|could|should)(?:\s+want\s+to|\s+wish\s+to|\s+like\s+to)?\s+"
    r"(?:check|find|visit|see|refer|consult|browse|explore|consider|look))"
    r"[^\n]*"
    r"|(?:consider\s+(?:checking|visiting|consulting|looking))[^\n]*"
    r"|(?:it(?:'s|\s+is)\s+(?:advisable|recommended|best)\s+to\s+(?:check|visit|consult))[^\n]*"
    r"|for\s+(?:[\w'-]+\s+){0,8}?"
    r"(?:information|info|details?|coverage|listings?|updates?|news)"
    r"[^\n]*"
    r"|(?:visit|refer\s+to|consult|see|check\s+out)\s+(?:the\s+)?"
    r"(?:website|site|page|link|url|provided\s+links?)[^\n]*"
    # German patterns
    r"|weitere\s+informationen[^\n]*"
    r"|f[uü]r\s+(?:weitere|spezifische|detaillierte?|mehr)\s+"
    r"(?:informationen|details?|infos?)[^\n]*"
    r"|schauen\s+sie[^\n]*"
    r"|besuchen\s+sie[^\n]*"
    r"|(?:einzelheiten|details?)\s+(?:finden\s+sie|sind\s+verf[uü]gbar)[^\n]*"
    r")\s*$",
    re.IGNORECASE,
)

# Markdown / formatting tokens that read awfully via TTS or that some
# announce-type integrations parse oddly when present in a single utterance.
_MD_BOLD_RE = re.compile(r"\*\*([^*\n]+?)\*\*")

_MD_ITALIC_RE = re.compile(r"(?<!\*)\*([^*\n]+?)\*(?!\*)")

_MD_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+\.)\s+", re.MULTILINE)

_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+", re.MULTILINE)

def _flatten_for_voice(text: str) -> str:
    """Strip markdown + collapse newlines for voice TTS.

    Multi-line replies with bullets or **bold** read poorly via TTS
    ("asterisk asterisk Title asterisk asterisk") and may interact badly
    with announce-style media routing. Voice-mode replies should be
    plain flowing prose. Idempotent.
    """
    if not text:
        return text
    cleaned = _MD_BOLD_RE.sub(r"\1", text)
    cleaned = _MD_ITALIC_RE.sub(r"\1", cleaned)
    cleaned = _MD_HEADING_RE.sub("", cleaned)
    cleaned = _MD_BULLET_RE.sub("", cleaned)
    # Collapse newlines into sentence breaks
    cleaned = re.sub(r"\n+", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()

# A temperature as a speaker reads it. Some TTS engines spell the scale out
# letter by letter: "78°F" came out as "seventy-eight degrees eff" (PR #5,
# 2026-12-02). Only the letter goes; the engine reads the degree sign itself,
# in its own language and grammar ("22°" is "22 Grad", "2°" is "2 stopnie").
_SCALE_AFTER_SIGN_RE = re.compile(r"(\d°)\s?[CF](?![^\W\d_])")
# "78 degrees F", in the languages the plugin speaks.
_SCALE_AFTER_WORD_RE = re.compile(
    r"(\d\s+(?:degrees?|grad|degr[ée]s?|grados?|graus?|graad|graden"
    r"|stopie[ńn]|stopni[ea]?))\s+[CF](?![^\W\d_])",
    re.IGNORECASE,
)


def _speak_degrees(text: str) -> str:
    """Drop the scale letter from a temperature: "22°C" -> "22°".

    Only for speech: the room already knows its scale, and the history keeps
    it. Idempotent.
    """
    if not text:
        return text
    cleaned = re.sub(r"(\d)\s+°", r"\1°", text)
    cleaned = _SCALE_AFTER_SIGN_RE.sub(r"\1", cleaned)
    return _SCALE_AFTER_WORD_RE.sub(r"\1", cleaned)


def _strip_filler_closing(text: str) -> str:
    """Remove trailing 'check X for details' filler sentences.

    Iterative: a reply may contain two filler sentences in a row.
    Stops after a fixed number of passes so a pathological input
    cannot loop.
    """
    if not text:
        return text
    cleaned = text.strip()
    for _ in range(3):
        new = _FILLER_CLOSING_RE.sub("", cleaned).strip()
        if new == cleaned:
            break
        cleaned = new
    return cleaned


# Sentence boundary for the streaming gate. The trailing sentence is always
# held back so the filler-closing strip can still act on it.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
