"""Native persistent memory tool for AI Plugin.

Stores user-defined facts in a JSON file inside the HA config directory.
No external dependencies — works out of the box.

Storage: <config_dir>/.ai_plugin_memory_<user_id>.json  (per HA user)
         <config_dir>/.ai_plugin_memory_anonymous.json  (unauthenticated)
Format:  {"facts": ["fact 1", "fact 2", ...]}

Tools exposed to the LLM:
  remember(fact)  — add a fact
  recall()        — list all stored facts
  forget(fact)    — remove a fact (case-insensitive substring match)
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from ..i18n import L, SUPPORTED_LANGS

_LOGGER = logging.getLogger(__name__)
_FILE_PREFIX = ".ai_plugin_memory_"


def _memory_path(config_dir: str, user_id: str | None) -> str:
    """Return the memory file path for the given user (or anonymous)."""
    suffix = user_id if user_id else "anonymous"
    return os.path.join(config_dir, f"{_FILE_PREFIX}{suffix}.json")


_STOPWORDS_EN = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "is", "are",
    "was", "were", "be", "been", "do", "does", "did", "have", "has", "had",
    "i", "my", "me", "you", "your", "he", "she", "it", "we", "they", "them",
    "this", "that", "these", "those", "for", "with", "from", "as", "by",
    "user", "fact", "user's", "always", "forget", "remember", "please",
    "what", "who", "where", "when", "why", "how",
}
_STOPWORDS_DE = {
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem",
    "und", "oder", "ist", "sind", "war", "waren", "sein", "habe", "hat", "hatte",
    "ich", "mein", "meine", "meinem", "du", "dein", "deine", "er", "sie", "es",
    "wir", "ihr", "diese", "dieser", "dieses", "von", "zu", "an", "auf",
    "mit", "für", "durch", "trinke", "esse", "mag", "name", "frau", "mann",
    "vergiss", "merk", "dir", "dass", "bitte", "nicht", "kein", "keine",
    "wie", "wer", "wo", "wann", "warum",
}
_STOPWORDS = _STOPWORDS_EN | _STOPWORDS_DE


def _detect_lang(text: str) -> str:
    """Crude lang detect from stopword presence. Returns 'de'|'en'|'unknown'."""
    import re  # noqa: PLC0415
    toks = {t for t in re.findall(r"\w+", text.lower()) if len(t) >= 2}
    de_hits = len(toks & _STOPWORDS_DE)
    en_hits = len(toks & _STOPWORDS_EN)
    if de_hits > en_hits and de_hits >= 1:
        return "de"
    if en_hits > de_hits and en_hits >= 1:
        return "en"
    return "unknown"


def _tokens(text: str) -> set[str]:
    import re  # noqa: PLC0415
    out = set()
    for tok in re.findall(r"\w+", text.lower()):
        if len(tok) >= 3 and tok not in _STOPWORDS:
            out.add(tok)
    return out


def _fuzzy_overlap(needle: str, haystack: str) -> bool:
    """True if needle and haystack share a non-trivial token, OR substring matches.

    Used as a sanity check when forget(index=N, fact='...') is called: prevents
    the LLM from removing an arbitrary fact when the user-supplied keyword has
    nothing to do with the indexed entry (e.g. user says 'forget Ferrari' and
    LLM picks index=1 which is 'KL is short for Kuala Lumpur' — no overlap).
    """
    if not needle.strip():
        return True
    if needle.lower() in haystack.lower():
        return True
    return bool(_tokens(needle) & _tokens(haystack))

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "remember",
            "description": (
                "Save a fact to persistent memory so it can be recalled in future "
                "conversations. Use this only when the user explicitly asks you to "
                "remember something (e.g. preferences, names, routines)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {
                        "type": "string",
                        "description": "The fact to remember, written as a short statement.",
                    }
                },
                "required": ["fact"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall",
            "description": (
                "Retrieve all facts stored in persistent memory. Call this at the start "
                "of a conversation or whenever you need to remember what the user has "
                "told you in the past."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "forget",
            "description": (
                "Remove a previously stored fact from persistent memory. ALWAYS "
                "pass BOTH arguments: 'index' (the 1-based position from the "
                "[USER FACTS] block or recall output — language-independent) AND "
                "'fact' (a keyword copied verbatim from the user's request; the "
                "call is rejected without it). Only when no index is known, "
                "'fact' alone falls back to a substring match."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "index": {
                        "type": "integer",
                        "description": (
                            "1-based index of the fact to remove, as shown in the "
                            "[USER FACTS] block or recall output. Preferred."
                        ),
                    },
                    "fact": {
                        "type": "string",
                        "description": (
                            "A short keyword from the fact you intend to remove "
                            "(in any language). When 'index' is set, this is "
                            "used as a sanity check — it must overlap the stored "
                            "text at index N or the call is rejected. When "
                            "'index' is unset, used as a substring match."
                        ),
                    },
                },
                "required": ["fact"],
            },
        },
    },
]

def asks_to_remember(message: str, lang: str) -> bool:
    """True unless the message is clearly no request to remember anything.

    A fact is stored only on an explicit request: a misheard "I live in Utah"
    must not become a fact. The request can be in any language we have patterns
    for, since the words need not match the pipeline's. A language without
    patterns cannot be judged, so the model decides there.
    """
    if lang not in SUPPORTED_LANGS:
        return True
    text = message.lower()
    return any(
        rx.search(text)
        for code in SUPPORTED_LANGS
        for rx in L.pattern_list("remember_request", code)
    )


def claims_saved(reply: str) -> bool:
    """True when a reply says a fact was saved, in any language we have."""
    text = (reply or "").strip().lower()
    return any(
        rx.search(text)
        for code in SUPPORTED_LANGS
        for rx in L.pattern_list("saved_claim", code)
    )


_THE_USER_RE = re.compile(r"\bthe (?:user|speaker)(?:'s|’s)?(?=\W|$)", re.IGNORECASE)
_BARE_USER_POSS_RE = re.compile(r"\buser(?:'s|’s)(?=\W|$)", re.IGNORECASE)
_I_FIXED = (
    (re.compile(r"\b(?:I am|I'm|I’m)\b"), "{n} is"),
    (re.compile(r"\b(?:I have|I've|I’ve)\b"), "{n} has"),
    (re.compile(r"\bI don't\b|\bI don’t\b"), "{n} doesn't"),
    (re.compile(r"\bI do not\b"), "{n} does not"),
    (re.compile(r"\bI'd\b|\bI’d\b"), "{n} would"),
    (re.compile(r"\bI'll\b|\bI’ll\b"), "{n} will"),
)
_I_VERB_RE = re.compile(
    r"\bI((?:\s+(?:always|usually|often|never|also|really|sometimes|only|still))*)"
    r"\s+([A-Za-z]+)\b"
)
# Words after "I" that keep their form: "I was", "I can", "I didn't".
_KEEP_AFTER_I = {
    "was", "can", "could", "will", "would", "should", "must", "might", "may",
    "did", "didn't", "cannot", "can't", "won't", "wouldn't", "shouldn't",
    "couldn't", "used", "had", "need", "ought",
}
_IRREGULAR = {"have": "has", "do": "does", "go": "goes", "be": "is", "am": "is"}
_MY_RE = re.compile(r"\b(?:my|mine)\b", re.IGNORECASE)
_ME_RE = re.compile(r"\bme\b", re.IGNORECASE)
_MYSELF_RE = re.compile(r"\bmyself\b", re.IGNORECASE)


def _third_person(verb: str) -> str:
    low = verb.lower()
    if low in _KEEP_AFTER_I:
        return verb
    if low in _IRREGULAR:
        return _IRREGULAR[low]
    if low.endswith(("s", "sh", "ch", "x", "z", "o")):
        return verb + "es"
    if len(low) > 1 and low.endswith("y") and low[-2] not in "aeiou":
        return verb[:-1] + "ies"
    return verb + "s"


def name_the_speaker(fact: str, name: str, lang: str = "en") -> str:
    """Write a fact about the speaker with their name instead of "the user".

    Two people share a home: "the user likes pop" said nothing about whose
    fact it is once read anywhere but that person's own store, and a voice
    taken for the wrong person applied it silently. "the user" becomes the
    name in any language; I, my and me only in English, where the verb can
    be put in the third person ("I like tea" -> "Anna likes tea").
    """
    name = (name or "").strip()
    if not fact or not name:
        return fact
    text = _THE_USER_RE.sub(
        lambda m: f"{name}'s" if m.group(0).lower().endswith(("'s", "’s")) else name,
        fact,
    )
    text = _BARE_USER_POSS_RE.sub(f"{name}'s", text)
    if lang.split("-")[0].lower() != "en" or _detect_lang(text) == "de":
        return text
    for rx, repl in _I_FIXED:
        text = rx.sub(repl.format(n=name), text)
    text = _I_VERB_RE.sub(
        lambda m: f"{name}{m.group(1)} {_third_person(m.group(2))}", text
    )
    text = _MYSELF_RE.sub("themselves", text)
    text = _MY_RE.sub(f"{name}'s", text)
    return _ME_RE.sub(name, text)


TOOL_NAMES = {"remember", "recall", "forget"}
# The ones that change what is stored.
WRITE_TOOL_NAMES = {"remember", "forget"}


class MemoryTool:
    """Reads and writes per-user persistent memory files."""

    def __init__(self, config_dir: str) -> None:
        self._config_dir = config_dir

    # ── public ───────────────────────────────────────────────────────────────

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        user_id: str | None = None,
        user_message: str = "",
    ) -> str:
        """Dispatch to the correct memory operation. Never raises."""
        path = _memory_path(self._config_dir, user_id)
        try:
            if name == "remember":
                return await self._remember(arguments.get("fact", "").strip(), path)
            if name == "recall":
                return await self._recall(path)
            if name == "forget":
                index = arguments.get("index")
                fact = (arguments.get("fact") or "").strip()
                return await self._forget(fact, path, index, user_message)
            return f"[Unknown memory tool: {name!r}]"
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("AI Plugin memory tool %r failed: %s", name, exc)
            return f"[Memory error: {exc}]"

    # ── private ───────────────────────────────────────────────────────────────

    @staticmethod
    def _load(path: str) -> list[str]:
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            return list(data.get("facts", []))
        except FileNotFoundError:
            return []
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("AI Plugin memory: could not read %s: %s", path, exc)
            return []

    @staticmethod
    def _save(path: str, facts: list[str]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"facts": facts}, f, ensure_ascii=False, indent=2)

    async def _remember(self, fact: str, path: str) -> str:
        if not fact:
            return "Nothing to remember — fact was empty."
        import asyncio  # noqa: PLC0415
        loop = asyncio.get_running_loop()
        facts = await loop.run_in_executor(None, self._load, path)
        if fact.lower() not in (f.lower() for f in facts):
            facts.append(fact)
            await loop.run_in_executor(None, self._save, path, facts)
        return f"Remembered: {fact}"

    async def _recall(self, path: str) -> str:
        import asyncio  # noqa: PLC0415
        facts = await asyncio.get_running_loop().run_in_executor(None, self._load, path)
        if not facts:
            return "No facts stored yet."
        numbered = "\n".join(f"{i}. {f}" for i, f in enumerate(facts, 1))
        return f"Stored memories:\n{numbered}"

    async def _forget(
        self,
        fact: str,
        path: str,
        index: Any = None,
        user_message: str = "",
    ) -> str:
        import asyncio  # noqa: PLC0415
        loop = asyncio.get_running_loop()
        facts = await loop.run_in_executor(None, self._load, path)
        _LOGGER.info(
            "AI Plugin memory forget called: index=%r fact=%r user_msg=%r stored=%d",
            index, fact, user_message, len(facts),
        )

        # Anti-hallucination guard: when fact is supplied, it must trace back
        # to the user's actual request (substring/token overlap with
        # user_message). This catches the LLM lifting a keyword out of the
        # [USER FACTS] block after the user asked about something unrelated
        # (e.g. user says "forget Ferrari", LLM passes fact="KL" to satisfy a
        # naive substring check). Cross-language forget keeps working: the
        # LLM can pass the user's keyword as-is (e.g. fact="Kaffee" on a
        # message asking to forget coffee) and the index points to the
        # correct stored fact even when stored in another language.
        if user_message and fact and not _fuzzy_overlap(fact, user_message):
            # "Tell the user it is not stored" made "Bitte lösche diese Info
            # wieder." answer that a stored fact was not there (2026-11-03).
            _LOGGER.info(
                "AI Plugin memory forget refused: fact %r not in user message %r",
                fact, user_message,
            )
            return (
                f"[Not removed: the request did not name '{fact}', so nothing "
                "was changed. Do not say whether it is stored. Ask the user to "
                "say which fact to forget.]"
            )

        if index is not None:
            try:
                idx = int(index)
            except (TypeError, ValueError):
                return f"Invalid index '{index}'. Use a 1-based number."
            if idx < 1 or idx > len(facts):
                return (
                    f"No fact at index {idx}. Stored facts are 1..{len(facts)}; "
                    "call recall to see the current list."
                )
            target = facts[idx - 1]
            # Require LLM to supply 'fact' arg so the user_message guard above
            # has something to verify. Without it, the model can pass an
            # arbitrary index based on a hallucinated user request.
            if not fact and user_message:
                _LOGGER.info(
                    "AI Plugin memory forget refused: index %d given without fact arg",
                    idx,
                )
                return (
                    "Refusing to forget without a 'fact' keyword. Pass "
                    "fact: '<keyword copied verbatim from the user's message>' "
                    "alongside index so the call can be validated."
                )
            # When user msg and stored fact are in the same detected language,
            # require fact (which we already verified came from the user msg)
            # to also overlap the stored entry. Cross-language pairs skip this
            # check because tokens won't match (e.g. "Kaffee" vs "coffee").
            if user_message:
                lang_user = _detect_lang(user_message)
                lang_stored = _detect_lang(target)
                if (
                    lang_user != "unknown"
                    and lang_stored != "unknown"
                    and lang_user == lang_stored
                    and not _fuzzy_overlap(fact, target)
                ):
                    _LOGGER.info(
                        "AI Plugin memory forget refused: fact %r does not match stored %r (same lang %s)",
                        fact, target, lang_user,
                    )
                    return (
                        f"Refusing to forget index {idx} ({target!r}) — the "
                        f"keyword '{fact}' from the user's request does not "
                        "appear in that stored fact. Tell the user that fact "
                        "is not stored."
                    )
            removed_fact = facts.pop(idx - 1)
            await loop.run_in_executor(None, self._save, path, facts)
            return f"Forgotten: {removed_fact}"

        if not fact:
            return "Nothing to forget — provide an index or fact substring."
        needle = fact.lower()
        original_len = len(facts)
        facts = [f for f in facts if needle not in f.lower()]
        removed = original_len - len(facts)
        if removed:
            await loop.run_in_executor(None, self._save, path, facts)
            return f"Forgotten {removed} fact(s) matching '{fact}'."
        return f"No stored fact matched '{fact}'."
