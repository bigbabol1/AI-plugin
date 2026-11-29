"""A short answer to "Which device do you mean?" finishes the command.

"Turn off bed right" came back from speech recognition as "Turn off
backlight." The search found nothing and the model asked which device was
meant. The answer, "Bed right?", then reached the model as a message of its
own, and it asked "I'm not sure what you mean by bed right, could you please
clarify?" with no tool call (2026-11-27), although "Turn off bed right."
alone switches the right bed light off.

So when a command acted on nothing and the name the model looked up is in
the command and found nothing, the next short answer takes that name's
place (the model says so as "Which one do you mean?" one time and "I
couldn't find a device named backlight." the next, so the reply's wording
is not the test): "Turn off backlight." and "Bed right?" make "Turn off bed
right." That turn then runs like any spoken command.
"""

from __future__ import annotations

import json
import re
from typing import Any

_WORD_RE = re.compile(r"[\w'’]+")
# "Bed right." or "The one by the window": an answer, not a new request.
_MAX_ANSWER_WORDS = 4
# The tools that look a device up by the name the user said, and the argument
# that carries it.
_LOOKUP_ARGS = {
    "search_entities": "query",
    "get_entity": "name_or_id",
}
# A yes, a no or an okay is no device name.
_NOT_A_NAME_RE = re.compile(
    r"^(?:yes|yeah|yep|no|nope|ok(?:ay)?|sure|thanks?|thank\s+you|"
    r"ja|nein|nee|doch|danke|"
    r"oui|non|merci|sí|si|gracias|"
    r"tak|nie|sim|não|nao|obrigad[oa])$",
    re.IGNORECASE,
)
# What the lookup tools answer when the name finds nothing.
_MISS_MARKERS = ("no match for", "no matches for", "no entity matches", "no results")
_EDGE_RE = re.compile(r"^[\s,.!?…¿¡]+|[\s,.!?…]+$")


def _arguments(call: dict[str, Any]) -> dict[str, Any]:
    raw = (call.get("function") or {}).get("arguments")
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def searched_name(message: str, tool_msgs: list[dict]) -> str | None:
    """The longest name the user said that the model looked up and found
    nothing for, or None."""
    said = (message or "").casefold()
    asked: dict[str, str] = {}  # tool call id -> the name looked up
    found: list[str] = []
    for msg in tool_msgs or []:
        if msg.get("role") == "tool":
            name = asked.pop(str(msg.get("tool_call_id")), None)
            content = str(msg.get("content") or "").lower()
            if name is not None and any(m in content for m in _MISS_MARKERS):
                found.append(name)
            continue
        for call in msg.get("tool_calls") or []:
            arg = _LOOKUP_ARGS.get((call.get("function") or {}).get("name"))
            if arg is None:
                continue
            value = _arguments(call).get(arg)
            if isinstance(value, str) and value.strip() and value.strip().casefold() in said:
                asked[str(call.get("id"))] = value.strip()
    return max(found, key=len) if found else None


def as_device_request(message: str, command: str, name: str) -> str:
    """``command`` with ``name`` replaced by the device ``message`` names, or
    ``message`` unchanged when it is no such answer."""
    answer = _EDGE_RE.sub("", message or "")
    words = _WORD_RE.findall(answer)
    if not words or len(words) > _MAX_ANSWER_WORDS:
        return message
    if _NOT_A_NAME_RE.match(answer):
        return message
    if answer.casefold() == name.casefold():
        return message
    pattern = re.compile(re.escape(name), re.IGNORECASE)
    if not pattern.search(command):
        return message
    return pattern.sub(lambda _m: answer, command, count=1)
