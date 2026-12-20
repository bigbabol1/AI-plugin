"""Whose calendar a request is about.

A calendar belongs to a person when its name holds theirs: "Anna's", "Anna",
"Annas Kalender". Everything said to one assistant used to end up in one
calendar, whoever was speaking. Now the calendar named in the request wins,
then the speaker's own, and an unknown speaker is asked.
"""

from __future__ import annotations

import difflib
import re
from typing import Any

from ..i18n import L

Calendar = tuple[str, str]  # (entity_id, name)

_CALENDAR = r"(?:calend[a-zá]*|kalend[a-z]*|agend[a-z]*)"
_OF = r"(?:of|von|van|de|da|do|di|d['’])"
_GENERIC = re.compile(
    rf"^(?:{_CALENDAR}|the|der|die|das|den|dem|le|la|el|o|het|personal|main|default|primary)$"
)


def _first(name: str) -> str:
    return name.split()[0].lower()


def _base(word: str) -> str:
    """The word without a possessive ending written with an apostrophe."""
    return re.sub(r"['’]s?$", "", word.lower())


def _words(text: str) -> list[str]:
    return [_base(w) for w in re.findall(r"[\w'’-]+", text or "")]


def _mentions(text: str, name: str, *, loosely: bool = False) -> bool:
    """True when the text holds this first name, possessive or not.

    ``loosely`` also takes a near miss of speech recognition ("Lena" for
    "Nena"). Short words only count when exact: "and" is close to many names.
    """
    for word in _words(text):
        if word in (name, f"{name}s"):
            return True
        if loosely and min(len(word), len(name)) >= 4 and (
            difflib.SequenceMatcher(None, word, name).ratio() >= 0.75
        ):
            return True
    return False


def _people(hass) -> dict[str, str]:
    """person entity -> first name, lower case."""
    try:
        states = hass.states.async_all("person")
    except Exception:  # noqa: BLE001
        return {}
    found = {}
    for state in states:
        name = state.attributes.get("friendly_name")
        if state.entity_id.startswith("person.") and isinstance(name, str) and name.strip():
            found[state.entity_id] = _first(name)
    return found


class CalendarChoice:
    """The calendars on offer, whose they are, and what was said about them.

    ``context`` is the question the assistant asked last together with the
    request before it, so "Anna's" or "yes" can answer it.
    """

    def __init__(
        self,
        hass,
        calendars: list[Calendar],
        arguments: dict[str, Any],
        *,
        speaker: str | None = None,
        user_message: str | None = None,
        context: str = "",
        language: str | None = None,
    ) -> None:
        self.calendars = calendars
        self._message = user_message or ""
        self._said = f"{self._message} {context}".strip() if self._message else ""
        self._lang = (language or "en").split("-")[0].lower()
        self._wanted = str(arguments.get("calendar") or "").strip().lower()
        people = _people(hass)
        self._owner: dict[str, tuple[str, str]] = {}  # entity_id -> (person, first name)
        for entity_id, name in calendars:
            owners = [(pid, first) for pid, first in people.items() if _mentions(name, first)]
            if len(owners) == 1:
                self._owner[entity_id] = owners[0]
        self.own = [c for c in calendars if speaker and self._person(c) == speaker]
        self.shared = [c for c in calendars if c[0] not in self._owner]
        self.others = [c for c in calendars if c not in self.own and c not in self.shared]
        self.speaker = speaker

    def _person(self, calendar: Calendar) -> str | None:
        return self._owner.get(calendar[0], (None, ""))[0]

    @property
    def first_person(self) -> bool:
        """'my calendar', 'do I have anything': the speaker asks for their own."""
        return any(rx.search(self._message) for rx in L.pattern_list("first_person", self._lang))

    def _says_my_calendar(self) -> bool:
        return any(
            re.match(rf"\s+(?:\w+\s+)?{_CALENDAR}\b", self._message[m.end():], re.IGNORECASE)
            for rx in L.pattern_list("first_person", self._lang)
            for m in rx.finditer(self._message)
        )

    def named(self) -> list[Calendar]:
        """The calendars the user named; empty when none was.

        The model fills in 'calendar' from earlier replies ("Added to Anna's")
        too, so another person's calendar only counts when their name was said.
        """
        for calendar in self.others + self.own:
            first = re.escape(self._owner[calendar[0]][1])
            if re.search(
                rf"(?<!\w){first}(?:['’]?s|['’])?\s+{_CALENDAR}\b"
                rf"|\b{_CALENDAR}\s+{_OF}\s*{first}(?!\w)",
                self._message,
                re.IGNORECASE,
            ):
                return [calendar]
        if not self._wanted:
            return []
        found = [c for c in self.calendars if self._wanted in c[1].lower() or self._wanted == c[0]]
        if not found:
            found = [
                c for c in self.calendars
                if c[0] in self._owner
                and _mentions(self._wanted, self._owner[c[0]][1], loosely=True)
            ]
        if self._says_my_calendar():  # "put Anna's birthday on my calendar"
            return [c for c in found if c not in self.others]
        return [
            c for c in found
            if c not in self.others
            or not self._said
            or _mentions(self._said, self._owner[c[0]][1], loosely=True)
        ]

    def unknown_name(self) -> str | None:
        """A calendar the user asked for that does not exist, as they said it."""
        if not self._wanted or self.named():
            return None
        if any(self._wanted in c[1].lower() for c in self.calendars):
            return None  # one that exists, filled in by the model
        own = [w for w in _words(self._wanted) if not _GENERIC.match(w)]
        own = [
            w for w in own
            if not any(rx.fullmatch(w) for rx in L.pattern_list("first_person", self._lang))
        ]
        if not own or (self._message and not set(own) & set(_words(self._message))):
            return None
        return self._wanted

    def for_new_event(self) -> list[Calendar]:
        """Where a new event goes; more than one means the user is asked."""
        if len(self.calendars) < 2:
            return self.calendars
        if named := self.named():
            return named
        if self.unknown_name():
            return self.calendars
        if self.own:
            return self.own
        if self.speaker and self.shared:
            return self.shared
        return self.calendars

    def for_removing(self) -> tuple[list[Calendar], list[Calendar]]:
        """(where to look, where an event is only pointed out)."""
        if named := self.named():
            return named, []
        if self.own:
            return self.own + self.shared, self.others
        return self.calendars, []

    def for_reading(self) -> list[Calendar]:
        """All of them, unless the speaker asked for one or for their own."""
        if named := self.named():
            return named
        if self.own and self.first_person and not self.unknown_name():
            return [c for c in self.calendars if c not in self.others]
        return self.calendars

    def whose_is_unclear(self) -> bool:
        """The speaker asked for their own, and nobody knows who that is."""
        return (
            self.speaker is None
            and self.first_person
            and len({p for p, _ in self._owner.values()}) > 1
            and not self.named()
        )
