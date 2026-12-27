"""What "tell me when the printer is done" waits for: one device, one event.

The model gives the device as the user said it and one of a few events. Which
entity that is and what its state has to read is decided here, among the
devices exposed to Assist only.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

FINISHED = "finished"
ABOVE = "above"
BELOW = "below"
EVENTS = (
    FINISHED, "on", "off", "open", "closed", "locked", "unlocked", ABOVE, BELOW,
)
NUMBER_EVENTS = (ABOVE, BELOW)
# A value that only brushes the mark, and a remaining time that reads 0 for a
# moment while a device reconnects, are not the event: it has to hold this long.
SETTLE_S = 10.0
_SETTLING = (FINISHED, *NUMBER_EVENTS)

NO_READING = (None, "", "unknown", "unavailable")
_DURATION_UNITS = ("s", "min", "h", "d")
# How status sensors of printers, washers, dishwashers and vacuums say that the
# job is over. Compared with "_" and "-" as spaces.
_FINISHED_STATES = frozenset({
    "finish", "finished", "done", "complete", "completed", "end", "ended",
    "idle", "standby", "docked", "off", "ready", "program finished", "cycle complete",
    "fertig", "beendet",
})
_OPENING_CLASSES = ("door", "garage_door", "opening", "window")
_COVERS = ("cover", "valve")
_ON_OFF = (
    "switch", "light", "fan", "input_boolean", "binary_sensor", "climate",
    "media_player", "humidifier", "siren", "water_heater", "remote", "vacuum",
)
# States of these that are neither "off" nor a missing reading count as on.
_OFF_STATES = ("off", "standby", "docked")

_WORD_RE = re.compile(r"\w+")
_ENDING_RE = re.compile(r"(?:ers|er|ing|s)$")
_STATUS_NAME_RE = re.compile(r"status|state|phase|stage|program|zustand|cycle|job")
_FILLER = frozenset({
    "the", "my", "our", "a", "an", "of", "in", "der", "die", "das", "den", "dem",
    "mein", "meine", "unser", "unsere", "im", "le", "la", "les", "mon", "ma", "el",
    "los", "las", "mi", "o", "os", "as", "meu", "minha", "de", "het", "mijn",
})


@dataclass(frozen=True)
class Found:
    """One device that can have the event, with its present state."""

    entity_id: str
    name: str
    words: str


def is_event(event: Any) -> bool:
    return event in EVENTS


def settle_seconds(event: str) -> float:
    return SETTLE_S if event in _SETTLING else 0.0


def _as_words(raw: Any) -> str:
    return re.sub(r"[_-]+", " ", str(raw)).casefold().strip()


def _number(state: Any) -> float | None:
    raw = state.state
    if state.entity_id.startswith(("climate.", "water_heater.")):
        raw = state.attributes.get("current_temperature")
    elif state.entity_id.startswith("humidifier."):
        raw = state.attributes.get("current_humidity")
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _is_remaining_time(state: Any) -> bool:
    """A countdown, not a run time that only grows."""
    attrs = state.attributes
    return (
        attrs.get("device_class") == "duration"
        and attrs.get("unit_of_measurement") in _DURATION_UNITS
        and attrs.get("state_class") not in ("total", "total_increasing")
    )


def _reports_a_job(state: Any) -> bool:
    """A status text that can say a job is over, not just any text sensor."""
    options = state.attributes.get("options")
    if state.attributes.get("device_class") == "enum" and options:
        return any(_as_words(o) in _FINISHED_STATES for o in options)
    if state.attributes.get("unit_of_measurement") or _number(state) is not None:
        return False
    if state.attributes.get("device_class") not in (None, "enum"):
        return False
    names = f"{state.entity_id} {state.attributes.get('friendly_name') or ''}"
    return _STATUS_NAME_RE.search(names.casefold()) is not None


def can_have(state: Any, event: str) -> bool:
    """True when this entity can tell that ``event`` happened."""
    domain = state.entity_id.split(".", 1)[0]
    device_class = state.attributes.get("device_class")
    if event == FINISHED:
        if domain == "sensor":
            return _is_remaining_time(state) or _reports_a_job(state)
        return domain in ("vacuum", "lawn_mower") or (
            domain == "binary_sensor" and device_class == "running"
        )
    if event in ("open", "closed"):
        return domain in _COVERS or (
            domain == "binary_sensor" and device_class in _OPENING_CLASSES
        )
    if event in ("locked", "unlocked"):
        return domain == "lock"
    if event in ("on", "off"):
        return domain in _ON_OFF and device_class not in _OPENING_CLASSES
    if event in NUMBER_EVENTS:
        return domain in ("climate", "water_heater", "humidifier") or (
            domain in ("sensor", "number", "input_number")
            and bool(state.attributes.get("unit_of_measurement"))
        )
    return False


def has_happened(state: Any, event: str, value: float | None = None) -> bool | None:
    """Whether the state is what the alert waits for; None without a reading."""
    if state is None or state.state in NO_READING:
        return None
    raw = str(state.state).casefold()
    if event in NUMBER_EVENTS:
        number = _number(state)
        if number is None or value is None:
            return None
        return number > value if event == ABOVE else number < value
    if event == FINISHED:
        if _is_remaining_time(state):
            left = _number(state)
            return None if left is None else left <= 0
        return _as_words(raw) in _FINISHED_STATES
    if event in ("open", "closed"):
        if state.entity_id.startswith("binary_sensor."):
            return raw == ("on" if event == "open" else "off")
        # A cover still moving is neither.
        return raw == event
    if event in ("locked", "unlocked"):
        # A lock that also opens the latch reads "open" when it is unlocked.
        return raw == event or (event == "unlocked" and raw == "open")
    if event == "off":
        return raw in _OFF_STATES
    if event == "on":
        return raw not in _OFF_STATES
    return None


def name_stems(name: str) -> list[str]:
    """'the printer' and 'printing' both give 'print', 'Drucker' gives 'druck'."""
    stems = []
    for word in _WORD_RE.findall((name or "").casefold()):
        if word in _FILLER or len(word) < 2:
            continue
        stem = _ENDING_RE.sub("", word)
        stems.append(stem if len(stem) >= 4 else word)
    return stems


def _entity_words(hass, state: Any) -> tuple[str, str]:
    """The entity's spoken name, and every name it, its device and room go by."""
    from homeassistant.helpers import (  # noqa: PLC0415
        area_registry as ar,
        device_registry as dr,
        entity_registry as er,
    )

    name = str(state.attributes.get("friendly_name") or state.entity_id)
    words = [state.entity_id.replace("_", " "), name]
    entry = er.async_get(hass).async_get(state.entity_id)
    if entry is not None:
        words += [str(a) for a in (entry.aliases or ()) if isinstance(a, str)]
        words += [n for n in (entry.name, entry.original_name) if isinstance(n, str)]
        area_id = entry.area_id
        device = dr.async_get(hass).async_get(entry.device_id) if entry.device_id else None
        if device is not None:
            words += [n for n in (device.name_by_user, device.name) if isinstance(n, str)]
            area_id = area_id or device.area_id
        area = ar.async_get(hass).async_get_area(area_id) if area_id else None
        if area is not None:
            words.append(str(area.name))
            words += [a for a in (area.aliases or ()) if isinstance(a, str)]
    return name, " ".join(words).casefold()


def candidates(hass, event: str, is_exposed: Callable[[str], bool]) -> list[Found]:
    """Every exposed device that can have ``event``."""
    found = []
    for state in hass.states.async_all():
        if can_have(state, event) and is_exposed(state.entity_id):
            name, words = _entity_words(hass, state)
            found.append(Found(state.entity_id, name, words))
    return sorted(found, key=lambda f: f.entity_id)


def matching(device: str, among: list[Found]) -> list[Found]:
    """Those meant by a spoken name: an exact name wins, else every word of the
    name must be in what the device is called."""
    wanted = " ".join((device or "").casefold().split()).strip(" .,'\"")
    exact = [f for f in among if wanted in (f.entity_id, f.name.casefold())]
    if exact:
        return exact
    stems = name_stems(wanted)
    # "3D printer" is also the printer whose sensors are named "P1S printer".
    longer = [s for s in stems if len(s) > 2 and not any(c.isdigit() for c in s)]
    # Whole words first: "printer" is the printer, not the "3D printed light".
    said = [w for w in _WORD_RE.findall(wanted) if w not in _FILLER]
    for parts in (said, stems, longer):
        found = [f for f in among if parts and all(p in f.words for p in parts)]
        if found:
            return found
    return []


def best_for_finished(hass, found: list[Found]) -> list[Found]:
    """One device often has several entities that tell when it is done: its
    remaining time is the plainest. More than one of the best kind stays."""
    def rank(f: Found) -> int:
        state = hass.states.get(f.entity_id)
        if state is not None and _is_remaining_time(state):
            return 0
        return 2 if f.entity_id.startswith("sensor.") else 1

    if not found:
        return []
    top = min(rank(f) for f in found)
    return [f for f in found if rank(f) == top]


def describe(name: str, event: str, value: float | None) -> str:
    """'3D printer is finished', 'Hall temperature is below 18'."""
    if event in NUMBER_EVENTS:
        return f"{name} is {event} {value:g}"
    return f"{name} is {event}"
