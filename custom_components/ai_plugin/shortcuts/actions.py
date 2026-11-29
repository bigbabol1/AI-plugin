"""Turning ONE named device on or off, in any shipped language.

The per-language action_on / action_off / action_open / action_close
patterns live in i18n; this module resolves the captured device name to a
single exposed entity and calls the service.
"""

from __future__ import annotations

import logging
import re

from homeassistant.core import Context, HomeAssistant

from ..device_words import COMMON_WORDS, has_phrase, named_in, without_phrases, words
from ..i18n import L
from . import registry
from .registry import _caller_area_id, _entry_area_id, dr, er

_LOGGER = logging.getLogger(__name__)

# ── On/off shortcut for a single named device (all i18n languages) ─────────────

# HassTurnOn-equivalent domains a deterministic on/off may actuate.
_ACTION_DOMAINS = ("switch", "light", "fan", "input_boolean", "humidifier", "siren")

# The written confirmation for each service, where nobody sees the change.
_CONFIRM_KEYS = {
    "turn_on": "action_done_on",
    "turn_off": "action_done_off",
    "open_cover": "action_done_open",
    "close_cover": "action_done_close",
}

def _resolve_named_entity(
    hass: HomeAssistant,
    name: str,
    *,
    device_id: str | None = None,
    domains: tuple[str, ...] = _ACTION_DOMAINS,
) -> str | None:
    """Resolve a spoken device name to ONE exposed, actuatable entity_id.

    Matches name / original_name / aliases / friendly_name (exact first,
    then whole words), restricted to exposed entities in ``domains``.
    When the match is ambiguous, the caller's area breaks the tie; if it
    still can't, returns None so the LLM can disambiguate rather than the
    shortcut actuating the wrong device.
    """
    needle = name.strip().lower().strip(".?!,")
    if not needle:
        return None
    ent_reg = er.async_get(hass)
    dev_reg = dr.async_get(hass)
    caller = _caller_area_id(hass, device_id)

    # A partial match must be on whole words: speech-to-text's "Turn the back on."
    # reached a lamp named "Backup Lamp" in another room (2026-11-03). Fragments still
    # count towards ambiguity, so "Lampe" stays a question for the model rather than
    # meaning the one lamp with that as a separate word.
    word_match = re.compile(rf"\b{re.escape(needle)}\b")
    exact: list[tuple[str, str | None]] = []
    substr: list[tuple[str, str | None]] = []
    whole_word: set[str] = set()
    for eid, entry in ent_reg.entities.items():
        if eid.split(".", 1)[0] not in domains:
            continue
        if not registry.is_exposed(hass, eid):
            continue
        raw = [entry.name, entry.original_name, *(entry.aliases or ())]
        st = hass.states.get(eid)
        if st:
            raw.append(st.attributes.get("friendly_name"))
        # entry.name can be a non-str sentinel (HA ComputedNameType) and
        # state attributes are arbitrary types — keep only real strings.
        cands = [c.lower() for c in raw if isinstance(c, str) and c]
        if not cands:
            continue
        area = _entry_area_id(hass, entry, dev_reg)
        if needle in cands:
            exact.append((eid, area))
        elif any(needle in c for c in cands):
            substr.append((eid, area))
            if any(word_match.search(c) for c in cands):
                whole_word.add(eid)

    for pool, allowed in ((exact, None), (substr, whole_word)):
        if not pool:
            continue
        winner = None
        if len(pool) == 1:
            winner = pool[0][0]
        elif caller:
            same = [eid for eid, area in pool if area == caller]
            if len(same) == 1:
                winner = same[0]
        if winner is not None and (allowed is None or winner in allowed):
            return winner
        return None  # ambiguous, or only a fragment → fall through to the LLM
    return _named_by_words_in_room(hass, needle, caller, domains)


def _named_by_words_in_room(
    hass: HomeAssistant, name: str, caller: str | None, domains: tuple[str, ...]
) -> str | None:
    """The one device in the caller's room (or a room the name mentions)
    that the rest of a mangled name points to, else None.

    "Switch off the left one" (for "bed left") matched no name, and the model
    then switched off the room's main light (2026-11-28). "left" is a word of
    only one lamp's alias there. One device must score highest, or the model
    decides."""
    from homeassistant.helpers import area_registry as ar  # noqa: PLC0415

    area_id, room_words = caller, []
    for area in ar.async_get(hass).async_list_areas():
        labels = [area.name, *(getattr(area, "aliases", None) or ())]
        if any(isinstance(lb, str) and has_phrase(name, lb) for lb in labels):
            area_id = area.id
            room_words = [lb for lb in labels if isinstance(lb, str)]
            break
    if not area_id:
        return None
    if not room_words:
        area = ar.async_get(hass).async_get_area(area_id)
        if area is not None:
            room_words = [area.name, *(getattr(area, "aliases", None) or ())]
    ent_reg = er.async_get(hass)
    dev_reg = dr.async_get(hass)
    names: dict[str, list] = {}
    for eid, entry in ent_reg.entities.items():
        if eid.split(".", 1)[0] not in domains or not registry.is_exposed(hass, eid):
            continue
        if _entry_area_id(hass, entry, dev_reg) != area_id:
            continue
        st = hass.states.get(eid)
        names[eid] = [
            entry.name, entry.original_name, *(entry.aliases or ()),
            st.attributes.get("friendly_name") if st else None,
        ]
    rooms = [r for r in room_words if isinstance(r, str)]
    picked = named_in(names, name, rooms)
    if len(picked) != 1:
        return None
    # Every word left must be the device's: "the coffee machine" is not the
    # "Coffee corner light", and stays with the model.
    left = words(without_phrases(name, rooms)) - COMMON_WORDS
    own: set[str] = set()
    for label in names[picked[0]]:
        if isinstance(label, str) and label:
            own |= words(label)
    return picked[0] if left <= own else None

def _match_action_intent(
    msg: str, lang: str, *, on_off_only: bool = False
) -> tuple[str, str, tuple[str, ...], str] | None:
    """Match an action command against the per-language i18n patterns.

    Returns (service_domain, service, allowed entity domains, spoken object
    name) or None. off/close before on/open is a safe tiebreak; cover verbs
    are checked first so "open the blinds" never reaches the on/off
    patterns. ``on_off_only`` skips the cover verbs for callers that only
    handle turn_on/turn_off.
    """
    kinds = (
        ("action_close", "cover", "close_cover", ("cover",)),
        ("action_open", "cover", "open_cover", ("cover",)),
        ("action_off", "homeassistant", "turn_off", _ACTION_DOMAINS),
        ("action_on", "homeassistant", "turn_on", _ACTION_DOMAINS),
    )
    for key, service_domain, service, domains in kinds:
        if on_off_only and key in ("action_open", "action_close"):
            continue
        for rx in L.pattern_list(key, lang):
            m = rx.match(msg)
            if m and (m.group("name") or "").strip():
                return (service_domain, service, domains, m.group("name").strip())
    return None

async def async_try_action_shortcut(
    hass: HomeAssistant,
    message: str,
    *,
    lang: str = "en",
    device_id: str | None = None,
    touched: list[tuple[str, str]] | None = None,
    confirm: bool = False,
) -> tuple[bool, str] | None:
    """Pre-LLM shortcut: turn a single named device on/off, in any language.

    Small models mis-route phrasings like "switch TV on" or German
    "schalte den Fernseher ein" (treating "switch"/"schalte" as a domain,
    or only handling "turn on X" word order). This matches the per-language
    action_on / action_off regexes from i18n, resolves the captured device
    name to one exposed entity, and dispatches homeassistant.turn_on/off
    directly. 'switch'/'schalte' is the verb here, never a domain.

    Returns (handled, reply), or None to fall through to the LLM (no match /
    unresolved / ambiguous device). The reply is empty on a satellite, where
    the change itself is the confirmation; with ``confirm`` (text chat, the
    companion app) it names the device and its new state, because nobody
    there can see whether it worked.
    On success, ``touched`` (if given) gets (service, entity_id), so the
    caller can remember the device for "it" in the next turn.
    """
    if not message:
        return None
    msg = message.strip().rstrip(".?!").lower()
    if not msg or len(msg.split()) > 7:
        return None

    matched = _match_action_intent(msg, lang)
    if matched is None:
        return None
    service_domain, service, domains, name = matched

    entity_id = _resolve_named_entity(
        hass, name, device_id=device_id, domains=domains
    )
    if not entity_id:
        return None

    try:
        await hass.services.async_call(
            service_domain,
            service,
            {"entity_id": entity_id},
            blocking=True,
            context=Context(),
        )
    except Exception:  # noqa: BLE001
        _LOGGER.exception(
            "AI Plugin action shortcut: %s on %s failed", service, entity_id
        )
        return None

    _LOGGER.info(
        "AI Plugin action shortcut: %s.%s → %s (lang=%s)",
        service_domain, service, entity_id, lang,
    )
    if touched is not None:
        touched.append((service, entity_id))
    if not confirm:
        return (True, "")
    state = hass.states.get(entity_id)
    shown = (state.attributes.get("friendly_name") if state is not None else None) or name
    key = _CONFIRM_KEYS.get(service, "action_done")
    return (True, L.template(key, lang, name=shown))
