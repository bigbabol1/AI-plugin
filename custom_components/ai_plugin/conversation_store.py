"""Keep the conversations going across a reload or a Home Assistant restart.

Saving the plugin's settings reloads it, and that started every conversation
over: a recipe asked for a minute before was gone when "put the ingredients
on the list" followed (2026-12-09). What a conversation needs to go on is
stored here, a few seconds after each turn and once more when the plugin
unloads:

- the history of each conversation the model sees (with its summary);
- the device each one last acted on ("turn it off");
- which conversation each satellite is in, so its next turn, which comes
  with a new Home Assistant conversation id, finds it again;
- the turns not yet written into the diary.

Only what is still alive is kept: a conversation idle for longer than the
history keeps one (6 hours) is left out, and a satellite's place in its
conversation lasts as long as "Remember a satellite's conversation" says.
Times are stored as ages at the moment of saving, so the time Home
Assistant was down counts too.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
import logging
import time
from typing import Any

_LOGGER = logging.getLogger(__name__)

STORAGE_VERSION = 1
# A turn's history is saved this long after it, so a burst of turns (and the
# summary written after one) is one write.
SAVE_DELAY_S = 10.0


class ConversationStore:
    """The stored conversations of one config entry."""

    def __init__(self, hass, entry_id: str) -> None:
        from homeassistant.helpers.storage import Store  # noqa: PLC0415

        self._store = Store(hass, STORAGE_VERSION, f"ai_plugin_conversations.{entry_id}")
        self.loaded: dict[str, Any] = {}

    async def async_load(self) -> None:
        try:
            data = await self._store.async_load()
        except Exception:  # noqa: BLE001 — an unreadable file only starts afresh
            _LOGGER.warning("AI Plugin: stored conversations not readable", exc_info=True)
            data = None
        self.loaded = data if isinstance(data, dict) else {}

    def save_later(self, snapshot: Callable[[], dict[str, Any]]) -> None:
        self._store.async_delay_save(snapshot, SAVE_DELAY_S)

    async def async_save(self, data: dict[str, Any]) -> None:
        await self._store.async_save(data)

    async def async_remove(self) -> None:
        await self._store.async_remove()


def age_since_saved(data: dict[str, Any]) -> float:
    """Seconds between the save and now (Home Assistant's downtime included)."""
    try:
        return max(0.0, time.time() - float(data.get("saved_at", time.time())))
    except (TypeError, ValueError):
        return 0.0


def diary_meta_to_store(meta: dict[str, Any], now: float) -> dict[str, Any]:
    """A diary conversation's pending turns in a form JSON can hold."""
    when = meta.get("when")
    return {
        "turns": list(meta.get("turns") or []),
        "owner": meta.get("owner"),
        "mixed": bool(meta.get("mixed")),
        "language": meta.get("language") or "en",
        "idle_s": max(0.0, now - float(meta.get("last") or now)),
        "when": when.isoformat() if isinstance(when, datetime) else None,
        "known": sorted(meta.get("known") or ()),
        "home": list(meta.get("home") or []),
    }


def diary_meta_from_store(raw: dict[str, Any], extra_s: float, now: float) -> dict[str, Any]:
    when = raw.get("when")
    try:
        when = datetime.fromisoformat(when) if when else None
    except (TypeError, ValueError):
        when = None
    return {
        "turns": [t for t in raw.get("turns") or [] if isinstance(t, dict)],
        "owner": raw.get("owner"),
        "mixed": bool(raw.get("mixed")),
        "language": raw.get("language") or "en",
        "last": now - float(raw.get("idle_s") or 0.0) - extra_s,
        "when": when,
        "known": set(raw.get("known") or ()),
        "home": [t for t in raw.get("home") or [] if isinstance(t, str)],
    }
