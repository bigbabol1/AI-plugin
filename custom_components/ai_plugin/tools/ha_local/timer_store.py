"""Every running or paused voice timer, wherever Home Assistant keeps it.

Home Assistant keeps voice timers in two places since 2026.12:

* its timer manager (``hass.data["intent.timer"]``), for satellites that ring
  timers themselves through a timer handler, and for every timer this plugin
  starts in announce mode (a timer with a conversation command never goes to
  a timer list);
* a ``timer_list`` entity per satellite, where a satellite that has one gets
  the timers it starts without a conversation command.

The manager's methods became coroutines in 2026.12 (``async_cancel_timer``
and so on) and the plain ones (``cancel_timer``) were removed; older cores
only have the plain ones. Both are handled here, so the voice tools and the
control panel work on either.

Other integrations' delayed commands ("turn off the lights in 10 minutes")
are left out, as Home Assistant's own timer intents do.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
import inspect
import logging
from typing import Any

from homeassistant.util import dt as dt_util

from .exposure import _TIMER_DATA_KEY

_LOGGER = logging.getLogger(__name__)

_TIMER_LIST_DOMAIN = "timer_list"
_OPEN_STATES = ("active", "paused")


@dataclass
class VoiceTimer:
    """One running or paused timer, read at one moment."""

    id: str
    name: str | None
    seconds_left: int
    set_for: int
    """Seconds it was set for, with time added since; 0 when unknown."""
    is_active: bool
    device_id: str | None
    area_id: str | None = None
    area_name: str | None = None
    owner: Any = field(default=None, repr=False, compare=False)
    """The timer manager or the timer list entity that holds it."""


def _visible(timer: Any) -> bool:
    from ...const import TIMER_DONE_SENTINEL  # noqa: PLC0415

    command = getattr(timer, "conversation_command", None)
    return not command or command.startswith(TIMER_DONE_SENTINEL)


def _manager_set_for(timer: Any) -> int:
    total = getattr(timer, "created_seconds", None)
    if isinstance(total, int) and total > 0:
        return total
    return (
        3600 * (getattr(timer, "start_hours", None) or 0)
        + 60 * (getattr(timer, "start_minutes", None) or 0)
        + (getattr(timer, "start_seconds", None) or 0)
    )


def _from_manager(manager: Any) -> list[VoiceTimer]:
    return [
        VoiceTimer(
            id=str(t.id),
            name=t.name,
            seconds_left=max(0, int(t.seconds_left)),
            set_for=_manager_set_for(t),
            is_active=bool(t.is_active),
            device_id=t.device_id,
            area_id=getattr(t, "area_id", None),
            area_name=getattr(t, "area_name", None),
            owner=manager,
        )
        for t in list(manager.timers.values())
        if _visible(t)
    ]


def _area(hass, entry) -> tuple[str | None, str | None]:
    """The area of a timer list: its own, else its device's."""
    from homeassistant.helpers import area_registry as ar  # noqa: PLC0415
    from homeassistant.helpers import device_registry as dr  # noqa: PLC0415

    area_id = getattr(entry, "area_id", None)
    if not area_id and entry.device_id:
        device = dr.async_get(hass).async_get(entry.device_id)
        area_id = getattr(device, "area_id", None)
    if not area_id:
        return None, None
    area = ar.async_get(hass).async_get_area(area_id)
    return area_id, getattr(area, "name", None)


def _from_timer_lists(hass) -> list[VoiceTimer]:
    try:
        from homeassistant.components.timer_list import (  # noqa: PLC0415
            async_get_timer_list_entity,
        )
    except ImportError:  # before 2026.12
        return []
    from homeassistant.helpers import entity_registry as er  # noqa: PLC0415

    now = dt_util.utcnow()
    out = []
    for entry in list(er.async_get(hass).entities.values()):
        if entry.domain != _TIMER_LIST_DOMAIN or entry.disabled:
            continue
        try:
            entity = async_get_timer_list_entity(hass, entry.entity_id)
        except KeyError:  # the component is not set up
            return out
        if entity is None:
            continue
        area_id, area_name = _area(hass, entry)
        for item in entity.timers:
            status = str(getattr(item.status, "value", item.status))
            if status not in _OPEN_STATES:
                continue
            total = getattr(item, "total_duration", None) or item.created_duration
            out.append(VoiceTimer(
                id=str(item.timer_id),
                name=item.name,
                seconds_left=max(0, round(item.remaining_at(now).total_seconds())),
                set_for=round(total.total_seconds()),
                is_active=status == "active",
                device_id=entry.device_id,
                area_id=area_id,
                area_name=area_name,
                owner=entity,
            ))
    return out


def all_timers(hass) -> list[VoiceTimer]:
    """Every running or paused voice timer. Never raises: a timer list that
    cannot be read is left out and logged."""
    out: list[VoiceTimer] = []
    manager = hass.data.get(_TIMER_DATA_KEY)
    if manager is not None:
        out.extend(_from_manager(manager))
    try:
        out.extend(_from_timer_lists(hass))
    except Exception:  # noqa: BLE001
        _LOGGER.exception("AI Plugin: reading the timer lists failed")
    return out


def timers_available(hass) -> bool:
    """Whether Home Assistant can hold voice timers at all."""
    return hass.data.get(_TIMER_DATA_KEY) is not None


async def _call(owner: Any, new: str, old: str | None, *args) -> None:
    """``owner.new(*args)`` where it exists (a coroutine since 2026.12),
    else the plain method older timer managers have."""
    method = getattr(owner, new, None)
    if method is None and old is not None:
        method = getattr(owner, old, None)
    if method is None:
        raise RuntimeError(f"this Home Assistant has no {new}")
    result = method(*args)
    if inspect.isawaitable(result):
        await result


async def async_cancel(timer: VoiceTimer) -> None:
    await _call(timer.owner, "async_cancel_timer", "cancel_timer", timer.id)


async def async_pause(timer: VoiceTimer) -> None:
    await _call(timer.owner, "async_pause_timer", "pause_timer", timer.id)


async def async_unpause(timer: VoiceTimer) -> None:
    await _call(timer.owner, "async_unpause_timer", "unpause_timer", timer.id)


async def async_add_time(timer: VoiceTimer, seconds: int) -> None:
    """Add time, or take it off with a negative number of seconds."""
    owner = timer.owner
    if getattr(owner, "async_add_time", None) is not None:
        await _call(owner, "async_add_time", None, timer.id, timedelta(seconds=seconds))
    elif seconds >= 0:
        await _call(owner, "add_time", None, timer.id, seconds)
    else:
        await _call(owner, "remove_time", None, timer.id, -seconds)
