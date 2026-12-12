"""Create a new to-do list by voice ("make a hardware store list").

Home Assistant's own list tools (HassListAddItem and the rest) only reach
lists that already exist. A new list is a Local To-do list: one config entry
per list, made here through that integration's own setup flow, as if
someone had added it under Settings -> Devices & services. The list the
assistant creates is exposed to Assist at once, so the same list tools
reach it from then on, and the first items go on it in the same call.

There is no tool to delete a list: that stays in Home Assistant's settings,
where a misheard name cannot wipe the wrong list.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

_LOGGER = logging.getLogger(__name__)

CREATE_LIST_TOOL = "create_list"
LOCAL_TODO_DOMAIN = "local_todo"
_LIST_NAME_FIELD = "todo_list_name"
# The new entry's to-do entity is normally there once the flow returns
# (Home Assistant sets the entry up before that); a slow start gets this long.
_ENTITY_WAIT_S = 5.0
_ENTITY_POLL_S = 0.1
_MAX_NAME_LEN = 60

CREATE_LIST_SCHEMA = {
    "type": "function",
    "function": {
        "name": CREATE_LIST_TOOL,
        "description": (
            "Create a new to-do list, and optionally put its first items on it. "
            "Call it only when the user asks to create, make or start a new "
            "list. To add to a list that already exists, such as the shopping "
            "list, use HassListAddItem instead. Its result says what happened; "
            "never claim a list was created unless the result says so."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The list's name, e.g. Hardware store or Packing list.",
                },
                "items": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Items to put on the new list, one per entry.",
                },
            },
            "required": ["name"],
        },
    },
}


def _clean_name(name: object) -> str:
    """The list's title: the model often sends "hardware store" in lower case."""
    text = " ".join(str(name or "").split()).strip(" .,:;\"'")
    text = text[:_MAX_NAME_LEN].strip()
    return text[:1].upper() + text[1:]


def _items(raw: object) -> list[str]:
    """The items as separate entries, whatever shape the model sent.

    A list of several entries is taken as it is: "1 cup butter, softened" is
    one item there. One string ("flour, sugar and eggs") is split the way
    HassListAddItem items are."""
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    entries = [e for e in raw if isinstance(e, str)]
    if len(entries) == 1:
        # Here, not at the top: the orchestrator imports this module.
        from ..orchestrator.toolcalls import split_list_items  # noqa: PLC0415

        entries = split_list_items(entries[0])
    return [i for i in (" ".join(e.split()) for e in entries) if i]


def _existing_list(hass, name: str) -> str | None:
    """The entity id of a to-do list already called ``name``, any case."""
    wanted = name.casefold()
    for state in hass.states.async_all("todo"):
        friendly = str(state.attributes.get("friendly_name") or "")
        if friendly.casefold() == wanted:
            return state.entity_id
    return None


def _is_exposed(hass, entity_id: str) -> bool:
    from ..shortcuts.registry import is_exposed  # noqa: PLC0415

    return is_exposed(hass, entity_id)


def _entry_todo_entity(hass, entry_id: str) -> str | None:
    from homeassistant.helpers import entity_registry as er  # noqa: PLC0415

    registry = er.async_get(hass)
    for entity in er.async_entries_for_config_entry(registry, entry_id):
        if entity.entity_id.startswith("todo."):
            return entity.entity_id
    return None


async def _wait_for_entity(hass, entry_id: str) -> str | None:
    for _ in range(int(_ENTITY_WAIT_S / _ENTITY_POLL_S)):
        entity_id = _entry_todo_entity(hass, entry_id)
        if entity_id is not None:
            return entity_id
        await asyncio.sleep(_ENTITY_POLL_S)
    return _entry_todo_entity(hass, entry_id)


def _expose(hass, entity_id: str) -> None:
    from homeassistant.components.homeassistant.exposed_entities import (  # noqa: PLC0415
        async_expose_entity,
    )

    async_expose_entity(hass, "conversation", entity_id, True)


async def _add_items(hass, entity_id: str, items: list[str]) -> tuple[list[str], list[str]]:
    """Put ``items`` on the list one by one, in order; return (added, failed)."""
    added: list[str] = []
    failed: list[str] = []
    for item in items:
        try:
            await hass.services.async_call(
                "todo", "add_item", {"item": item},
                target={"entity_id": entity_id}, blocking=True,
            )
        except Exception as exc:  # noqa: BLE001 — report what went on
            _LOGGER.warning(
                "AI Plugin: could not add an item to %s (%s)", entity_id, type(exc).__name__
            )
            failed.append(item)
            continue
        added.append(item)
    return added, failed


async def _finish(hass, entity_id: str, items: list[str], done: str, none_added: str) -> str:
    """Put the items on the list and say what happened.

    Success is plain text and a failure is in square brackets, as for the
    other tools: the claim checks read a bracketed result as a request that
    was not carried out."""
    added, failed = await _add_items(hass, entity_id, items)
    if items and not added:
        return none_added
    note = f" Added: {', '.join(added)}." if added else ""
    if failed:
        note += f" Could not add: {', '.join(failed)}."
    return done + note


_CREATE_FAILED = "[The list could not be created. Tell the user it did not work.]"


async def async_create_list(hass, arguments: dict[str, Any]) -> str:
    """Create the list (or use the one with that name) and add the items.

    A result in square brackets means the request was not carried out (the
    list may exist without its items)."""
    name = _clean_name(arguments.get("name"))
    if not name:
        return "[No list name was given. Ask the user what the new list should be called.]"
    items = _items(arguments.get("items"))

    existing = _existing_list(hass, name)
    if existing is not None:
        # Only a list the user lets Assist use: one they kept from it is
        # neither written to nor duplicated.
        if not _is_exposed(hass, existing):
            return (
                f'[There is a list called "{name}", but it is not available to the '
                "assistant. Tell the user to expose it to Assist in Home Assistant.]"
            )
        return await _finish(
            hass, existing, items,
            f'A list called "{name}" already existed, so no new list was made.',
            f'[A list called "{name}" already exists; the items could not be added.]',
        )

    try:
        result = await hass.config_entries.flow.async_init(
            LOCAL_TODO_DOMAIN,
            context={"source": "user"},
            data={_LIST_NAME_FIELD: name},
        )
    except Exception as exc:  # noqa: BLE001
        _LOGGER.warning("AI Plugin: creating the list failed (%s)", type(exc).__name__)
        return _CREATE_FAILED

    kind = str(getattr(result.get("type"), "value", result.get("type")))
    if kind == "abort":
        # Local To-do refuses a second list with the same storage name.
        return (
            f'[A list called "{name}" already exists; no new list was made. Use '
            "HassListAddItem to add to it.]"
        )
    entry = result.get("result")
    entry_id = getattr(entry, "entry_id", None)
    if kind != "create_entry" or not entry_id:
        _LOGGER.warning("AI Plugin: creating the list ended with %s", kind)
        return _CREATE_FAILED

    entity_id = await _wait_for_entity(hass, entry_id)
    if entity_id is None:
        return (
            f'[The list "{name}" was created, but it is not ready yet, so no items '
            "were added. Tell the user to try adding them again in a moment.]"
        )
    try:
        _expose(hass, entity_id)
    except Exception as exc:  # noqa: BLE001
        _LOGGER.warning(
            "AI Plugin: could not expose %s to Assist (%s)", entity_id, type(exc).__name__
        )
    _LOGGER.info("AI Plugin: created to-do list %s", entity_id)
    return await _finish(
        hass, entity_id, items,
        f'Created the to-do list "{name}".',
        f'[Created the to-do list "{name}", but the items could not be added.]',
    )
