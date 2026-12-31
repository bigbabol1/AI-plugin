"""AI Plugin — provider-agnostic AI orchestration for Home Assistant."""

from __future__ import annotations

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant, callback

import logging

from .const import (
    CONF_LIVE_FEED,
    CONF_MCP_SERVERS,
    CONF_MEMORY_ENABLED,
    DEFAULT_LIVE_FEED,
    DEFAULT_MEMORY_ENABLED,
    DOMAIN,
)
from .activity import ActivityLog, async_keep_activity, async_watch_sentence_triggers
from .announcements import AnnouncementLog, async_setup_announcement_log
from .music_ducking import async_setup_listening_duck
from .conversation_store import ConversationStore
from .live_feed import LiveFeed
from .diary import DiaryManager
from .scheduler import Scheduler
from .tools.memory import MemoryTool
from .tools.ha_llm import HassToolSource
from .tools.mcp_client import MCPToolRegistry
from .tools.ha_local import HALocalToolRegistry
from .voice_id import VoiceIDManager

_LOGGER = logging.getLogger(__name__)

PLATFORMS = [
    Platform.CONVERSATION,
    Platform.AI_TASK,
    Platform.STT,
    Platform.SENSOR,
    Platform.BINARY_SENSOR,
]


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up AI Plugin from a config entry."""
    # Home Assistant's own tools (HassTurnOn, GetLiveContext, exposed scripts)
    # come built in; this Home Assistant's MCP server, if configured, is
    # skipped. Other MCP servers are connected as before.
    server_configs: list[dict] = entry.options.get(CONF_MCP_SERVERS, [])
    mcp = MCPToolRegistry(
        server_configs, builtin=HassToolSource(hass), own_hosts=_own_hosts(hass)
    )
    await mcp.async_setup()

    # Native persistent memory tool (no external dependencies). Off is for
    # setups that bring their own memory: the tools, the facts block and the
    # prompt rules go, the stored facts stay and return when it is back on.
    memory = (
        MemoryTool(hass.config.config_dir)
        if entry.options.get(CONF_MEMORY_ENABLED, DEFAULT_MEMORY_ENABLED)
        else None
    )

    # Local discovery tools (list_areas / list_entities / get_entity /
    # search_entities) hit HA registries directly — no MCP round-trip.
    ha_local = HALocalToolRegistry(hass)

    # Voice recognition state (profiles, audio buffers, model). Created even
    # when the feature is off, so turning it off can restore the pipelines.
    voice_id = VoiceIDManager(hass, entry)
    await voice_id.async_load()

    # Alarms, reminders and commands for later. Stored, so they survive a restart.
    scheduler = Scheduler(hass, entry.entry_id)
    await scheduler.async_load()

    # Notes about earlier conversations. Loaded even when the diary is off, so
    # turning it back on finds the notes that are still within their days.
    diary = DiaryManager(hass, entry.entry_id)
    await diary.async_load()

    # The conversations going on before a reload or restart.
    conversations = ConversationStore(hass, entry.entry_id)
    await conversations.async_load()

    # The live feed, with the last turns from before a restart.
    activity = ActivityLog()
    try:
        entry.async_on_unload(await async_keep_activity(hass, entry.entry_id, activity))
    except Exception:  # noqa: BLE001 — the feed then starts empty
        _LOGGER.warning("AI Plugin: cannot keep the live feed", exc_info=True)

    # Store in hass.data so Orchestrator can retrieve it.
    hass.data.setdefault(DOMAIN, {})[entry.entry_id] = {
        "mcp": mcp,
        "memory": memory,
        "ha_local": ha_local,
        "voice_id": voice_id,
        "scheduler": scheduler,
        "diary": diary,
        "activity": activity,
        # Live tool feed for admins; off by default, in memory only.
        "live": LiveFeed(entry.options.get(CONF_LIVE_FEED, DEFAULT_LIVE_FEED)),
        "announcements": AnnouncementLog(),
        "conversations": conversations,
    }
    _watch_sentence_triggers(hass, entry)

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    _schedule_pipeline_sync(hass, entry, voice_id)
    _refresh_tools_on_entity_changes(hass, entry, mcp)

    # The sidebar page: status, settings, voices, MCP servers, memory.
    try:
        from .panel import async_setup_panel  # noqa: PLC0415

        await async_setup_panel(hass, entry)
    except Exception:  # noqa: BLE001 — the assistant works without its page
        _LOGGER.warning("AI Plugin: sidebar page not available", exc_info=True)

    # Quieter music while any satellite listens.
    entry.async_on_unload(async_setup_listening_duck(hass))

    # What automations said aloud, for "what did you just say?".
    entry_data = hass.data[DOMAIN][entry.entry_id]
    try:
        entry.async_on_unload(
            async_setup_announcement_log(
                hass, entry_data["announcements"], entry_data["activity"]
            )
        )
    except Exception:  # noqa: BLE001 — the assistant works without it
        _LOGGER.warning("AI Plugin: cannot watch announcements", exc_info=True)

    # Reload the entry when options change so Orchestrator picks up new settings.
    entry.async_on_unload(entry.add_update_listener(_async_update_listener))
    return True


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a config entry — tear down MCP connections first."""
    entry_data: dict | None = hass.data.get(DOMAIN, {}).pop(entry.entry_id, None)
    scheduler: Scheduler | None = (entry_data or {}).get("scheduler")
    if scheduler is not None:
        scheduler.async_unload()
    live = (entry_data or {}).get("live")
    if isinstance(live, LiveFeed):
        # Subscribers hear "closed" and drop; the panel re-subscribes on reload.
        live.close()
    mcp: MCPToolRegistry | None = (entry_data or {}).get("mcp")
    if mcp is not None:
        # Kill stdio subprocesses and close HTTP sessions to prevent zombies.
        await mcp.async_teardown()

    return await hass.config_entries.async_unload_platforms(entry, PLATFORMS)


def _watch_sentence_triggers(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Show the turns an automation's sentence trigger answered in the panel's
    feed. With several entries, a turn goes to the entry that had the
    conversation before, or to the only entry."""
    activity: ActivityLog = hass.data[DOMAIN][entry.entry_id]["activity"]

    def owns(conversation_id: str) -> bool:
        if activity.knows(conversation_id):
            return True
        others = [
            d.get("activity")
            for eid, d in hass.data.get(DOMAIN, {}).items()
            if eid != entry.entry_id and isinstance(d, dict) and d.get("activity")
        ]
        return not others

    try:
        entry.async_on_unload(async_watch_sentence_triggers(hass, activity, owns))
    except Exception:  # noqa: BLE001 — the feed is a nicety
        _LOGGER.debug("AI Plugin: cannot watch sentence triggers", exc_info=True)


def _own_hosts(hass: HomeAssistant) -> frozenset[str]:
    """The names this Home Assistant is reached by, to know its own MCP server
    among the configured ones."""
    hosts = {"localhost", "127.0.0.1", "::1", "homeassistant", "homeassistant.local"}
    from urllib.parse import urlparse  # noqa: PLC0415

    for url in (
        getattr(hass.config, "internal_url", None),
        getattr(hass.config, "external_url", None),
    ):
        if isinstance(url, str) and url:
            hosts.add((urlparse(url).hostname or "").lower())
    try:
        from homeassistant.helpers.network import get_url  # noqa: PLC0415

        for kwargs in ({"allow_external": False}, {"allow_internal": False}):
            try:
                hosts.add((urlparse(get_url(hass, **kwargs)).hostname or "").lower())
            except Exception:  # noqa: BLE001 — NoURLAvailableError
                pass
    except ImportError:
        pass
    local_ip = getattr(getattr(hass.config, "api", None), "local_ip", None)
    if isinstance(local_ip, str):
        hosts.add(local_ip)
    hosts.discard("")
    return frozenset(hosts)


def _schedule_pipeline_sync(hass: HomeAssistant, entry: ConfigEntry, voice_id) -> None:
    """Switch pipelines to the STT pass-through (feature on) or back (off).

    Waits for HA to finish starting: assist_pipeline and the wrapped STT
    engines (HA Cloud loads late) must exist first.
    """
    from .voice_id import pipelines  # noqa: PLC0415

    async def _sync(_event=None) -> None:
        try:
            if voice_id.enabled:
                hass.async_create_task(voice_id.async_ensure_model())
                await pipelines.async_switch(hass, entry, voice_id)
            elif voice_id.pipeline_originals:
                await pipelines.async_restore(hass, entry, voice_id)
                pipelines.remove_wrapper_entities(hass, entry)
        except Exception:  # noqa: BLE001 — never block setup on this
            _LOGGER.warning("AI Plugin voice ID: pipeline update failed", exc_info=True)

    if getattr(hass, "is_running", True):
        hass.async_create_task(_sync())
    else:
        from homeassistant.const import EVENT_HOMEASSISTANT_STARTED  # noqa: PLC0415

        hass.bus.async_listen_once(EVENT_HOMEASSISTANT_STARTED, _sync)


# Exposure and entity changes come in bursts (startup adds hundreds of
# entities, a dialog exposes several); refresh once the burst has ended.
_TOOL_REFRESH_DELAY_S = 2.0


def _refresh_tools_on_entity_changes(
    hass: HomeAssistant, entry: ConfigEntry, mcp: MCPToolRegistry
) -> None:
    """Fetch the MCP tool lists again when the entities behind them change.

    Home Assistant's MCP server offers a tool only while an exposed entity
    it acts on exists: HassListAddItem needs an exposed to-do list. The
    list is otherwise read once at connect, which during startup happens
    before slower integrations have created their entities (the to-do
    tools were missing after a restart, 2026-10-27), and a list exposed
    later stayed out of reach until the next restart.
    """
    from homeassistant.const import EVENT_STATE_CHANGED  # noqa: PLC0415

    pending = None

    def _refresh() -> None:
        nonlocal pending
        pending = None
        hass.async_create_task(mcp.async_refresh_tools())

    def _schedule(*_args) -> None:
        nonlocal pending
        if pending is not None:
            pending.cancel()
        pending = hass.loop.call_later(_TOOL_REFRESH_DELAY_S, _refresh)

    @callback  # without it every state change goes through a worker thread
    def _entity_added_or_removed(event) -> None:
        data = event.data
        if data.get("old_state") is None or data.get("new_state") is None:
            _schedule()

    def _cancel_pending() -> None:
        if pending is not None:
            pending.cancel()

    # Integrations finish adding their tools by the time Home Assistant has
    # started, and a tool can arrive with no entity changing: read them all
    # once more then.
    if not getattr(hass, "is_running", True):
        from homeassistant.const import EVENT_HOMEASSISTANT_STARTED  # noqa: PLC0415

        async def _started(_event=None) -> None:
            await mcp.async_refresh_tools()

        hass.bus.async_listen_once(EVENT_HOMEASSISTANT_STARTED, _started)

    entry.async_on_unload(_cancel_pending)
    entry.async_on_unload(
        hass.bus.async_listen(EVENT_STATE_CHANGED, _entity_added_or_removed)
    )
    try:
        from homeassistant.components.homeassistant.exposed_entities import (  # noqa: PLC0415
            async_listen_entity_updates,
        )

        entry.async_on_unload(
            async_listen_entity_updates(hass, "conversation", _schedule)
        )
    except Exception:  # noqa: BLE001 — never block setup on this
        _LOGGER.debug("AI Plugin: exposure updates not available", exc_info=True)


async def async_remove_entry(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Integration removed: give the pipelines their original STT back."""
    try:
        from .panel import async_entry_removed  # noqa: PLC0415

        await async_entry_removed(hass, entry)
    except Exception:  # noqa: BLE001
        _LOGGER.debug("AI Plugin: sidebar page cleanup failed", exc_info=True)
    from .voice_id import pipelines  # noqa: PLC0415

    voice_id = VoiceIDManager(hass, entry)
    try:
        await voice_id.async_load()
        if voice_id.pipeline_originals:
            await pipelines.async_restore(hass, entry, voice_id)
        await voice_id.async_remove_storage()
    except Exception:  # noqa: BLE001
        _LOGGER.warning("AI Plugin voice ID: cleanup on removal failed", exc_info=True)
    try:
        await Scheduler(hass, entry.entry_id).async_remove_storage()
    except Exception:  # noqa: BLE001
        _LOGGER.warning("AI Plugin scheduler: cleanup on removal failed", exc_info=True)
    try:
        diary = DiaryManager(hass, entry.entry_id)
        await diary.async_load()
        await diary.async_remove_storage()
    except Exception:  # noqa: BLE001
        _LOGGER.warning("AI Plugin diary: cleanup on removal failed", exc_info=True)
    try:
        await ConversationStore(hass, entry.entry_id).async_remove()
    except Exception:  # noqa: BLE001
        _LOGGER.warning("AI Plugin: stored conversations not removed", exc_info=True)


async def _async_update_listener(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Reload the entry when options change."""
    await hass.config_entries.async_reload(entry.entry_id)
