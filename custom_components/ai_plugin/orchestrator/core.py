"""The Orchestrator itself: one user turn, start to finish.

Request flow:
  1.  Determine system prompt (voice / custom / default)
  2.  add_turn(user)
  3.  summarize_if_needed (Week 2)
  4.  get_messages → [system] + trimmed history
  5.  Collect tool schemas: MCP tools + web_search (if enabled)
  6.  Native tool loop (OpenAI function calling):
        LLM → tool calls → execute → repeat → final text
  7.  add_turn(assistant)
  8.  Return reply text

Errors: OrchestratorError propagates to conversation.py → graceful reply.

The judgement calls this class makes along the way live in sibling
modules: grounding (did the model act?), online (does this need the
web?), toolcalls (which schemas, and malformed calls back), textproc
(cleaning the reply), delta_gate (streaming), location.
"""

from __future__ import annotations

import asyncio
import copy
import contextvars
import logging
import re
import time
from datetime import date as _date, datetime, timedelta, timezone
from collections.abc import Mapping
from typing import TYPE_CHECKING

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
)

from ..const import (
    CONF_TOOL_MOVE_MUSIC,
    CONF_TOOL_CAMERA,
    CONF_TOOL_LISTS,
    CONF_WAIT_LINE_DELAY,
    CONF_CONTEXT_WINDOW,
    CONF_DIARY_DAYS,
    CONF_DIARY_ENABLED,
    CONF_DIARY_SHARE,
    CONF_FACTS_SHARE,
    CONF_ENABLE_THINKING,
    CONF_MODEL,
    CONF_MAX_TOOL_ITERATIONS,
    CONF_PRUNE_TOOL_SCHEMAS,
    CONF_SUMMARIZATION_ENABLED,
    CONF_TOOL_ALARMS,
    CONF_TOOL_BROADCAST,
    CONF_TOOL_CALENDAR,
    CONF_TOOL_FIND_PHONE,
    CONF_TOOL_MESSAGES,
    CONF_VOICE_MODE,
    CONF_WEB_SEARCH_ENABLED,
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_DIARY_DAYS,
    DEFAULT_DIARY_ENABLED,
    DEFAULT_DIARY_SHARE,
    DEFAULT_FACTS_SHARE,
    DEFAULT_ENABLE_THINKING,
    DEFAULT_MAX_TOOL_ITERATIONS,
    DEFAULT_PRUNE_TOOL_SCHEMAS,
    DEFAULT_SUMMARIZATION_ENABLED,
    DOMAIN,
    features_off,
    tools_off,
)
from ..tools.camera import CAMERA_TOOL, async_look, camera_schema, cameras
from ..tools.lists import CREATE_LIST_SCHEMA, CREATE_LIST_TOOL, async_create_list
from ..option_values import tool_limit_text, wait_line_delay, wait_line_text
from ..context_manager import ContextManager
from ..diary import BLOCK_MARKER as DIARY_MARKER, format_block as format_diary_block
from ..diary.writer import (
    about_weather as diary_about_weather,
    build_prompt as diary_prompt,
    parse_dated_notes as diary_notes,
    unname as diary_unname,
)
from ..exceptions import BackendUnreachable, OrchestratorError, TurnOverheard
from ..i18n import L, SUPPORTED_LANGS
from ..live_feed import LiveFeed, speaker_claim
from ..providers import (
    OK_KEY,
    ToolResult,
    add_tool_result,
    drop_pictures,
    result_ok,
    tool_ok,
)
from ..providers.openai_compat import OpenAICompatProvider
from ..shortcuts import (
    async_try_action_shortcut,
    async_try_domain_sweep_shortcut,
    async_try_media_shortcut,
    match_move_music,
    try_shortcut,
)
from ..shortcuts.farewell import try_farewell
from ..shortcuts.phone import (
    RING_PHONE_SCHEMA,
    RING_PHONE_TOOL,
    async_ring_phone,
    match_find_phone,
    people_with_phones,
    person_for_user,
    resolve_owner,
)
from ..shortcuts.registry import _caller_area_id
from ..tools.ha_local import HALocalToolRegistry
from ..tools.ha_local import timer_store
from ..tools.ha_local.formatting import _s
from ..tools.ha_local.lights import _USER_SAID_ALL_RE, is_generic_lights_command
from ..tools.ha_local.lights import (
    WINDOW_COVERINGS,
    hass_light_set_args,
    widen_cover_classes,
)
from ..scheduler import (
    asks_for_phrase_routine,
    TOOL_NAMES as SCHEDULER_TOOL_NAMES,
    TOOL_SCHEMAS as SCHEDULER_TOOL_SCHEMAS,
    WRITE_TOOL_NAMES as SCHEDULER_WRITE_TOOL_NAMES,
    Job,
    async_call_tool as async_call_scheduler_tool,
    async_drop_replaced,
    claims_alert_set,
    claims_schedule_changed,
    claims_schedule_set,
    names_later_time,
    replaced_jobs,
)
from ..tools.calendar_events import (
    TOOL_NAME as CALENDAR_TOOL,
    TOOL_SCHEMA as CALENDAR_SCHEMA,
    REMOVE_TOOL_NAME as CALENDAR_REMOVE_TOOL,
    REMOVE_TOOL_SCHEMA as CALENDAR_REMOVE_SCHEMA,
    async_add_event,
    async_remove_event,
)
from ..tools.calendar_read import (
    HA_CALENDAR_TOOLS,
    READ_TOOL_NAME as CALENDAR_READ_TOOL,
    READ_TOOL_SCHEMA as CALENDAR_READ_SCHEMA,
    async_read_events,
)
from ..tools.ha_local.schemas import MOVE_MUSIC_SCHEMA, TOOLS_THE_PLUGIN_COVERS
from ..tools.ha_local.timers import asks_time_left
from ..tools.tell import (
    BROADCAST_TOOL_NAME,
    TOOL_NAME as TELL_TOOL,
    TOOL_SCHEMA as TELL_SCHEMA,
    async_broadcast,
    async_tell,
    tell_schema,
)
from ..tools.memory import (
    asks_to_remember,
    claims_saved,
    name_the_speaker,
    TOOL_NAMES as MEMORY_TOOL_NAMES,
    TOOL_SCHEMAS as MEMORY_TOOL_SCHEMAS,
    WRITE_TOOL_NAMES as MEMORY_WRITE_TOOLS,
    MemoryTool,
)
from ..tools.web_search import TOOL_SCHEMA as WEB_SEARCH_SCHEMA, WebSearchTool
from ..tools.browse_url import TOOL_SCHEMA as BROWSE_URL_SCHEMA, BrowseUrlTool
from ..voice_id import NAME_MATCH_STRONG, VOICE_ENROLL_SCHEMA, VOICE_ENROLL_TOOL
from .. import satellite_speech

if TYPE_CHECKING:
    from ..providers.base import AbstractProvider
    from ..tools.mcp_client import MCPToolRegistry

from .delta_gate import _DeltaGate
from .heard_name import with_heard_name
from .device_answer import as_device_request, searched_name
from .station_answer import as_station_request
from .grounding import (
    _TIMER_WRITE_TOOL_NAMES,
    _ACTUATOR_TOOL_NAMES,
    _LIST_ADD_TOOL_NAMES,
    _MISS_RESULT_PATTERNS,
    _any_actuator_call,
    _any_actuator_success,
    _any_list_entities_call,
    _any_media_status_call,
    _any_media_success,
    _claims_undone_action,
    _claims_unsent_message,
    claims_action_done,
    claims_change_made,
    claims_message_sent,
    claims_music_playing,
    _any_tool_call,
    _list_write_landed,
    asks_to_add_to_list,
    keep_or_replace,
    promises_music_in_vain,
    without_claims,
    written_list_name,
    _any_unobservable_action,
    _get_entity_missed,
    _is_action_command,
    _is_action_promise,
    _is_state_set_query,
)
from .entity_context import EntityContextMixin
from .location import LocationProvider
from .prompts import PromptBlocksMixin
from .online import _is_online_followup, _is_online_query, _speaks_of_the_user
from .textproc import (
    _flatten_for_voice,
    _strip_emoji,
    _strip_filler_closing,
    _strip_narration,
)
from .timers import TimerAnnounceMixin
from .warmup import PromptWarmupMixin
from .toolcalls import (
    _parse_raw_tool_call,
    _prune_ha_local_schemas,
    _WRITE_TOOL_NAMES,
    _readonly_schemas,
    name_without_room,
    split_list_items,
)

_LOGGER = logging.getLogger(__name__)

# A grounding retry keeps the turn's whole tool list, so the request starts
# with the same tokens and the runtime's prompt cache still holds: a shorter
# list made the forced web search read 11,700 tokens in again (7.9 s,
# 2026-12-17). The tools that change something are refused instead.
RETRY_WRITE_REFUSED = (
    "[Not run: this step only looks things up. Nothing was changed. Answer the "
    "user's question from what you looked up.]"
)

# A look-up tool still running after this long gets the "one second" line on
# voice turns. The line is heard only ~3 s after it is
# started (speech rendering and the speaker starting; measured 2026-10-26),
# and the reply then waits for it to finish. Started at 0.8 s it fired on
# every web search and held answers that were ready before it was even
# heard, so only look-ups still running at 2 s get it.
TOOL_WAIT_LINE_DELAY_S = 2.0

# Token limit on the model's first reply to an action command ("dim the
# lights"). The right reply there is a tool call of 10-40 tokens; the longest
# of 750 replies to HA from 2026-10-23 to 2026-10-31 was 116 tokens. On
# 2026-10-31 a "Dim the light." reply instead looped in hidden reasoning up
# to the configured 512 tokens, 18.9 s of silence before the action-command
# retry could step in. Capped, such a reply ends after ~4 s.
ACTION_FIRST_REPLY_MAX_TOKENS = 128

# Returned instead of a second room-wide colour in one turn. Asked for "each lamp
# a different colour", K2 Horizon sent three colours to the whole room and the last
# replaced the others, in silence, since each call succeeded (2026-11-03).
ROOM_COLOUR_REPLACED_RESULT = (
    "[Not changed: another colour for the whole room would only replace the one "
    "just set. To give lamps different colours, call set_brightness once per lamp "
    "with name and color; list_entities(domain: 'light') names them. If one colour "
    "was all that was asked for, stop here.]"
)

# Returned instead of running a look-up the model already ran, with the same
# arguments, earlier in the same turn. A DHL drop-off question on 2026-10-27
# ran one web search four times over (six searches, ~7 s more) because the
# results named no address; repeating it could never have found one.
REPEATED_LOOKUP_RESULT = (
    "You already ran this exact {name} call in this turn; its result is above "
    "and running it again returns the same thing. Do not repeat it. Answer the "
    "user now with what you found, and say plainly what you could not find."
)


class _WaitLine:
    """Per-tool-loop state of the wait line: pending timer, speaking task."""

    __slots__ = ("task", "timer")

    def __init__(self) -> None:
        self.timer: asyncio.TimerHandle | None = None
        self.task: asyncio.Task | None = None


# True while a scheduled command runs. It runs in its own task, so a context
# variable cannot leak into a turn someone is speaking at the same moment.
# How long the answer to the enrollment's "who are you?" is waited for.
_ENROLL_ASK_SECONDS = 120.0

_IN_SCHEDULED_RUN: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "ai_plugin_in_scheduled_run", default=False
)
class _LiveTurn:
    """The live feed's view of the turn running in this task."""

    __slots__ = ("feed", "turn_id", "claim", "tool_limit")

    def __init__(self, feed: LiveFeed, turn_id: str) -> None:
        self.feed = feed
        self.turn_id = turn_id
        # The speaker fields once known (see _live_speaker).
        self.claim: dict | None = None
        # Set once the turn ended in the tool-limit question. The reply cannot
        # carry this: _process_turn appends the question and returns a plain str.
        self.tool_limit = False


# The turn the live feed is following in this task; None when it is off.
_LIVE_TURN: contextvars.ContextVar[_LiveTurn | None] = contextvars.ContextVar(
    "ai_plugin_live_turn", default=None
)


def _live_emit(type: str, **fields) -> None:  # noqa: A002
    """Tell the live feed what the turn just did. Never raises, never awaits."""
    live = _LIVE_TURN.get()
    if live is None:
        return
    try:
        live.feed.emit(live.turn_id, type, **fields)
    except Exception:  # noqa: BLE001 — the feed never fails a turn
        _LOGGER.debug("AI Plugin: live feed emit failed", exc_info=True)


class _ToolLimitReply(str):
    """What the model had said when a tool loop ran out of tool calls.

    The type is the signal: a reply that merely mentions a limit is not one, and
    a retry that is handed one knows that no further tool may run this turn.
    """


# The reply before this turn's message, set where the turn starts.
_PREVIOUS_REPLY: contextvars.ContextVar[str] = contextvars.ContextVar(
    "ai_plugin_previous_reply", default=""
)
# The request and the reply before this turn's message, when that reply asked
# something: what an answer such as "Anna's" or "at ten" belongs to.
_OPEN_QUESTION: contextvars.ContextVar[str] = contextvars.ContextVar(
    "ai_plugin_open_question", default=""
)


# The diary writes a conversation's notes once it has been quiet this long.
DIARY_QUIET_S = 600.0
DIARY_TICK_S = 60.0


def _new_diary_conv() -> dict:
    return {"turns": [], "owner": None, "mixed": False, "language": "en",
            "last": 0.0, "when": None, "known": set()}


def _answers_from_notes(reply: str | None, notes: list[str]) -> bool:
    """True when the reply repeats details of a recalled note (two or more of
    its longer words), so it was answered from the diary, not from training."""
    if not reply or not notes:
        return False
    said = {w for w in re.findall(r"\w{4,}", reply.lower())}
    return any(
        len(said & {w for w in re.findall(r"\w{4,}", note.lower())}) >= 2
        for note in notes
    )


def asks_to_forget_diary(message: str, lang: str) -> bool:
    """True for "Forget our conversations": the diary, not a saved fact."""
    text = (message or "").strip().lower()
    return any(rx.search(text) for rx in L.pattern_list("diary_forget", lang))


# Home Assistant intents that switch whatever matches. Given nothing to match
# but a domain or device class, they reach every room.
_ROOM_FREE_INTENTS = frozenset({
    "HassTurnOn", "HassTurnOff", "HassToggle", "HassFanSetSpeed", "HassSetPosition",
})


def says_this_room(message: str) -> bool:
    """True when a command is for the room the speaker is in: "in here", "hier"."""
    text = (message or "").lower()

    def found(key: str) -> bool:
        return any(
            rx.search(text)
            for code in SUPPORTED_LANGS
            for rx in L.pattern_list(key, code)
        )

    return found("this_room") and not found("this_room_except")


def moves_here(message: str) -> bool:
    """True when something is to be moved to the speaker's room: "move it here"."""
    text = (message or "").strip().lower()
    return any(
        rx.search(text) for code in SUPPORTED_LANGS for rx in L.pattern_list("move_here", code)
    ) and not any(
        rx.search(text)
        for code in SUPPORTED_LANGS
        for rx in L.pattern_list("this_room_except", code)
    )


def asks_for_second_room(message: str, lang: str) -> bool:
    """True for "also play in the bathroom": music in another room as well."""
    text = (message or "").strip().lower()
    return any(rx.search(text) for rx in L.pattern_list("second_room", lang))


# How long the next thing said on a satellite counts as the message to announce.
_BROADCAST_ANSWER_S = 60.0
# Tools of Home Assistant's own MCP server that are neither intents (Hass*)
# nor scripts the user exposed.
_HOME_ASSISTANT_BUILTIN_TOOLS = frozenset({
    "GetLiveContext", "GetDateTime", "todo_get_items", "calendar_get_events",
    # The same tools under their names since Home Assistant 2026.12.
    "todo__get_items", "calendar__get_events",
})


# Tools that look a device up, and the argument holding its name.
_DEVICE_LOOKUP_ARGS = {
    "GetLiveContext": "name",
    "search_entities": "query",
    "get_entity": "name_or_id",
}


def _broadcast_words(message: str) -> str:
    return (message or "").strip().strip(" .,!?¿¡").lower()


def asks_for_empty_broadcast(message: str, lang: str) -> bool:
    """True for "Broadcast." alone: there is no message yet."""
    text = _broadcast_words(message)
    return any(rx.search(text) for rx in L.pattern_list("broadcast_empty", lang))


def person_asked_about(reply: str, lang: str, names) -> str | None:
    """The one person a reply asks the message for: "What should I say to Anna?".

    "To Anna or Ben?" and "Shall I send it to Anna?" don't ask for the message,
    so what comes next isn't one.
    """
    text = (reply or "").strip().lower()
    if not text.endswith("?"):
        return None
    question = re.split(r"(?<=[.!])\s+", text)[-1]
    if not any(rx.search(question) for rx in L.pattern_list("message_asked", lang)):
        return None
    def named_in(part: str) -> list[str]:
        return [n for n in names if re.search(rf"\b{re.escape(n.lower())}\b", part)]

    # The question itself decides. Earlier sentences only count when it names
    # nobody: "Since you are Anna, Ben is the other person. What should I say to
    # Ben?" and "I'll message Ben. What should I say?".
    named = named_in(question) or named_in(text)
    return named[0] if len(named) == 1 else None


def corrects_message_target(message: str, lang: str) -> bool:
    """True for "Not to Anna, the other person": who it is for, not what to say."""
    text = _broadcast_words(message)
    return any(rx.search(text) for rx in L.pattern_list("message_correction", lang))


def asks_what_to_broadcast(message: str, reply: str, lang: str) -> bool:
    """True when the model answered a request to announce by asking what to say.

    Both have to name it: "Turn on the broadcast." answered with "Which radio?"
    is about something else, and the next thing said must not reach every room."""
    if not (reply or "").strip().endswith("?"):
        return False
    return all(
        any(rx.search(text.lower()) for rx in L.pattern_list("broadcast_word", lang))
        for text in (message or "", reply)
    )


def cancels_broadcast(message: str, lang: str) -> bool:
    """True for "never mind" in answer to what to announce."""
    text = _broadcast_words(message)
    return any(rx.search(text) for rx in L.pattern_list("broadcast_cancel", lang))


def _room_colour_scope(name: str, arguments: dict) -> tuple[str, str] | None:
    """(room, colour) when this call colours a whole room, else None."""
    if name != "set_brightness" or arguments.get("name"):
        return None
    colour = str(arguments.get("color") or "").strip().lower()
    if not colour:
        return None
    return str(arguments.get("area") or "").strip().lower(), colour


def _remember_was_refused(tool_msgs: list[dict]) -> bool:
    """True when a tool result in this turn says nothing was saved."""
    return any(
        str(m.get("content") or "").startswith("[Not saved")
        for m in tool_msgs
        if m.get("role") == "tool"
    )


def failed_last(messages: list[dict], failed: set[int]) -> None:
    """Move the results of failed calls (by ``id()``) behind the others.

    Two calls in one step, the first failed and the second not: the model
    answered from the last result and confirmed both. "Mach im Büro das Licht
    aus und sag mir, wie warm es draußen ist" was said to be done in every replay
    run with the light untouched; with the failure last the model took the right
    room (2026-12-20). Each result carries its call's id, so the order is
    free."""
    if failed:
        moved = [m for m in messages if id(m) in failed]
        messages[:] = [m for m in messages if id(m) not in failed] + moved


def _claim_a_check_may_replace(sentence: str) -> bool:
    """True when the checks after a turn may replace a reply holding this
    sentence: it says something was saved, sent, done or rescheduled."""
    return (
        claims_saved(sentence)
        or claims_message_sent(sentence)
        or claims_action_done(sentence)
        or claims_music_playing(sentence)
        or claims_schedule_changed(sentence)
        or claims_schedule_set(sentence)
        or claims_alert_set(sentence)
    )


class Orchestrator(
    EntityContextMixin, PromptBlocksMixin, PromptWarmupMixin, TimerAnnounceMixin
):
    """Processes messages: history → system prompt → LLM → reply.

    One Orchestrator instance per config entry. Created at platform
    setup; replaced on options change via full entry reload.
    """

    _thinking_announced = False

    # Voice recognition manager (None when the entry has none).
    _voice_id = None
    _announcements = None
    # device_id → person recognised on the turn being processed, and the
    # enrollment introduction to speak verbatim when the tool started one.
    _turn_speakers: dict | None = None
    _enroll_replies: dict | None = None
    # Background summaries being written: conversation id -> task.
    _summary_tasks: dict | None = None
    # Satellites where the enrollment tool asked who is speaking:
    # device -> (when, asked again already).
    _enroll_ask: dict | None = None
    last_turn: dict | None = None

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self._hass = hass
        self._entry = entry
        self._provider: AbstractProvider = self._build_provider()

        # Retrieve MCPToolRegistry and MemoryTool created by async_setup_entry.
        entry_data: dict = (
            hass.data.get(DOMAIN, {}).get(entry.entry_id) or {}
            if hass is not None
            else {}
        )
        self._mcp: MCPToolRegistry | None = entry_data.get("mcp")
        self._memory: MemoryTool | None = entry_data.get("memory")
        self._ha_local: HALocalToolRegistry | None = entry_data.get("ha_local")
        self._voice_id = entry_data.get("voice_id")
        self._scheduler = entry_data.get("scheduler")
        self._announcements = entry_data.get("announcements")
        if self._scheduler is not None:
            self._scheduler.set_command_runner(self._run_scheduled_command)

        opts = entry.options
        # Use real schema token budget if MCPToolRegistry is available.
        tool_budget = (
            self._mcp.estimate_schema_tokens() if self._mcp else 2000
        )
        self._context_mgr = ContextManager(
            max_tokens=opts.get(CONF_CONTEXT_WINDOW, DEFAULT_CONTEXT_WINDOW),
            tool_token_budget=tool_budget,
        )
        self._summarization_enabled: bool = opts.get(
            CONF_SUMMARIZATION_ENABLED, DEFAULT_SUMMARIZATION_ENABLED
        )
        self._prune_schemas: bool = opts.get(
            CONF_PRUNE_TOOL_SCHEMAS, DEFAULT_PRUNE_TOOL_SCHEMAS
        )
        # Background summarization tasks — kept referenced so they aren't GC'd.
        self._bg_tasks: set[asyncio.Task] = set()
        self._max_tool_iterations: int = opts.get(
            CONF_MAX_TOOL_ITERATIONS, DEFAULT_MAX_TOOL_ITERATIONS
        )
        # Web search tool (None when disabled in config).
        self._web_search: WebSearchTool | None = (
            WebSearchTool(opts) if opts.get(CONF_WEB_SEARCH_ENABLED, False) else None
        )
        # Browse URL tool — enabled alongside web search (no extra config needed).
        self._browse_url: BrowseUrlTool | None = (
            BrowseUrlTool() if opts.get(CONF_WEB_SEARCH_ENABLED, False) else None
        )

        # Resolves the user's home (entity → hass.config → nothing) and
        # reverse-geocodes coordinates to a city / region label. Lazy:
        # the first await on async_resolve() does the work; subsequent
        # calls return the cached payload.
        self._location: LocationProvider = LocationProvider(hass, entry)

        # Per-conversation locks: serialise concurrent requests for the same
        # conversation_id to prevent interleaved history corruption.
        self._conv_locks: dict[str, asyncio.Lock] = {}

        # Tracks most recently controlled HA entities per conversation.
        # Injected into system prompt so models resolve 'it'/'that' even
        # if message history is unavailable.
        self._last_entities: dict[str, str] = {}

        # Conversation diary: notes written after a conversation goes quiet,
        # recalled on later turns from any device (see diary/__init__.py).
        self._diary = (
            entry_data.get("diary")
            if opts.get(CONF_DIARY_ENABLED, DEFAULT_DIARY_ENABLED)
            else None
        )
        self._diary_share = bool(opts.get(CONF_DIARY_SHARE, DEFAULT_DIARY_SHARE))
        self._facts_share = bool(opts.get(CONF_FACTS_SHARE, DEFAULT_FACTS_SHARE))
        self._diary_days = float(opts.get(CONF_DIARY_DAYS, DEFAULT_DIARY_DAYS))
        self._diary_convs: dict[str, dict] = {}
        self._diary_pruned = 0.0
        if self._diary is not None and hass is not None:
            from homeassistant.helpers.event import (  # noqa: PLC0415
                async_track_time_interval,
            )

            entry.async_on_unload(
                async_track_time_interval(
                    hass, self._async_diary_tick, timedelta(seconds=DIARY_TICK_S)
                )
            )
            hass.async_create_task(self._diary.async_ensure_model())

    def _get_conv_lock(self, conv_id: str) -> asyncio.Lock:
        if not hasattr(self, "_conv_locks"):
            self._conv_locks = {}
        if conv_id not in self._conv_locks:
            self._conv_locks[conv_id] = asyncio.Lock()
        return self._conv_locks[conv_id]


    def _is_voice_device(self, device_id: str | None) -> bool:
        """True only when the device_id has an assist_satellite entity.

        Plain-text Assist (sidebar) and REST API calls also carry a
        device_id, but they are not voice — they want the full default
        prompt with detailed replies. Only assist_satellite indicates a
        real STT→TTS voice pipeline.
        """
        if not device_id or self._hass is None:
            return False
        try:
            ent_reg = er.async_get(self._hass)
            for entry in er.async_entries_for_device(ent_reg, device_id):
                if entry.entity_id.startswith("assist_satellite."):
                    return True
        except Exception:  # noqa: BLE001
            _LOGGER.debug("voice-device check failed", exc_info=True)
        return False

    def _build_provider(self) -> AbstractProvider:
        """Build provider from current entry options."""
        return OpenAICompatProvider.from_options(dict(self._entry.options))


    def _tool_schemas_for(
        self, message: str, voice_mode: bool, device_id: str | None
    ) -> list[dict]:
        """The tool schemas sent with a turn, in the order they are sent."""
        tool_schemas = self._mcp.get_tool_schemas() if self._mcp else []
        if self._ha_local is not None:
            tool_schemas = [
                s for s in tool_schemas
                if s.get("function", {}).get("name") not in TOOLS_THE_PLUGIN_COVERS
            ]
        if self._web_search is not None:
            tool_schemas = [WEB_SEARCH_SCHEMA, *tool_schemas]
        if self._browse_url is not None:
            tool_schemas = [BROWSE_URL_SCHEMA, *tool_schemas]
        if self._memory is not None:
            tool_schemas = [*MEMORY_TOOL_SCHEMAS, *tool_schemas]
        if (
            voice_mode
            and device_id
            and self._voice_id is not None
            and self._voice_id.enabled
            and self._voice_id.voice_enroll_allowed
        ):
            tool_schemas = [VOICE_ENROLL_SCHEMA, *tool_schemas]
        if self._can_ring_phones():
            tool_schemas = [RING_PHONE_SCHEMA, *tool_schemas]
        if getattr(self, "_hass", None) is not None and self._feature_on(CONF_TOOL_LISTS):
            tool_schemas = [CREATE_LIST_SCHEMA, *tool_schemas]
        if self._ha_local is not None:
            ha_schemas = self._ha_local.get_schemas()
            if self._prune_schemas:
                # Opt-in since v0.9.27: pruning changes the tool list per
                # message, which busts the runtime's prompt prefix cache.
                ha_schemas = _prune_ha_local_schemas(message, ha_schemas)
            tool_schemas = [*ha_schemas, *tool_schemas]
        # Last on purpose: this model reacts to its neighbours in the list. A
        # tool placed next to set_area_state left a repeated light command
        # uncalled (12 of 12 replays, 2026-10-29).
        if getattr(self, "_scheduler", None) is not None:
            hass = getattr(self, "_hass", None)
            tell = (
                tell_schema(people_with_phones(hass).values())
                if hass is not None else TELL_SCHEMA
            )
            if not self._feature_on(CONF_TOOL_BROADCAST):
                tell = copy.deepcopy(tell)
                tell["function"]["description"] = tell["function"]["description"].replace(
                    " For every room use HassBroadcast.", ""
                )
            if self._feature_on(CONF_TOOL_CALENDAR):
                # Ours reads whole days; Home Assistant's reads "today from
                # now" or a week, and tomorrow's events came out as today's.
                tool_schemas = [
                    s for s in tool_schemas
                    if s.get("function", {}).get("name") not in HA_CALENDAR_TOOLS
                ]
            tool_schemas = [
                *tool_schemas, *SCHEDULER_TOOL_SCHEMAS, CALENDAR_READ_SCHEMA,
                CALENDAR_SCHEMA, CALENDAR_REMOVE_SCHEMA, tell,
                MOVE_MUSIC_SCHEMA,
            ]
        if known := self._cameras():
            tool_schemas = [*tool_schemas, camera_schema(known)]
        off = self._tools_off()
        if off:
            tool_schemas = [
                s for s in tool_schemas if s.get("function", {}).get("name") not in off
            ]
        return tool_schemas

    async def _refresh_tools_while_starting(self) -> None:
        hass = getattr(self, "_hass", None)
        if hass is None or self._mcp is None or getattr(hass, "is_running", True) is not False:
            return
        refresh = getattr(self._mcp, "async_refresh_builtin", None)
        if refresh is None:
            return
        try:
            await refresh()
        except Exception:  # noqa: BLE001 — a turn must not fail over this
            _LOGGER.debug("AI Plugin: tool refresh during startup failed", exc_info=True)

    async def async_process(
        self,
        message: str,
        conversation_id: str,
        language: str,
        device_id: str | None = None,
        user_id: str | None = None,
        on_delta=None,
        sentence_trigger=None,  # Callable[[], Awaitable[str | None]] | None
        overheard_suspect: bool = False,
    ) -> str:
        """Process a user message and return the assistant's reply.

        The whole turn counts as running (see _turn_begin) from its first
        line, so a prompt read-in never starts or goes on during it.
        """
        self._turn_begin()
        live_token, live_started = self._live_begin(message, conversation_id, device_id)
        on_delta = self._live_tap(on_delta)
        reply: str | None = None
        failure: BaseException | None = None
        try:
            reply = await self._process_turn(
                message,
                conversation_id,
                language,
                device_id,
                user_id,
                on_delta,
                sentence_trigger=sentence_trigger,
                overheard_suspect=overheard_suspect,
            )
            return reply
        except BaseException as err:
            failure = err
            raise
        finally:
            self._live_end(live_token, live_started, reply, failure, user_id)
            self._turn_end()

    def _live(self) -> LiveFeed | None:
        """This entry's live feed when it is on; None otherwise."""
        try:
            hass = getattr(self, "_hass", None)
            entry = getattr(self, "_entry", None)
            if hass is None or entry is None:
                return None
            live = (hass.data.get(DOMAIN) or {}).get(entry.entry_id, {}).get("live")
        except Exception:  # noqa: BLE001
            return None
        return live if isinstance(live, LiveFeed) and live.enabled else None

    def _live_begin(self, message: str, conversation_id: str, device_id: str | None):
        """Open the turn in the live feed: (context token, start time)."""
        live = self._live()
        if live is None:
            return None, 0.0
        turn_id = live.start_turn(
            conversation_id=conversation_id,
            device_id=device_id,
            text=message,
            source="scheduled" if _IN_SCHEDULED_RUN.get() else "voice/text",
        )
        if turn_id is None:
            return None, 0.0
        return _LIVE_TURN.set(_LiveTurn(live, turn_id)), time.monotonic()

    def _live_tap(self, on_delta):
        """``on_delta`` with a copy of every sentence going to the live feed.

        Only the sanitised sentences the gate forwards pass through here, never
        what the model sent raw. The original listener is called first and
        unchanged; with the feed off (or at summary level) it is returned as is.
        """
        live = self._live()
        if on_delta is None or live is None or live.level != "full":
            return on_delta
        ctx = _LIVE_TURN.get()
        if ctx is None:
            return on_delta

        def _tap(sentence: str) -> None:
            try:
                on_delta(sentence)
            finally:
                _live_emit("reply_delta", text=sentence.strip())

        return _tap

    def _live_end(self, token, started: float, reply, failure, user_id) -> None:
        """Close the turn in the live feed and forget it."""
        if token is None:
            return
        ctx = _LIVE_TURN.get()
        try:
            if ctx is not None:
                claim = ctx.claim
                if claim is None:
                    claim = self._live_speaker(None, False, user_id, emit=False)
                fields = dict(
                    seconds=round(time.monotonic() - started, 2),
                    ok=failure is None,
                    tool_limit=ctx.tool_limit or isinstance(reply, _ToolLimitReply),
                    **claim,
                )
                if failure is not None:
                    fields["error"] = type(failure).__name__
                else:
                    fields["reply"] = reply or ""
                ctx.feed.emit(ctx.turn_id, "turn_finished", **fields)
        except Exception:  # noqa: BLE001 — the feed never fails a turn
            _LOGGER.debug("AI Plugin: live feed could not finish a turn", exc_info=True)
        finally:
            _LIVE_TURN.reset(token)

    def _live_speaker(self, speaker, checked: bool, user_id, *, emit: bool = True) -> dict:
        """The speaker fields for the live feed, emitted once as ``speaker``.

        A voice match or the signed-in person: a claim, never verified.
        """
        login_name = login_person = None
        try:
            hass = getattr(self, "_hass", None)
            if speaker is None and hass is not None:
                login_person = person_for_user(hass, user_id)
                login_name = self._signed_in_name(user_id)
        except Exception:  # noqa: BLE001
            login_name = login_person = None
        claim = speaker_claim(
            checked=checked,
            identity_name=getattr(speaker, "name", None),
            identity_person_id=getattr(speaker, "person_id", None),
            identity_score=getattr(speaker, "score", None),
            login_name=login_name if isinstance(login_name, str) else None,
            login_person_id=login_person if isinstance(login_person, str) else None,
        )
        ctx = _LIVE_TURN.get()
        if ctx is not None:
            ctx.claim = claim
        if emit:
            _live_emit("speaker", **claim)
        return claim

    async def _process_turn(
        self,
        message: str,
        conversation_id: str,
        language: str,
        device_id: str | None = None,
        user_id: str | None = None,
        on_delta=None,
        sentence_trigger=None,
        overheard_suspect: bool = False,
    ) -> str:
        """The turn itself; see async_process.

        Args:
            message: The user's text input.
            conversation_id: Stable ID for this conversation thread.
            language: BCP-47 language code (passed through from HA Assist).
            device_id: Optional device ID (used for voice mode detection
                       in future; currently unused in Week 1).
            sentence_trigger: Runs Home Assistant's sentence triggers for
                       this turn; their reply, or None when none matched.
            overheard_suspect: A short voice turn that may be talk in the
                       room after a false wake. When the model calls no tool
                       for it, the turn is taken back and TurnOverheard is
                       raised instead of a reply.

        Returns:
            The assistant's reply text.

        Raises:
            OrchestratorError: on provider failure.
        """
        # Voice mode = device has an assist_satellite entity (real voice
        # pipeline: mic → STT → conversation → TTS → speaker). Plain text
        # Assist (sidebar) and REST API calls also carry a device_id but
        # are NOT voice — they expect detailed, listable replies. The old
        # heuristic ``device_id is not None`` over-detected and forced the
        # voice prompt's "one short sentence" rule on every text query,
        # turning rich web_search results into vague summaries.
        # CONF_VOICE_MODE remains as an explicit override for installs
        # that want the compact prompt always.
        on_satellite = self._is_voice_device(device_id)
        voice_mode: bool = on_satellite or bool(
            self._entry.options.get(CONF_VOICE_MODE, False)
        )
        # Normalize HA's BCP-47 language ("de-DE", "fr-CA") to bare ISO 639-1.
        lang = (language or "en").split("-")[0].lower()
        # What this turn used, for the sidebar panel's activity list.
        self.last_turn: dict[str, list[str]] = {"tools": [], "safeguards": []}

        # Machine callback from HA's TimerManager (announce-mode timers set
        # a conversation_command that routes back to this agent at expiry).
        # Handle before shortcuts/history — this is not a user utterance.
        from ..const import TIMER_DONE_SENTINEL  # noqa: PLC0415
        if message.startswith(TIMER_DONE_SENTINEL):
            return await self._handle_timer_done(message, device_id, lang)

        # While Home Assistant is still starting, integrations bring their
        # tools without any entity changing (the calendar read was missing
        # from the list read at setup, so "Is anything on the calendar on
        # Saturday?" searched the web and an event was written, 2026-11-12,
        # 11 s before Home Assistant reported started). Read them again.
        await self._refresh_tools_while_starting()

        # A voice-enrollment session on this satellite owns the turn: the
        # answer is a voice sample, never a command (runs before shortcuts,
        # so "turn everything off" is recorded, not executed).
        if self._voice_id is not None and self._voice_id.enrollment_active(device_id):
            enroll_reply = await self._enroll_correction(message, device_id, lang)
            if enroll_reply is None:
                enroll_reply = await self._voice_id.async_enrollment_turn(message, device_id)
            if enroll_reply is not None:
                return enroll_reply
        if self._voice_id is not None and device_id:
            name_reply = self._enroll_request(message, device_id, lang)
            if name_reply is None:
                name_reply = self._enroll_name_answer(message, device_id, lang)
            if name_reply is not None:
                await self._context_mgr.add_turn(conversation_id, "user", message)
                await self._context_mgr.add_turn(conversation_id, "assistant", name_reply)
                return name_reply

        # "Stop" or "snooze" while an alarm rings: before everything else, or
        # the media shortcut takes "stop" and the alarm rings on.
        jobs_before: set[str] | None = None
        if getattr(self, "_scheduler", None) is not None:
            alarm_reply = await self._scheduler.async_handle_spoken(message, device_id, lang)
            if alarm_reply is not None:
                return alarm_reply
            jobs_before = {job.id for job in self._scheduler.jobs()}

        # Streaming gate: forward sentence-complete deltas to the voice
        # pipeline for early TTS — but only on turns where no verifier can
        # replace the reply and no suppression can blank it. Everything
        # else keeps the fully-buffered behaviour.
        stream_safe = (
            on_delta is not None
            and not self._reasoning_active()
            and not _is_state_set_query(message)
            and not _is_action_command(message)
            and not (self._web_search is not None and _is_online_query(message))
        )
        gate = _DeltaGate(
            on_delta if stream_safe else None,
            lang=lang,
            voice_mode=voice_mode,
            replaceable=_claim_a_check_may_replace,
        )
        # v0.5.15: no more [HOME CONTEXT] YAML dump. Small LLMs drown in it and
        # hallucinate their way through inventory questions. The model instead
        # calls discovery tools (list_areas / list_entities / get_entity /
        # search_entities) on demand. Volatile blocks ([CURRENT TIME],
        # [USER FACTS], [LAST ACTION]) ride in a late system message so this
        # prompt stays byte-stable for the runtime's prefix cache.
        system_prompt = await self._build_system_prompt(voice_mode)

        # Evict conversations idle for hours; HA mints a fresh id per Assist
        # session, so these maps otherwise grow for the process lifetime.
        for stale_id in self._context_mgr.evict_idle():
            self._conv_locks.pop(stale_id, None)
            self._last_entities.pop(stale_id, None)

        # A summary still being written gives way: one model serves every
        # turn, and a 17.7 s summary held the next turn for 7 s (2026-12-17).
        await self._cancel_summaries()

        # Serialise concurrent requests for the same conversation to prevent
        # interleaved history.
        async with self._get_conv_lock(conversation_id):
            # What was said to the user last, so a "yes" can confirm what it
            # named (removing a calendar event goes only then).
            _PREVIOUS_REPLY.set(next(
                (
                    m["content"]
                    for m in reversed(self._context_mgr.get_history(conversation_id))
                    if m.get("role") == "assistant" and isinstance(m.get("content"), str)
                    and m["content"]
                ),
                "",
            ))
            _OPEN_QUESTION.set("" if not _PREVIOUS_REPLY.get().rstrip().endswith("?") else " ".join((
                next(
                    (
                        m["content"]
                        for m in reversed(self._context_mgr.get_history(conversation_id))
                        if m.get("role") == "user" and isinstance(m.get("content"), str)
                    ),
                    "",
                ),
                _PREVIOUS_REPLY.get(),
            )))
            # A recipient's name misheard as another word ("aren't" for a
            # name): corrected before anything reads the message.
            if self._feature_on(CONF_TOOL_MESSAGES) and getattr(self, "_hass", None) is not None:
                try:
                    heard = with_heard_name(
                        message, _PREVIOUS_REPLY.get(),
                        people_with_phones(self._hass).values(), lang,
                    )
                except Exception:  # noqa: BLE001 — the turn goes on as heard
                    _LOGGER.debug("AI Plugin: name correction failed", exc_info=True)
                    heard = message
                if heard != message:
                    _LOGGER.info("AI Plugin: heard %r as %r", message[:80], heard[:80])
                    message = heard

            # An answer to "Which station?" asks for that station.
            station_request = as_station_request(message, _PREVIOUS_REPLY.get(), lang)
            if station_request != message:
                _LOGGER.info("AI Plugin: %r answers which station: %r", message[:80], station_request[:80])
                message = station_request

            # An answer to "Which device do you mean?" finishes the command
            # that found nothing: "Turn off backlight." then "Bed right?" is
            # "Turn off bed right." (2026-11-27).
            device_request = self._as_device_answer(message, conversation_id, device_id, lang)
            if device_request != message:
                _LOGGER.info("AI Plugin: %r answers which device: %r", message[:80], device_request[:80])
                message = device_request

            # 1. Add user turn to history.
            await self._context_mgr.add_turn(conversation_id, "user", message)

            # 1a. "Broadcast." alone, then the message. Left to the model, the
            # answer never became a tool call: 0 of 12 in replay, and "I've
            # broadcast that you are here" with nothing sent on a real satellite
            # (2026-11-08). The answer goes before the shortcuts below, which
            # would act on its words.
            broadcast_reply = await self._broadcast_turn(
                message, conversation_id, device_id, lang
            )
            if broadcast_reply is not None:
                await self._context_mgr.add_turn(
                    conversation_id, "assistant", broadcast_reply
                )
                return broadcast_reply

            # An answer that sounds like a request was taken for one: "I am getting
            # hungry" got a restaurant search and "Hello, please make a dance" a
            # false "I've sent it" (0 of 12 sent in replay, 2026-11-08).
            message_reply = await self._message_answer_turn(
                message, conversation_id, device_id, user_id, lang
            )
            if message_reply is not None:
                await self._context_mgr.add_turn(
                    conversation_id, "assistant", message_reply
                )
                return message_reply

            # An automation with a sentence trigger for these words answers
            # them. After the answer turns above, for the same reason as the
            # goodbye below.
            if sentence_trigger is not None:
                trigger_reply = await sentence_trigger()
                if trigger_reply is not None:
                    _LOGGER.info("AI Plugin: a sentence trigger answered %r", message[:80])
                    await self._context_mgr.add_turn(
                        conversation_id, "assistant", trigger_reply
                    )
                    return trigger_reply

            # "I'm leaving.": a goodbye. Left to the model it was "noted" as a
            # fact, and the unbacked-claim check then said "I haven't saved
            # that" (2026-11-16). After the answer turns above, where the same
            # words can be the message to pass on.
            farewell = try_farewell(message, lang)
            if farewell is not None:
                await self._context_mgr.add_turn(conversation_id, "assistant", farewell)
                return farewell

            # "What did you just say?" after an automation spoke: the model
            # never saw those words and answered "I haven't said anything yet"
            # (2026-11-26). Quoted only when the announcement came after our
            # own last reply on this satellite; otherwise the model answers
            # from its history.
            recall = None
            if self._announcements is not None:
                try:
                    recall = self._announcements.answer(message, device_id, lang)
                except Exception:  # noqa: BLE001
                    _LOGGER.debug("AI Plugin: announcement recall failed", exc_info=True)
            if recall is not None:
                _LOGGER.info("AI Plugin: quoted the last announcement")
                await self._context_mgr.add_turn(conversation_id, "assistant", recall)
                return recall

            # 1b. Deterministic pre-LLM shortcut for "<attr> in <area>" questions.
            # Bypasses the tool loop entirely when we can answer from the
            # entity/area registry directly. ~50ms vs ~2-4s via the LLM, and
            # avoids fuzzy-resolve misses on multi-sensor rooms. Falls through
            # on any miss so the LLM still handles ambiguous/novel phrasings.
            try:
                shortcut_reply = try_shortcut(self._hass, message, lang=lang)
            except Exception:  # noqa: BLE001
                _LOGGER.debug("AI Plugin: shortcut raised", exc_info=True)
                shortcut_reply = None
            if shortcut_reply:
                _LOGGER.info(
                    "AI Plugin: shortcut hit for conv=%s", conversation_id
                )
                await self._context_mgr.add_turn(
                    conversation_id, "assistant", shortcut_reply
                )
                return shortcut_reply

            # 1c. Pre-LLM shortcut for media playback commands (pause, next,
            # skip, resume, stop). Small models hallucinate prose
            # confirmations without invoking media_command; this bypass
            # dispatches the service call deterministically and returns an
            # empty reply for TTS suppression.
            # A command for later must not be carried out now: the shortcuts
            # below all act at once and none of them reads a time.
            later = names_later_time(message, lang)

            # "When I say good night, ...": nothing can keep that yet. Left to
            # the model it answered "I have scheduled that" with no tool at all.
            if asks_for_phrase_routine(message, lang):
                refused = L.template("phrase_routine_refused", lang)
                await self._context_mgr.add_turn(conversation_id, "assistant", refused)
                return refused

            # Nothing can play in a second room as well. Left to the model, "Also
            # play in the bathroom." moved the music and left the kitchen silent,
            # and "also here" got "I have moved the music" with no move (2026-11-08).
            if (
                not later
                and self._ha_local is not None
                and asks_for_second_room(message, lang)
                and self._ha_local.music_players_playing()
            ):
                refused = L.template("second_room_refused", lang)
                await self._context_mgr.add_turn(conversation_id, "assistant", refused)
                return refused

            try:
                media_result = (
                    None if later
                    else await async_try_media_shortcut(
                        self._hass, message, lang=lang, device_id=device_id
                    )
                )
            except Exception:  # noqa: BLE001
                _LOGGER.debug("AI Plugin: media shortcut raised", exc_info=True)
                media_result = None
            moved = None if later else await self._move_music_shortcut(
                message, device_id, lang, on_satellite
            )
            if moved is not None:
                _LOGGER.info("AI Plugin: move-music shortcut hit for conv=%s", conversation_id)
                await self._context_mgr.add_turn(conversation_id, "assistant", moved)
                return moved
            if media_result is not None:
                handled, media_reply = media_result
                if handled:
                    _LOGGER.info(
                        "AI Plugin: media shortcut hit for conv=%s",
                        conversation_id,
                    )
                    await self._context_mgr.add_turn(
                        conversation_id, "assistant", media_reply
                    )
                    return media_reply

            # 1c2. Pre-LLM shortcut for plural-domain sweeps ("all lights
            # off", "alle Lichter aus"). Runs BEFORE the single-device
            # shortcut so a plural noun is never fuzzy-matched to one lamp.
            # Small models either promise the action without calling a tool
            # or omit the area (= "this room only"), leaving the rest of the
            # home untouched; this dispatches the sweep deterministically.
            try:
                sweep_result = None if later else await async_try_domain_sweep_shortcut(
                    self._hass, message, lang=lang, device_id=device_id,
                    confirm=not on_satellite,
                )
            except Exception:  # noqa: BLE001
                _LOGGER.debug("AI Plugin: sweep shortcut raised", exc_info=True)
                sweep_result = None
            if sweep_result is not None:
                handled, sweep_reply = sweep_result
                if handled:
                    _LOGGER.info(
                        "AI Plugin: sweep shortcut hit for conv=%s",
                        conversation_id,
                    )
                    await self._context_mgr.add_turn(
                        conversation_id, "assistant", sweep_reply
                    )
                    return sweep_reply

            # 1d. Pre-LLM shortcut for single named-device on/off commands
            # (all i18n languages). Small models mis-route "switch X on" /
            # "schalte X ein" (verb vs domain, or only "turn on X" word
            # order); this resolves the named device and dispatches the
            # service directly, returning an empty reply for TTS
            # suppression. Misses / ambiguous devices fall through to the LLM.
            touched: list[tuple[str, str]] = []
            try:
                action_result = None if later else await async_try_action_shortcut(
                    self._hass, message, lang=lang, device_id=device_id, touched=touched,
                    confirm=not on_satellite,
                )
            except Exception:  # noqa: BLE001
                _LOGGER.debug("AI Plugin: action shortcut raised", exc_info=True)
                action_result = None
            if action_result is not None:
                handled, action_reply = action_result
                if handled:
                    _LOGGER.info(
                        "AI Plugin: action shortcut hit for conv=%s",
                        conversation_id,
                    )
                    # Remember the device, so "put it to 60%" next turn
                    # finds it in [LAST ACTION] instead of the whole room.
                    self._remember_shortcut_target(conversation_id, touched)
                    await self._context_mgr.add_turn(
                        conversation_id, "assistant", action_reply
                    )
                    return action_reply

            # 1d2. "Where is my phone": ring it (Find my phone). Whose
            # phone it is needs the speaker, so this is the one shortcut that
            # starts voice ID; if the turn still goes to the LLM (nobody
            # recognised), step 3 reuses the same task.
            speaker_task: asyncio.Task | None = None
            owner = (
                match_find_phone(message, lang) if self._can_ring_phones() else None
            )
            if owner is not None:
                if (
                    not owner
                    and self._voice_id is not None
                    and voice_mode
                    and self._voice_id.should_identify(message, device_id, user_id)
                ):
                    speaker_task = asyncio.get_running_loop().create_task(
                        self._voice_id.async_identify(message, device_id)
                    )
                try:
                    phone_reply = await self._find_phone_shortcut(
                        owner, user_id, speaker_task, lang
                    )
                except Exception:  # noqa: BLE001
                    _LOGGER.debug("AI Plugin: phone shortcut raised", exc_info=True)
                    phone_reply = None
                if phone_reply:
                    _LOGGER.info(
                        "AI Plugin: phone shortcut hit for conv=%s", conversation_id
                    )
                    await self._context_mgr.add_turn(
                        conversation_id, "assistant", phone_reply
                    )
                    return phone_reply

            # 1e. Every shortcut missed, so this turn goes to the LLM: only
            # now is the voice fingerprinted (HA- and shortcut-handled turns
            # never are). It runs while the tool list and history are built
            # and is awaited just before the per-turn context needs it.
            if (
                speaker_task is None
                and self._voice_id is not None
                and voice_mode
                and self._voice_id.should_identify(message, device_id, user_id)
            ):
                speaker_task = asyncio.get_running_loop().create_task(
                    self._voice_id.async_identify(message, device_id)
                )

            # 2. Collect tool schemas: ha_local + memory + web_search + MCP
            # tools. Done before history budgeting so the context manager can
            # reserve space for what is actually sent this request — the
            # constructor-time estimate ran before MCP connected and never
            # covered the built-in schemas, so history could overrun num_ctx
            # and the runtime silently dropped the system prompt.
            tool_schemas = self._tool_schemas_for(message, voice_mode, device_id)
            self._note_prompt_head(system_prompt, tool_schemas, voice_mode)
            schema_tokens = self._context_mgr.estimate_tokens(str(tool_schemas))

            # 3. Volatile per-turn context (time, user facts, last action).
            speaker = None
            if speaker_task is not None:
                try:
                    speaker = await speaker_task
                except Exception:  # noqa: BLE001 — unknown speaker, carry on
                    _LOGGER.debug("AI Plugin: voice ID failed", exc_info=True)
                if speaker is not None:
                    # Memory reads and writes for this turn use the
                    # recognised person's store instead of the anonymous one.
                    user_id = speaker.memory_key
            if self._turn_speakers is None:
                self._turn_speakers = {}
            if device_id:
                if speaker is not None:
                    self._turn_speakers[device_id] = speaker.person_id
                elif speaker_task is not None:
                    # Checked and not recognised: memory writes are refused.
                    self._turn_speakers[device_id] = None
                else:
                    self._turn_speakers.pop(device_id, None)
            if _LIVE_TURN.get() is not None:
                self._live_speaker(speaker, speaker_task is not None, user_id)
            diary = getattr(self, "_diary", None)
            diary_owner = (
                self._speaking_person(device_id, user_id) if diary is not None else None
            )
            if diary is not None and asks_to_forget_diary(message, lang):
                gone = await diary.async_forget(diary_owner)
                self._diary_convs.pop(conversation_id, None)
                forgot = L.template(
                    "diary_forgotten" if gone else "diary_forgotten_none", lang
                )
                await self._context_mgr.add_turn(conversation_id, "assistant", forgot)
                return forgot
            volatile = await self._build_volatile_block(
                user_id,
                conversation_id,
                speaker=speaker.name if speaker else None,
                speaker_checked=speaker_task is not None,
                signed_in=self._signed_in_name(user_id),
                system_prompt=system_prompt,
                tool_tokens=schema_tokens,
            )
            notes, diary_texts = await self._diary_recall_block(
                message, conversation_id, diary_owner, system_prompt, schema_tokens
            )
            volatile = "\n\n".join(p for p in (volatile, notes) if p)
            self._diary_note(conversation_id, "user", message, diary_owner, lang)
            reserved_tokens = schema_tokens + self._context_mgr.estimate_tokens(volatile)

            # 4. The volatile block goes into history directly before the
            # newest user turn and stays there, so the next request repeats
            # this one byte for byte up to its new block and the runtime's
            # prefix cache covers the whole conversation. Sent but not kept,
            # the block made every follow-up re-read all history after the
            # system prompt: ~1.1 s for one web search's worth of history on
            # the voice model (2026-10-28), growing with every turn.
            if volatile:
                await self._context_mgr.add_before_last_user(
                    conversation_id, {"role": "system", "content": volatile}
                )
            messages = await self._context_mgr.get_messages(
                conversation_id, system_prompt, tool_tokens=schema_tokens
            )

            _LOGGER.debug(
                "Processing message for conv_id=%s lang=%s voice=%s msg_count=%d tools=%d",
                conversation_id,
                language,
                voice_mode,
                len(messages),
                len(tool_schemas),
            )

            # Token budget snapshot — one INFO line per user turn for observability.
            if _LOGGER.isEnabledFor(logging.INFO):
                report = self._context_mgr.budget_report(
                    system_prompt, messages, schema_tokens
                )
                log_fn = _LOGGER.warning if report["pct"] >= 0.80 else _LOGGER.info
                log_fn(
                    "AI Plugin budget conv=%s sys=%d tools=%d hist=%d total=%d/%d (%.0f%%)",
                    conversation_id,
                    report["system"],
                    report["tools"],
                    report["history"],
                    report["total"],
                    report["cap"],
                    report["pct"] * 100,
                )

            # Safeguards that changed this turn, logged once at its end so
            # each can be judged on what it did (helped or hurt).
            fired: list[str] = []
            # 5. Call LLM — native tool loop when tools available, plain
            #    completion otherwise.
            sent_messages = len(messages)
            try:
                if tool_schemas:
                    reply, tool_msgs = await self._tool_loop(
                        messages, tool_schemas, user_id, voice_mode, message,
                        device_id=device_id, language=language, gate=gate,
                    )
                elif gate.active:
                    response = await self._provider.async_chat_stream(
                        messages, on_delta=gate.feed
                    )
                    reply = response.reply_text()
                    tool_msgs = []
                else:
                    reply = await self._provider.async_complete(messages)
                    tool_msgs = []
            except Exception as exc:
                # The first request failed before any tool ran: nothing in the
                # home changed, so another agent may take the turn.
                if isinstance(exc, BackendUnreachable) and len(messages) == sent_messages:
                    exc.nothing_done = True
                # Roll back the user turn so history stays consistent.
                await self._context_mgr.remove_last_turn(conversation_id)
                raise

            model_reply = reply
            # The tool calls ran out (here or in a retry below): from then on
            # no tool may run this turn, no retry may start one, and the reply
            # ends in the question whether to go on, however the checks below
            # change what came before it.
            limit_hit = isinstance(reply, _ToolLimitReply)
            # 5a. A short turn that read like talk in the room ("Little white
            # flowers on it." after a false wake, 2026-12-05) and gave the
            # model nothing to do: no reply, before any retry below could
            # push it into acting ("Two more episodes and then bed" came back
            # as a reminder claimed but never set, in replay).
            if overheard_suspect and not any(m.get("tool_calls") for m in tool_msgs):
                await self._context_mgr.remove_last_turn(conversation_id)
                self._diary_drop_user_turn(conversation_id)
                self.last_turn = {"tools": [], "safeguards": ["overheard"]}
                raise TurnOverheard
            # 5b. Grounding verifier: if the user asked a state-set question
            # ("any lights on?", "which switches are off?") and the tool loop
            # never called list_entities, the model is answering from imagination.
            # Inject a corrective system turn and re-run the tool loop ONCE.
            #
            # Grounding retries (5b-5d) are informational — a call to an
            # actuator in them is refused (blocked=_WRITE_TOOL_NAMES), so a
            # retry can never re-execute the turn's action (double next-track,
            # double toggle). The schemas stay the full set for the prompt
            # cache (see RETRY_WRITE_REFUSED). 5e runs the actuators: forcing
            # the action is its purpose.
            readonly_schemas = _readonly_schemas(tool_schemas)
            if (
                not limit_hit
                and readonly_schemas
                and _is_state_set_query(message)
                and not _any_list_entities_call(tool_msgs)
                # media_command('status') already grounds media questions
                # ("what's playing?") deterministically — a list_entities
                # retry would only add tool-loop latency.
                and not _any_media_status_call(tool_msgs)
                # "Are any timers running?" and "What alarms are on?" have tools
                # of their own. The retry made the model read its whole prompt
                # in again (6-8 s), to answer from the wrong tool.
                and not _any_tool_call(tool_msgs, "timer_status")
                and not _any_tool_call(tool_msgs, "list_scheduled")
            ):
                fired.append("state_set_retry")
                _LOGGER.info(
                    "AI Plugin: grounding retry — state-set query had no list_entities call"
                )
                messages.append({
                    "role": "system",
                    "content": (
                        "CRITICAL: The user asked about the CURRENT state across a domain "
                        "(e.g. which lights are on, any windows open). You did NOT call "
                        "list_entities. Answering from memory is wrong. Call "
                        "list_entities(domain: ..., state: ...) now, then answer from the "
                        "returned rows."
                    ),
                })
                try:
                    reply2, tool_msgs2 = await self._tool_loop(
                        messages, tool_schemas, user_id, voice_mode, message,
                        device_id=device_id, language=language,
                        blocked=_WRITE_TOOL_NAMES,
                    )
                    if isinstance(reply2, _ToolLimitReply):
                        limit_hit = True
                        reply = reply2
                        tool_msgs = tool_msgs + tool_msgs2
                    elif _any_list_entities_call(tool_msgs2):
                        reply = reply2
                        tool_msgs = tool_msgs + tool_msgs2
                except Exception:  # noqa: BLE001
                    _LOGGER.exception("AI Plugin: grounding retry failed — keeping original reply")

            # 5c. Fuzzy-resolve verifier: if get_entity returned a no-match
            # ("No entity matches 'bedroom temperature'. Try search_entities.")
            # and the model never fell back to search_entities, force the
            # fallback. Small models accept the miss and tell the user "can't
            # find" instead of broadening the search.
            missed_name = _get_entity_missed(tool_msgs)
            if (
                not limit_hit
                and missed_name is not None
                and readonly_schemas
                and not _any_tool_call(tool_msgs, "search_entities")
            ):
                fired.append("fuzzy_retry")
                _LOGGER.info(
                    "AI Plugin: fuzzy-resolve retry — get_entity(%r) missed, "
                    "search_entities was not called",
                    missed_name,
                )
                hint = (missed_name or "").strip() or "the requested entity"
                messages.append({
                    "role": "system",
                    "content": (
                        f"CRITICAL: get_entity returned no match for {hint!r}. "
                        "Do NOT tell the user you cannot find it. CALL "
                        "search_entities with a BROADER, single-keyword query "
                        "(e.g. 'temperature', 'bedroom', 'door', 'stehlampe') "
                        "— never the full phrase. Read the returned list, pick "
                        "the best match, then CALL get_entity with its "
                        "entity_id. Only after both tools have run, answer "
                        "the user from the returned state."
                    ),
                })
                try:
                    reply3, tool_msgs3 = await self._tool_loop(
                        messages, tool_schemas, user_id, voice_mode, message,
                        device_id=device_id, language=language,
                        blocked=_WRITE_TOOL_NAMES,
                    )
                    if isinstance(reply3, _ToolLimitReply):
                        limit_hit = True
                        reply = reply3
                        tool_msgs = tool_msgs + tool_msgs3
                    elif _any_tool_call(tool_msgs3, "search_entities"):
                        reply = reply3
                        tool_msgs = tool_msgs + tool_msgs3
                except Exception:  # noqa: BLE001
                    _LOGGER.exception(
                        "AI Plugin: fuzzy-resolve retry failed — keeping original reply"
                    )

            # 5d. Online-query grounding verifier: if the message clearly needs
            # live web data and web_search is available but was never called,
            # the model answered from stale training data. Orchestrator calls
            # web_search directly and injects results — no model cooperation.
            # Also fires on short follow-up questions referencing a prior
            # web search result ("when exactly did that happen?").
            # Only when the model used no tool at all: having read the house
            # (the weather entity, the to-do list), it did not answer from
            # training data, and the forced search replaced a grounded answer
            # with other cities' results (2026-10-27, 10-28).
            # Not when the reply came from a diary note: "Which film did I pick
            # last weekend?" was answered "Arrival" from the note, and the
            # search forced by "last weekend" would only bury it (2026-11-10).
            # Only for a question about the user, though: a note cannot say
            # what is on in Berlin today (see _speaks_of_the_user).
            _needs_search = (
                not limit_hit
                and self._web_search is not None
                and readonly_schemas
                and not tool_msgs
                and (
                    _is_online_query(message)
                    or _is_online_followup(message, tool_msgs)
                )
                and not (
                    _speaks_of_the_user(message)
                    and _answers_from_notes(reply, diary_texts)
                )
                # Someone who lives here is not a web topic: "What do you know
                # about Anna?" was answered from her facts, then the search for
                # "Anna" replaced it with a soccer league (2026-12-17).
                and not self._names_household_member(message)
            )
            if _needs_search:
                fired.append("forced_search")
                _LOGGER.info(
                    "AI Plugin: web-search grounding — orchestrator injecting mandatory search"
                )
                try:
                    _loc = await self._location.async_resolve()
                except Exception:  # noqa: BLE001
                    _loc = {}
                # Append today's date so DDG returns current results instead
                # of evergreen "check Eventbrite" style pages.
                _today = _date.today().strftime("%Y-%m-%d")
                _search_query = f"{message[:260]} ({_today})"
                _search_result = await self._web_search.async_search(
                    _search_query,
                    strip_urls=voice_mode,
                    near_user=False,
                    location=_loc or None,
                    language=(_loc or {}).get("language"),
                )
                messages.append({
                    "role": "system",
                    "content": (
                        "The user's question requires current information. "
                        f"Today's date is {_today}. "
                        "A web search was run automatically. Results:\n\n"
                        f"{_search_result}\n\n"
                        "Answer the user's question using ONLY the above search "
                        "results. Do not use your training data. State what the "
                        "results say; if they do not answer the question, say so."
                    ),
                })
                try:
                    reply4, tool_msgs4 = await self._tool_loop(
                        messages, tool_schemas, user_id, voice_mode, message,
                        device_id=device_id, language=language,
                        blocked=_WRITE_TOOL_NAMES,
                    )
                    reply = reply4
                    tool_msgs = tool_msgs + tool_msgs4
                    limit_hit = limit_hit or isinstance(reply4, _ToolLimitReply)
                except Exception:  # noqa: BLE001
                    _LOGGER.exception(
                        "AI Plugin: web-search grounding retry failed — keeping original reply"
                    )

            # 5e. Action-command grounding verifier: short STT inputs like
            # "Lights on." / "Bedroom off." make weak local models narrate
            # ("I'll turn the lights on.") instead of calling an actuator
            # tool. _strip_narration then produces an empty reply and the
            # user gets the "couldn't produce" fallback while the device
            # stays off. Inject a corrective and re-run once.
            if (
                not limit_hit
                and tool_schemas
                and _is_action_command(message)
                # A list request has its own retry below (5f), with the list
                # tools and an instruction about lists, not about lights.
                and not asks_to_add_to_list(message)
                and not _any_actuator_call(tool_msgs)
                and not self._brought_tool_ran(tool_msgs)
                # Only schedule_action can do it later, and it is switched off.
                and not (later and not self._feature_on(CONF_TOOL_ALARMS))
            ):
                fired.append("action_retry")
                _LOGGER.info(
                    "AI Plugin: action-command grounding retry — %r had no actuator call",
                    message[:80],
                )
                # "Execute now" would be exactly wrong for "in 30 minutes", so
                # that retry can only schedule; the actuators are not offered.
                retry_schemas = tool_schemas
                retry_blocked: frozenset[str] = frozenset()
                if later and any(
                    t.get("function", {}).get("name") == "schedule_action"
                    for t in tool_schemas
                ):
                    # Same list as the turn, for the prompt cache; only
                    # schedule_action may run.
                    retry_blocked = _WRITE_TOOL_NAMES - {"schedule_action"}
                elif later:
                    retry_schemas = [
                        *_readonly_schemas(tool_schemas),
                        *[
                            t for t in SCHEDULER_TOOL_SCHEMAS
                            if t["function"]["name"] == "schedule_action"
                        ],
                    ]
                messages.append({
                    "role": "system",
                    "content": (
                        "CRITICAL: The user wants this done LATER "
                        f"({message!r}). CALL schedule_action with the command "
                        "and in_minutes or at. Do not do it now and do not "
                        "start a timer."
                    ) if later else (
                        "CRITICAL: The user issued an ACTION command "
                        f"({message!r}). You must CALL a tool to execute it — "
                        "do NOT just say 'I'll turn it on'. For whole-home "
                        "actions ('all lights on', 'all lights off', 'all "
                        "off'): CALL set_area_state(area: 'all', "
                        "domain: 'light', action: 'turn_on') (or 'turn_off') — "
                        "area: 'all' is required, omitting it means this room "
                        "only. For one room: pass that room as area. "
                        "For a specific device: CALL "
                        "search_entities then HassTurnOn/HassTurnOff with the "
                        "returned entity_id. Pick the most likely interpretation "
                        "from context — do not ask for clarification. Execute now."
                    ),
                })
                try:
                    reply5, tool_msgs5 = await self._tool_loop(
                        messages, retry_schemas, user_id, voice_mode, message,
                        device_id=device_id, language=language,
                        blocked=retry_blocked,
                    )
                    if isinstance(reply5, _ToolLimitReply):
                        limit_hit = True
                        reply = reply5
                        tool_msgs = tool_msgs + tool_msgs5
                    elif _any_actuator_call(tool_msgs5):
                        reply = reply5
                        tool_msgs = tool_msgs + tool_msgs5
                    elif _is_action_promise(reply5) or _is_action_promise(reply):
                        # Both attempts narrated instead of acting. Speaking
                        # "I'll turn off all the lights" now would tell the
                        # user the action succeeded while nothing moved —
                        # replace it with the truth.
                        fired.append("action_not_done")
                        _LOGGER.warning(
                            "AI Plugin: action command %r produced no actuator "
                            "call — replacing promise reply %r with failure "
                            "notice",
                            message[:80], (reply5 or reply)[:120],
                        )
                        reply = keep_or_replace(
                            reply5 or reply, _is_action_promise,
                            L.template("err_action_failed", lang),
                        )
                except Exception:  # noqa: BLE001
                    _LOGGER.exception(
                        "AI Plugin: action-command grounding retry failed — keeping original reply"
                    )

            # 5g. Music grounding verifier: the reply says music plays and no
            # tool was called (see promises_music_in_vain). Ask once more, with
            # the turn's whole tool list for the prompt cache; only play_music
            # may run.
            if (
                not limit_hit
                and not later
                and any(
                    t.get("function", {}).get("name") == "play_music"
                    for t in tool_schemas or []
                )
                and not self._brought_tool_ran(tool_msgs)
                and promises_music_in_vain(
                    message, reply, tool_msgs, answer=bool(_OPEN_QUESTION.get())
                )
            ):
                fired.append("music_retry")
                _LOGGER.info(
                    "AI Plugin: music grounding retry — %r got %r and no tool call",
                    message[:80], reply[:80],
                )
                messages.append({"role": "assistant", "content": reply})
                messages.append({
                    "role": "system",
                    "content": (
                        "CRITICAL: You told the user you would play music, but no tool "
                        "was called, so nothing is playing. CALL play_music now with "
                        "what your reply promised. If that is music they like, pass the "
                        "genres of their taste in [USER FACTS], comma separated, and set "
                        "from_taste to true. Call the tool; do not answer in text."
                    ),
                })
                try:
                    reply7, tool_msgs7 = await self._tool_loop(
                        messages, tool_schemas, user_id, voice_mode, message,
                        device_id=device_id, language=language,
                        blocked=_WRITE_TOOL_NAMES - {"play_music"},
                    )
                except Exception:  # noqa: BLE001
                    _LOGGER.exception("AI Plugin: music grounding retry failed")
                    reply7, tool_msgs7 = "", []
                if isinstance(reply7, _ToolLimitReply):
                    limit_hit = True
                    reply = reply7
                    tool_msgs = tool_msgs + tool_msgs7
                elif _any_tool_call(tool_msgs7, "play_music"):
                    reply = reply7
                    tool_msgs = tool_msgs + tool_msgs7
                else:
                    fired.append("music_not_played")
                    reply = keep_or_replace(
                        reply, claims_music_playing, L.template("err_action_failed", lang)
                    )

            # 5f. List-write grounding verifier: "Give me a recipe for Christmas
            # butter cookies and put the ingredients on the cookie baking list"
            # got the recipe and "I've added the ingredients" with no tool
            # call, and the claim check then replaced the whole reply, recipe
            # and all, with an error (2026-12-09). Ask once more for the list
            # write itself; the model has its own reply to take the items from.
            list_tools = [
                t for t in (tool_schemas or [])
                if t.get("function", {}).get("name") in _LIST_ADD_TOOL_NAMES
            ]
            if (
                not limit_hit
                and list_tools
                and asks_to_add_to_list(message)
                and not _list_write_landed(tool_msgs)
                and not self._brought_tool_ran(tool_msgs)
            ):
                fired.append("list_retry")
                _LOGGER.info(
                    "AI Plugin: list grounding retry — %r had no list write", message[:80]
                )
                messages.append({"role": "assistant", "content": reply or ""})
                messages.append({
                    "role": "system",
                    "content": (
                        "CRITICAL: The user asked to put things on a to-do list "
                        f"({message!r}), but no tool was called, so nothing was "
                        "added. CALL HassListAddItem now: name is the list, item is "
                        "the items, separated by commas. Call the tool; do not "
                        "answer in text."
                    ),
                })
                try:
                    reply6, tool_msgs6 = await self._tool_loop(
                        messages, list_tools, user_id, voice_mode, message,
                        device_id=device_id, language=language,
                    )
                except Exception:  # noqa: BLE001
                    _LOGGER.exception("AI Plugin: list grounding retry failed")
                    reply6, tool_msgs6 = "", []
                if isinstance(reply6, _ToolLimitReply):
                    # What the retry ran happened, so it is kept; the reply
                    # below ends in the question whether it landed or not.
                    limit_hit = True
                    tool_msgs = tool_msgs + tool_msgs6
                # The first reply's "I've added them" was a guess made before
                # anything was added (it named the shopping list for the cookie
                # baking list, 2026-12-09); the rest of it, the recipe, stays.
                if _list_write_landed(tool_msgs6):
                    if not isinstance(reply6, _ToolLimitReply):
                        tool_msgs = tool_msgs + tool_msgs6
                    name = written_list_name(tool_msgs6)
                    confirm = (
                        L.template("list_added", lang, label=name) if name else (reply6 or "")
                    )
                    reply = f"{without_claims(reply)}\n\n{confirm}".strip()
                else:
                    fired.append("list_not_added")
                    reply = keep_or_replace(
                        reply, claims_action_done, L.template("list_not_added", lang),
                        claim_needed=False,
                    )

            # 6. Append tool call/result messages then the assistant reply to history.
            for msg in tool_msgs:
                await self._context_mgr.add_raw_message(conversation_id, msg)
            narration_stripped = _strip_narration(reply, lang=lang)
            # When the entire reply was narration, prefer surfacing the
            # "couldn't produce" fallback (handled below in the empty-reply
            # branch) over playing back useless filler like "I'm checking
            # the temperature for you". Keep the partial-strip result when
            # there is real content left.
            if narration_stripped:
                stored_reply = narration_stripped
            elif reply.strip():
                fired.append("narration_only")
                _LOGGER.warning(
                    "AI Plugin: reply was pure narration (%r) — "
                    "downgrading to fallback so user isn't told an action "
                    "was taken when it wasn't",
                    reply[:120],
                )
                stored_reply = ""
            else:
                stored_reply = reply
            stored_reply = _strip_emoji(stored_reply) or stored_reply
            stored_reply = _strip_filler_closing(stored_reply) or stored_reply
            if voice_mode:
                stored_reply = _flatten_for_voice(stored_reply) or stored_reply

            # TTS suppression for actuator tool calls — the visible/audible
            # change IS the confirmation. Speaking "OK lights on" while the
            # lights are visibly on is redundant and annoying for voice
            # users. Only suppress for actual voice satellites; text Assist
            # still gets a confirmation since the user can't see the device.
            # All actuators are result-gated: a FAILED call performed no
            # visible change, so the model's explanation (or the empty-reply
            # fallback below) must reach the user instead of silence that
            # reads as success. A thermostat change is neither visible nor
            # audible, so a turn that touched one keeps its spoken reply.
            #
            # Suppression silences the reply only: history keeps what the
            # model said. With an empty assistant turn after the tool result,
            # the voice model treated the previous turn as unfinished, and a
            # repeated "Dim the light." got the missing confirmation ("I have
            # dimmed the lights for you.") or a stalled reply instead of a
            # tool call: 0 of 10 replays acted, the action-command retry had
            # to. With the confirmation kept, 10 of 10 acted on the first
            # reply. "Done." in its place did not help (0 of 10, all stalls).
            media_acted = _any_media_success(tool_msgs)
            actuator_acted = _any_actuator_success(tool_msgs)
            # The rule in the prompt alone left "I live in Utah." answered with
            # "I've noted that you live in Utah." and no tool call, 8 of 8 in
            # replay. A claim that nothing backs must not reach the user or
            # history, where the model would take it as true. Turns with other
            # tools stay out of this: "noted" can be about a calendar entry, or
            # come from a memory tool the user brought. With long-term memory
            # off it happened 18 of 18, and "say remember" would be no help.
            if (
                not tool_msgs or _remember_was_refused(tool_msgs)
            ) and claims_saved(stored_reply):
                fired.append("saved_claim")
                _LOGGER.info(
                    "AI Plugin: reply claimed a fact was saved, but none was: %r",
                    stored_reply[:120],
                )
                stored_reply = reply = keep_or_replace(
                    stored_reply,
                    claims_saved,
                    L.template(
                        "remember_not_saved"
                        if self._memory is not None
                        else "remember_not_saved_short",
                        lang,
                    ),
                )
            if _claims_unsent_message(message, stored_reply, tool_msgs):
                fired.append("sent_claim")
                _LOGGER.info(
                    "AI Plugin: reply claimed a message went out, but none did: %r",
                    stored_reply[:120],
                )
                stored_reply = reply = keep_or_replace(
                    stored_reply, claims_message_sent, L.template("message_not_sent", lang)
                )
            if _claims_undone_action(message, stored_reply, tool_msgs):
                fired.append("action_claim")
                _LOGGER.info(
                    "AI Plugin: reply claimed an action, but none was done: %r",
                    stored_reply[:120],
                )
                # "Name the device or the room" made no sense for a calendar
                # entry that was not found: the event is named in English and
                # the request was German (replay 3 of 3, 2026-11-10).
                stored_reply = reply = keep_or_replace(
                    stored_reply,
                    claims_change_made if tool_msgs else claims_action_done,
                    L.template(
                        "calendar_not_removed"
                        if _any_tool_call(tool_msgs, CALENDAR_REMOVE_TOOL)
                        else "err_action_failed",
                        lang,
                    ),
                )
            # What the jobs did this turn decides, not which tools were called:
            # a refused call changes nothing either.
            if jobs_before is not None:
                if {job.id for job in self._scheduler.jobs()} == jobs_before:
                    changed = claims_schedule_changed(stored_reply)
                    alert = claims_alert_set(stored_reply) and not self._waits_to_tell(
                        tool_msgs
                    )
                    if (changed or alert or claims_schedule_set(stored_reply)) and not (
                        self._brought_tool_ran(tool_msgs)
                    ):
                        fired.append("schedule_claim")
                        _LOGGER.info(
                            "AI Plugin: reply claimed a schedule change, but none was made: %r",
                            stored_reply[:120],
                        )
                        stored_reply = reply = keep_or_replace(
                            stored_reply,
                            lambda s: (
                                claims_schedule_changed(s)
                                or claims_schedule_set(s)
                                or (alert and claims_alert_set(s))
                            ),
                            L.template(
                                ("schedule_not_changed" if changed else "schedule_not_set")
                                if self._feature_on(CONF_TOOL_ALARMS)
                                else "schedule_switched_off",
                                lang,
                            ),
                        )
                elif limit_hit:
                    # A turn cut short is not trusted to cancel anything: the
                    # new job may be one of several a runaway loop made, and
                    # the old reminder would be gone for good. The old one
                    # stays, and the user is told that both can go off.
                    try:
                        kept = replaced_jobs(
                            self._scheduler, jobs_before, message, stored_reply, lang,
                            conservative=True,
                        )
                    except Exception:  # noqa: BLE001 — the reply must still go out
                        _LOGGER.exception("AI Plugin: could not look for replaced jobs")
                        kept = []
                    if kept:
                        fired.append("schedule_old_kept")
                        _LOGGER.info(
                            "AI Plugin: tool limit hit, so %d job(s) this turn may replace "
                            "were not cancelled: %s",
                            len(kept), [job.id for job in kept],
                        )
                        stored_reply = reply = (
                            f"{stored_reply.strip()} "
                            f"{L.template('schedule_old_kept', lang)}"
                        ).strip()
                else:
                    try:
                        replaced = await async_drop_replaced(
                            self._scheduler, jobs_before, message, stored_reply, lang
                        )
                    except Exception:  # noqa: BLE001 — the reply must still go out
                        _LOGGER.exception("AI Plugin: could not cancel replaced jobs")
                    else:
                        if replaced:
                            _LOGGER.info(
                                "AI Plugin: cancelled %d job(s) this turn replaced: %s",
                                len(replaced), [job.id for job in replaced],
                            )
            history_reply = stored_reply
            if limit_hit:
                live_ctx = _LIVE_TURN.get()
                if live_ctx is not None:
                    live_ctx.tool_limit = True
                # The question must be heard and read: no suppression for the
                # actions that ran before the limit (the lights came on, but
                # the user still has to be asked), and it is the last thing
                # said, after any check above has rewritten what came before.
                question = self._tool_limit_question(lang)
                if _IN_SCHEDULED_RUN.get():
                    question = L.template("note_tool_limit_incomplete", lang)
                stored_reply = f"{stored_reply.strip()} {question}".strip()
                reply = history_reply = stored_reply
            # Only a satellite stays silent: the voice-mode option shortens
            # replies everywhere, but in text chat or the companion app
            # nobody sees the device, and silence read as "did it work?".
            if limit_hit:
                pass
            elif (
                actuator_acted
                and on_satellite
                and not _any_unobservable_action(tool_msgs)
            ):
                stored_reply = ""
                reply = ""
            elif actuator_acted and not stored_reply.strip():
                reply = stored_reply = history_reply = L.template("action_done", lang)
            elif media_acted:
                # Music tools always suppress regardless of voice/text —
                # the audio change IS the confirmation and TTS would talk
                # over it on the same speaker.
                stored_reply = ""
                reply = ""
            elif not stored_reply.strip():
                # Defensive: small models occasionally return empty content
                # with no tool calls (prompt/tool confusion). Surface a
                # user-facing fallback so TTS doesn't play silence.
                fired.append("empty_reply")
                _LOGGER.warning(
                    "AI Plugin: empty reply from model (conv=%s, tools_called=%d) — substituting fallback",
                    conversation_id, len(tool_msgs),
                )
                reply = L.template("err_no_answer", lang)
                stored_reply = reply
                history_reply = reply

            # Streaming epilogue: send whatever part of the processed reply
            # was not yet forwarded (or the whole reply when nothing was).
            # TTS-suppressed turns arrive here with an empty stored_reply —
            # flush_final sends nothing for those.
            self.last_turn = {
                "tools": [
                    tc.get("function", {}).get("name")
                    for m in tool_msgs for tc in m.get("tool_calls") or []
                ],
                "safeguards": list(fired),
            }
            if fired:
                _LOGGER.info(
                    "AI Plugin safeguard: %s | asked=%r | tools=%s | model=%r | final=%r",
                    ",".join(fired), message[:200],
                    [tc.get("function", {}).get("name") for m in tool_msgs for tc in m.get("tool_calls") or []],
                    (model_reply or "")[:300], (stored_reply or "")[:300],
                )
            gate.flush_final(stored_reply)

            await self._context_mgr.add_turn(conversation_id, "assistant", history_reply)
            self._diary_note(
                conversation_id, "assistant", history_reply,
                acted=self._turn_used_home_tools(tool_msgs),
            )
            await self._announce_thinking_refused()

            # Track last-controlled entities for explicit context injection.
            # Defensive: registry quirks (e.g. ComputedNameType) must never
            # propagate up and kill the user-facing reply.
            try:
                entity_ctx = self._extract_entity_context(tool_msgs)
            except Exception:  # noqa: BLE001
                _LOGGER.exception(
                    "AI Plugin: _extract_entity_context failed — skipping [LAST ACTION] update"
                )
                entity_ctx = None
            if entity_ctx:
                self._last_entities[conversation_id] = entity_ctx
            history_depth = len(self._context_mgr.get_history(conversation_id))
            _LOGGER.info(
                "AI Plugin: conv_id=%s history_depth=%d last_entity=%s",
                conversation_id, history_depth, self._last_entities.get(conversation_id),
            )

        # Summarize AFTER replying, in the background. Inline summarization
        # added a full LLM round-trip to whichever unlucky turn crossed the
        # soft limit; the hard truncation in get_messages covers the gap
        # until the background pass lands.
        if self._summarization_enabled:
            self._schedule_summarization(
                conversation_id, system_prompt, reserved_tokens
            )

        # "Broadcast something for me." comes in many wordings, and the model
        # asks what to say to them all. The answer then needs the same handling.
        if (
            not limit_hit
            and self._feature_on(CONF_TOOL_BROADCAST)
            and asks_what_to_broadcast(message, stored_reply, lang)
            and not _any_tool_call(tool_msgs, BROADCAST_TOOL_NAME)
        ):
            self.__dict__.setdefault("_broadcast_asked", {})[
                device_id or conversation_id
            ] = time.monotonic()

        if not limit_hit:
            self._note_message_question(stored_reply, tool_msgs, conversation_id, device_id, lang)
            self._note_device_question(message, tool_msgs, conversation_id, device_id)

        return stored_reply

    def _schedule_summarization(
        self, conv_id: str, system_prompt: str, tool_tokens: int
    ) -> None:
        """Run summarize_if_needed as a background task.

        Not under the conversation lock: the next turn would wait for the whole
        summary. It is cancelled when any turn starts (_cancel_summaries) and
        tried again after that turn; summarize_if_needed keeps turns added
        meanwhile."""

        async def _run() -> None:
            try:
                await self._context_mgr.summarize_if_needed(
                    conv_id, system_prompt, self._provider,
                    tool_tokens=tool_tokens,
                )
            except Exception:  # noqa: BLE001
                _LOGGER.warning(
                    "AI Plugin: background summarization failed", exc_info=True
                )

        if self._summary_tasks is None:
            self._summary_tasks = {}
        running = self._summary_tasks.get(conv_id)
        if running is not None and not running.done():
            return
        task = asyncio.get_running_loop().create_task(_run())
        self._summary_tasks[conv_id] = task
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _cancel_summaries(self) -> None:
        """Stop summaries still being written, so the model is free for a turn."""
        running = [t for t in (self._summary_tasks or {}).values() if not t.done()]
        self._summary_tasks = {}
        if not running:
            return
        for task in running:
            task.cancel()
        _LOGGER.info("AI Plugin: %d summary(ies) stopped for a new turn", len(running))
        # Let the request close, so the runtime stops generating before ours.
        await asyncio.wait(running, timeout=2)

    def _is_lookup_tool(self, name: str) -> bool:
        """Tools that reach out to the network (web search, page fetch, MCP
        servers such as Wikipedia) rather than HA, memory or enrollment.

        Home Assistant's own MCP tools are not look-ups: a slow HassTurnOn
        would otherwise say "one second", and since actuator
        replies are not spoken, that line would be all the user heard."""
        if self._ha_local is not None and name in self._ha_local.tool_names:
            return False
        if self._mcp is not None and self._mcp.is_home_assistant_tool(name):
            return False
        return (
            name not in MEMORY_TOOL_NAMES
            and name not in SCHEDULER_TOOL_NAMES
            and name not in (
                VOICE_ENROLL_TOOL, CALENDAR_TOOL, CALENDAR_REMOVE_TOOL,
                CALENDAR_READ_TOOL, TELL_TOOL, "move_music",
            )
        )

    def _lookup_key(self, name: str, arguments: object) -> str | None:
        """Identity of a look-up call within one turn, or None for tools that
        may rightly run twice (a second "volume up" is a second step)."""
        if not self._is_lookup_tool(name):
            return None
        import json as _json

        try:
            args = _json.dumps(arguments, sort_keys=True, ensure_ascii=False)
        except (TypeError, ValueError):
            return None
        return f"{name}:{' '.join(args.lower().split())}"

    async def _tool_loop(
        self,
        messages: list[dict],
        tool_schemas: list[dict],
        user_id: str | None = None,
        voice_mode: bool = False,
        user_message: str = "",
        device_id: str | None = None,
        language: str | None = None,
        gate: "_DeltaGate | None" = None,
        blocked: frozenset[str] = frozenset(),
    ) -> tuple[str, list[dict]]:
        """Run the tool loop; on a voice turn that is slow, the satellite
        first says "one second".

        The line starts when the model or a look-up tool is still busy after
        the wait-line delay (TOOL_WAIT_LINE_DELAY_S unless set in the
        options; 0 = never), so quick tools (time, calculator) and quick
        answers never trigger it. It is said at most once per turn. The reply
        is held until the line has played: otherwise the answer would talk
        over it, and the follow-up microphone would take the end of the line
        for the end of the answer.
        """
        wait = _WaitLine()
        try:
            return await self._run_tool_loop(
                messages, tool_schemas, user_id, voice_mode, user_message,
                device_id, language, gate, wait, blocked,
            )
        finally:
            if wait.timer is not None:
                wait.timer.cancel()
            if wait.task is not None and not wait.task.done():
                try:
                    await asyncio.shield(wait.task)
                except Exception:  # noqa: BLE001 — never fail the turn over it
                    pass

    def _tool_limit_question(self, lang: str) -> str:
        """The question asked at the tool call limit: the user's own
        wording from the options, else the translated one."""
        options = getattr(getattr(self, "_entry", None), "options", None)
        own = tool_limit_text(options) if isinstance(options, Mapping) else None
        return own or L.template("note_tool_limit", lang)

    def _wait_line_settings(self) -> tuple[float, str | None]:
        """(delay in seconds, own wording or None) from the options."""
        options = getattr(getattr(self, "_entry", None), "options", None)
        if not isinstance(options, Mapping):
            return TOOL_WAIT_LINE_DELAY_S, None
        delay = (
            wait_line_delay(options)
            if CONF_WAIT_LINE_DELAY in options
            else TOOL_WAIT_LINE_DELAY_S
        )
        return delay, wait_line_text(options)

    def _arm_wait_line(
        self, wait: "_WaitLine", name: str, voice_mode: bool,
        device_id: str | None, gate: "_DeltaGate | None",
    ) -> None:
        """Arm the line for a tool call; only look-ups get it."""
        if not self._is_lookup_tool(name):
            return
        self._arm_wait(wait, name, voice_mode, device_id, gate)

    def _arm_wait(
        self, wait: "_WaitLine", what: str, voice_mode: bool,
        device_id: str | None, gate: "_DeltaGate | None",
    ) -> None:
        """Say the wait line if ``what`` is still busy after the delay.
        Disarm with _disarm_wait once it is done."""
        if (
            wait.task is not None
            or wait.timer is not None
            or not voice_mode
            or not device_id
            or self._hass is None
            # A command that came due later: nobody is waiting at the
            # satellite, so a line out of nowhere would only startle.
            or _IN_SCHEDULED_RUN.get()
        ):
            return
        delay, text = self._wait_line_settings()
        if delay <= 0:
            return

        def _speak() -> None:
            wait.timer = None
            if wait.task is not None:
                return
            _LOGGER.debug("AI Plugin: %s is slow — saying the wait line", what)
            # The answer must not stream into TTS while the line plays.
            if gate is not None:
                gate.close()
            own = {"text": text} if text else {}
            wait.task = self._hass.async_create_task(
                satellite_speech.async_say(self._hass, device_id, "tool_wait", **own)
            )

        wait.timer = asyncio.get_running_loop().call_later(delay, _speak)

    @staticmethod
    def _disarm_wait(wait: "_WaitLine") -> None:
        if wait.timer is not None:
            wait.timer.cancel()
            wait.timer = None

    async def _run_tool_loop(
        self,
        messages: list[dict],
        tool_schemas: list[dict],
        user_id: str | None,
        voice_mode: bool,
        user_message: str,
        device_id: str | None,
        language: str | None,
        gate: "_DeltaGate | None",
        wait: "_WaitLine",
        blocked: frozenset[str] = frozenset(),
    ) -> tuple[str, list[dict]]:
        """Run the native function-calling loop: call LLM → execute tools → repeat.

        A call to a tool in ``blocked`` is answered with RETRY_WRITE_REFUSED
        and not run; it stays out of the returned history, so nothing later
        takes it for an action that happened.

        Returns (reply_text, history_messages) where history_messages is the
        list of tool-call assistant messages and tool-result messages in native
        OpenAI format.  Storing these in history gives the LLM full structured
        context on subsequent turns (entity IDs, results, etc.) — far more
        reliable than a text summary for pronoun/reference resolution.
        """
        import json as _json

        last_response = None
        history_messages: list[dict] = []
        seen_lookups: set[str] = set()
        room_colour: tuple[str, str] | None = None
        valid_tool_names = {
            s.get("function", {}).get("name")
            for s in tool_schemas
            if s.get("function", {}).get("name")
        }

        action_command = _is_action_command(user_message)
        acted = False
        for iteration in range(self._max_tool_iterations):
            # Only the first reply to an action command is capped: later
            # ones answer from tool results and may need to say more.
            # Reasoning counts against the same limit, so with it on the cap ran
            # out before the tool call: "Turn on the light." failed 4 of 4.
            cap = (
                {"max_tokens": ACTION_FIRST_REPLY_MAX_TOKENS}
                if action_command and iteration == 0 and not self._reasoning_active()
                else {}
            )
            # A slow model gets the wait line too; the first streamed text
            # disarms it, so an answer already being spoken is never
            # talked over. Not on a device command, nor once a device has
            # changed: the change itself shows the request was heard, and a
            # speaker plays the line seconds after it is sent, so it came
            # after the light had already dimmed (bedroom, 2026-12-12).
            if not (action_command or acted):
                self._arm_wait(wait, "the model", voice_mode, device_id, gate)
            model_started = time.monotonic()
            model_ok = False
            _live_emit(
                "model_request",
                iteration=iteration + 1,
                max_iterations=self._max_tool_iterations,
            )
            try:
                if gate is not None and gate.active:
                    # Drop any unemitted tail from the previous iteration —
                    # prose preceding a tool call is narration, never speech.
                    gate.new_response()

                    def _feed(delta: str, _feed=gate.feed) -> None:
                        if delta:
                            self._disarm_wait(wait)
                        _feed(delta)

                    response = await self._provider.async_chat_stream(
                        messages, tool_schemas, on_delta=_feed, **cap
                    )
                else:
                    response = await self._provider.async_chat(
                        messages, tool_schemas, **cap
                    )
                model_ok = True
            except BackendUnreachable:
                raise
            except OrchestratorError:
                # A server that cannot take a picture refuses the request:
                # answer without it rather than fail the turn.
                if not drop_pictures(messages, history_messages):
                    raise
                _LOGGER.warning("AI Plugin: the model server refused a camera picture")
                continue
            finally:
                self._disarm_wait(wait)
                _live_emit(
                    "model_done",
                    iteration=iteration + 1,
                    ok=model_ok,
                    seconds=round(time.monotonic() - model_started, 2),
                )
            last_response = response

            if not response.has_tool_calls:
                reply_text = response.reply_text()
                # Raw-tool-syntax catcher: small models sometimes write
                # `tool_name(args)` into content instead of emitting a
                # structured tool_call. Recover by parsing and executing.
                recovered = _parse_raw_tool_call(reply_text, valid_tool_names)
                if recovered is not None:
                    # Model wrote a pseudo tool call as prose — nothing it
                    # says this turn is trustworthy enough to stream.
                    if gate is not None:
                        gate.close()
                    rec_name, rec_args = recovered
                    _LOGGER.info(
                        "AI Plugin: recovered raw tool-call from content: %s(%s)",
                        rec_name, rec_args,
                    )
                    if rec_name in blocked:
                        messages.append({"role": "assistant", "content": reply_text})
                        messages.append({"role": "system", "content": RETRY_WRITE_REFUSED})
                        continue
                    call_id = f"call_recovered_{iteration}"
                    assistant_msg = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": rec_name,
                                "arguments": _json.dumps(rec_args),
                            },
                        }],
                    }
                    messages.append(assistant_msg)
                    history_messages.append(assistant_msg)
                    _live_emit("tool_call", name=rec_name, arguments=rec_args, recovered=True)
                    recovered_started = time.monotonic()
                    result = await self._dispatch_tool(
                        rec_name, rec_args, user_id, voice_mode, user_message,
                        device_id=device_id, language=language,
                        available_tools=valid_tool_names,
                    )
                    result = self._with_time_left(rec_name, rec_args, user_message, result)
                    _live_emit(
                        "tool_result",
                        name=rec_name,
                        ok=bool(tool_ok(result)),
                        seconds=round(time.monotonic() - recovered_started, 2),
                        result=str(result),
                    )
                    tool_msg = {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": str(result),
                        OK_KEY: tool_ok(result),
                    }
                    add_tool_result(messages, history_messages, tool_msg, result)
                    continue
                return reply_text, history_messages

            _LOGGER.debug(
                "Tool loop iteration %d/%d: %d call(s): %s",
                iteration + 1,
                self._max_tool_iterations,
                len(response.tool_calls),
                [tc.name for tc in response.tool_calls],
            )

            for tc in response.tool_calls:
                msg = tc.to_assistant_message()
                messages.append(msg)
                if tc.name not in blocked:
                    history_messages.append(msg)

            results_from = len(messages)
            for tc in response.tool_calls:
                if tc.name in blocked:
                    _LOGGER.info("AI Plugin: %s refused in a look-up retry", tc.name)
                    _live_emit("tool_skipped", name=tc.name, reason="blocked")
                    messages.append(tc.to_tool_result_message(RETRY_WRITE_REFUSED))
                    continue
                lookup_key = self._lookup_key(tc.name, tc.arguments)
                if lookup_key is not None and lookup_key in seen_lookups:
                    _LOGGER.debug("AI Plugin: %s repeated with the same arguments — not run", tc.name)
                    _live_emit("tool_skipped", name=tc.name, reason="repeated")
                    msg = tc.to_tool_result_message(REPEATED_LOOKUP_RESULT.format(name=tc.name))
                    messages.append(msg)
                    history_messages.append(msg)
                    continue
                if lookup_key is not None:
                    seen_lookups.add(lookup_key)
                colour_scope = _room_colour_scope(tc.name, tc.arguments)
                if colour_scope is not None and room_colour is not None and (
                    colour_scope[0] == room_colour[0] and colour_scope[1] != room_colour[1]
                ):
                    _LOGGER.info(
                        "AI Plugin: second colour %r for the same room in one turn — not run",
                        colour_scope[1],
                    )
                    _live_emit("tool_skipped", name=tc.name, reason="room_colour")
                    msg = tc.to_tool_result_message(ROOM_COLOUR_REPLACED_RESULT)
                    messages.append(msg)
                    history_messages.append(msg)
                    continue
                if colour_scope is not None and room_colour is None:
                    room_colour = colour_scope
                self._arm_wait_line(wait, tc.name, voice_mode, device_id, gate)
                tool_started = time.monotonic()
                _live_emit("tool_call", name=tc.name, arguments=tc.arguments)
                result = await self._dispatch_tool(
                    tc.name, tc.arguments, user_id, voice_mode, user_message,
                    device_id=device_id, language=language,
                    available_tools=valid_tool_names,
                )
                result = self._with_time_left(tc.name, tc.arguments, user_message, result)
                _live_emit(
                    "tool_result",
                    name=tc.name,
                    ok=bool(tool_ok(result)),
                    seconds=round(time.monotonic() - tool_started, 2),
                    result=str(result),
                )
                _LOGGER.debug(
                    "AI Plugin: tool %s took %.2f s", tc.name, time.monotonic() - tool_started
                )
                self._disarm_wait(wait)
                if tc.name in _ACTUATOR_TOOL_NAMES:
                    acted = True
                if gate is not None and gate.active:
                    # Actuator turns get TTS-suppressed; get_entity misses
                    # trigger a reply-replacing verifier. Either way the
                    # final text is no longer streamable.
                    if tc.name in _ACTUATOR_TOOL_NAMES:
                        gate.close()
                    elif any(
                        p in (result or "").lower() for p in _MISS_RESULT_PATTERNS
                    ):
                        gate.close()
                add_tool_result(
                    messages, history_messages, tc.to_tool_result_message(result), result
                )

            if len(response.tool_calls) > 1:
                failed = {
                    id(m) for m in messages[results_from:]
                    if m.get(OK_KEY) is False
                }
                failed_last(messages, failed)
                failed_last(history_messages, failed)

            # A started voice enrollment speaks its own first question,
            # word for word: a paraphrase is not a question to answer, and a
            # failed start must never be reported as a success.
            enroll_reply = (self._enroll_replies or {}).pop(device_id, None) if device_id else None
            if enroll_reply:
                if gate is not None:
                    gate.close()
                return enroll_reply, history_messages

        _live_emit("tool_limit", iterations=self._max_tool_iterations)
        return (
            _ToolLimitReply(last_response.reply_text() if last_response else ""),
            history_messages,
        )

    def _reasoning_active(self) -> bool:
        """The option is on and the model has not refused it."""
        return bool(
            self._entry.options.get(CONF_ENABLE_THINKING, DEFAULT_ENABLE_THINKING)
        ) and getattr(self._provider, "thinking_refused", False) is not True

    async def _announce_thinking_refused(self) -> None:
        """Say once, where it will be seen, that the option has no effect.

        Settings refuse it for such a model, but a model chosen later or an
        option saved earlier still gets here. The turn is answered regardless.
        """
        if (
            getattr(self._provider, "thinking_refused", False) is not True
            or self._thinking_announced
            or self._hass is None
        ):
            return
        self._thinking_announced = True
        await self._hass.services.async_call(
            "persistent_notification",
            "create",
            {
                "title": "AI Plugin",
                "message": (
                    f"The model {self._entry.options.get(CONF_MODEL, '')} cannot "
                    "reason, so 'Enable model reasoning' has no effect. Replies "
                    "work as usual. Turn the option off or choose a model that can."
                ),
                "notification_id": "ai_plugin_no_reasoning",
            },
            blocking=False,
        )

    def _confine_to_this_room(
        self, name: str, arguments: dict, user_message: str, device_id: str | None
    ) -> tuple[dict, str | None]:
        """Hold "in here" to the satellite's room, whatever the model sent.

        "Switch every lamp in here to a different color" came back in replay
        with four rooms as the area (2026-11-03). A plain "Turn off the lights."
        means this room too: K2 Horizon sent area 'all' 25 of 49 times, and even
        after a success went on to lamps in other rooms (5 of 16). Returns the
        arguments to use, and a refusal when the named device is in another room.
        """
        if (
            name in _ROOM_FREE_INTENTS
            and not any(_s(arguments.get(k)).strip() for k in ("name", "area", "floor"))
            and not _USER_SAID_ALL_RE.search(user_message or "")
        ):
            # Home Assistant prefers the satellite's room only between devices
            # of the same name: with no name, area or floor at all, its intent
            # switches every match in the home. "Set the air purifier to 30%"
            # in the living room set both air purifiers (2026-11-12).
            room = self._this_room(device_id, user_message)
            if room is not None:
                return {**arguments, "area": room}, None
        if name not in _ACTUATOR_TOOL_NAMES or not (
            says_this_room(user_message) or is_generic_lights_command(user_message)
        ):
            return arguments, None
        room = self._this_room(device_id, user_message)
        if room is None:
            return arguments, None
        device = _s(arguments.get("name")).strip()
        if device:
            if self._named_device_elsewhere(device, room):
                return arguments, (
                    f"[Not changed: {device} is not in this room. Tell the user, "
                    "and name a device that is here.]"
                )
            return arguments, None
        if "area" in arguments or name in ("set_brightness", "set_area_state"):
            return {**arguments, "area": room}, None
        return arguments, None

    async def _broadcast_turn(
        self, message: str, conversation_id: str, device_id: str | None, lang: str
    ) -> str | None:
        """Ask what to announce, or announce the answer; None for any other turn.

        Kept per satellite, because the answer can arrive after a new wake word
        in a new conversation."""
        hass = getattr(self, "_hass", None)
        if hass is None or not self._feature_on(CONF_TOOL_BROADCAST):
            return None
        asked = self.__dict__.setdefault("_broadcast_asked", {})
        key = device_id or conversation_id
        asked_at = asked.pop(key, None)
        if asks_for_empty_broadcast(message, lang):
            asked[key] = time.monotonic()
            return L.template("broadcast_what", lang)
        if asked_at is None or time.monotonic() - asked_at > _BROADCAST_ANSWER_S:
            return None
        if cancels_broadcast(message, lang):
            return L.template("broadcast_cancelled", lang)
        result = await async_broadcast(
            hass, {"message": message}, language=lang, device_id=device_id
        )
        if not result_ok(result):
            _LOGGER.info("AI Plugin: broadcast of the answer failed: %s", result)
            return L.template("broadcast_failed", lang)
        return L.template("broadcast_sent", lang)

    def _note_message_question(
        self,
        reply: str,
        tool_msgs: list[dict],
        conversation_id: str,
        device_id: str | None,
        lang: str,
    ) -> None:
        """Remember that the model asked what to say to someone."""
        hass = getattr(self, "_hass", None)
        if (
            hass is None
            or _any_tool_call(tool_msgs, TELL_TOOL)
            or not self._feature_on(CONF_TOOL_MESSAGES)
        ):
            return
        person = person_asked_about(reply, lang, people_with_phones(hass).values())
        if person is not None:
            self.__dict__.setdefault("_message_asked", {})[
                device_id or conversation_id
            ] = (person, time.monotonic())

    def _note_device_question(
        self,
        message: str,
        tool_msgs: list[dict],
        conversation_id: str,
        device_id: str | None,
    ) -> None:
        """Remember a command whose device name found nothing."""
        if not _is_action_command(message) or _any_actuator_call(tool_msgs):
            return
        name = searched_name(message, tool_msgs)
        if name is not None:
            self.__dict__.setdefault("_device_asked", {})[
                device_id or conversation_id
            ] = (message, name, time.monotonic())

    def _as_device_answer(
        self, message: str, conversation_id: str, device_id: str | None, lang: str
    ) -> str:
        """``message`` as the command it finishes, or unchanged."""
        asked = self.__dict__.setdefault("_device_asked", {}).pop(
            device_id or conversation_id, None
        )
        if asked is None or time.monotonic() - asked[2] > _BROADCAST_ANSWER_S:
            return message
        if _is_action_command(message):
            return message
        bare = (message or "").strip().rstrip(".!?").strip()
        if any(rx.search(bare) for rx in L.pattern_list("broadcast_cancel", lang)):
            return message
        return as_device_request(message, asked[0], asked[1])

    async def _message_answer_turn(
        self,
        message: str,
        conversation_id: str,
        device_id: str | None,
        user_id: str | None,
        lang: str,
    ) -> str | None:
        """Send the answer to "What should I say to Anna?"; None for any other turn.

        It repeats the message, so a misheard one can be noticed."""
        pending = self.__dict__.setdefault("_message_asked", {}).pop(
            device_id or conversation_id, None
        )
        if pending is None or time.monotonic() - pending[1] > _BROADCAST_ANSWER_S:
            return None
        if corrects_message_target(message, lang):
            return None
        if cancels_broadcast(message, lang):
            return L.template("message_cancelled", lang)
        person = pending[0]
        _live_emit("tool_call", name=TELL_TOOL, arguments={"message": message, "person": person})
        tell_started = time.monotonic()
        result = await self._dispatch_tool(
            TELL_TOOL,
            {"message": message, "person": person},
            user_id=user_id,
            device_id=device_id,
            language=lang,
        )
        _live_emit(
            "tool_result",
            name=TELL_TOOL,
            ok=bool(tool_ok(result)),
            seconds=round(time.monotonic() - tell_started, 2),
            result=str(result),
        )
        if not tool_ok(result):
            _LOGGER.info("AI Plugin: sending the answer failed: %s", result)
            return L.template("message_not_sent", lang)
        return L.template("message_sent_to", lang, name=person, label=message)

    async def _move_music_shortcut(
        self, message: str, device_id: str | None, lang: str, on_satellite: bool
    ) -> str | None:
        """"Move the music here / to the bathroom", without the model.

        The model answered "nothing is playing" from its own conversation,
        without calling move_music, while another satellite's conversation
        had started the music in another room. A plain request
        needs no model: the tool finds what is playing in any room. Returns
        the reply, or None to leave the turn to the model (no plain request,
        no room and no "here", an unknown room, or another failure).
        """
        if (
            getattr(self, "_ha_local", None) is None
            or not self._feature_on(CONF_TOOL_MOVE_MUSIC)
        ):
            return None
        area = match_move_music(message)
        if area is None or (not area and not moves_here(message)):
            return None
        try:
            result = await self._ha_local.move_music(area, device_id)
        except Exception:  # noqa: BLE001
            _LOGGER.debug("AI Plugin: move-music shortcut failed", exc_info=True)
            return None
        room = area or self._ha_local._satellite_area_name(device_id) or ""
        if str(result).startswith("OK"):
            # Like the other media shortcuts: on a satellite the music moving
            # is the answer.
            return "" if on_satellite else L.template("music_moved", lang, label=room)
        if str(result).startswith("[Nothing is playing"):
            return L.template("music_nothing_to_move", lang)
        for prefix, key in (
            ("[It is already playing in ", "music_already_there"),
            ("[No speaker in ", "music_no_speaker"),
        ):
            if str(result).startswith(prefix):
                name = str(result)[len(prefix):].split(".")[0]
                return L.template(key, lang, label=name)
        return None

    def _move_destination(self, area: str, user_message: str, device_id: str | None) -> str:
        """The satellite's room for "move the music here", else the room as sent.

        The model is not told its room: from the kitchen, "to this room" moved
        the music to the living room (2026-11-08). A room named as the source, as
        in "the music in the bathroom", must not stop this.
        """
        if self._hass is None or not moves_here(user_message):
            return area
        area_id = _caller_area_id(self._hass, device_id)
        here = ar.async_get(self._hass).async_get_area(area_id) if area_id else None
        return here.name if here else area

    def _this_room(self, device_id: str | None, user_message: str) -> str | None:
        """The satellite's room, unless the message names a different one, as in
        "turn off the kitchen light from here"."""
        if not device_id or getattr(self, "_hass", None) is None:
            return None
        area_id = _caller_area_id(self._hass, device_id)
        if not area_id:
            return None
        area = ar.async_get(self._hass).async_get_area(area_id)
        if area is None:
            return None
        named = self._ha_local._area_named_in_message(user_message) if self._ha_local else None
        if named and named.lower() != area.name.lower():
            return None
        return area.name

    def _named_device_elsewhere(self, device: str, room: str) -> bool:
        """True when the name matches devices and none of them is in this room.
        A name that matches nothing is left to the tool, which says so."""
        ent_reg = er.async_get(self._hass)
        dev_reg = dr.async_get(self._hass)
        area_reg = ar.async_get(self._hass)
        needle = device.lower()
        found = False
        for eid, entry in ent_reg.entities.items():
            state = self._hass.states.get(eid)
            friendly = _s(state.attributes.get("friendly_name") if state else "").lower()
            if needle != eid.lower() and needle not in friendly:
                continue
            found = True
            area_id = entry.area_id
            if not area_id and entry.device_id:
                dev = dev_reg.async_get(entry.device_id)
                area_id = dev.area_id if dev else None
            area = area_reg.async_get_area(area_id) if area_id else None
            if area is not None and area.name.lower() == room.lower():
                return False
        return found

    def _speaker_unrecognised(self, device_id: str | None) -> bool:
        """True when voice ID checked this device's turn and knew nobody:
        facts said then would land in a store that is no one's."""
        turn = self._turn_speakers or {}
        return bool(device_id) and device_id in turn and turn[device_id] is None

    def _with_time_left(
        self, name: str, arguments: dict, user_message: str, result: str
    ) -> str:
        """A device looked up to answer how long it still needs: the result
        led by its remaining time, when an exposed sensor has it.

        "How much longer is the printer running?" looked "printer" up four
        times, found the switch, and was told the time cannot be seen, while a
        sensor of that printer said 34 minutes (2026-12-23). timer_status finds
        that sensor already; which of the two tools is called varies.
        """
        if (
            name not in _DEVICE_LOOKUP_ARGS
            or self._ha_local is None
            or not asks_time_left(user_message)
        ):
            return result
        device = str((arguments or {}).get(_DEVICE_LOOKUP_ARGS[name]) or "")
        try:
            found = self._ha_local.time_sensors_named(device)
        except Exception:  # noqa: BLE001 — an extra must not fail the lookup
            _LOGGER.debug("AI Plugin: looking for a remaining time failed", exc_info=True)
            return result
        if not found:
            return result
        return ToolResult(f"Time left: {'; '.join(found)}.\n\n{result}", ok=True)

    async def _dispatch_tool(
        self,
        name: str,
        arguments: dict,
        user_id: str | None = None,
        voice_mode: bool = False,
        user_message: str = "",
        device_id: str | None = None,
        language: str | None = None,
        available_tools: set[str] | None = None,
    ) -> str:
        """Route a tool call to ha_local, memory, web search, or MCP. Never raises."""
        arguments, refused = self._confine_to_this_room(
            name, arguments, user_message, device_id
        )
        if refused:
            return refused
        # A tool switched off under Configure -> Tools goes to an MCP server
        # that has one by that name, and is unknown otherwise.
        builtin = name not in self._tools_off()
        if (
            not builtin
            and name.startswith("Hass")
            and self._mcp is not None
            and self._mcp.is_home_assistant_tool(name)
        ):
            # Home Assistant's own announcement tool: left out with the feature,
            # so the user's own tool does it.
            return (
                f"[{name} is switched off in this assistant's settings. Use another "
                "tool for this, or tell the user it cannot be done here.]"
            )
        if builtin and self._ha_local is not None and name in self._ha_local.tool_names:
            return await self._ha_local.call_tool(
                name, arguments,
                device_id=device_id,
                language=language,
                user_message=user_message,
                available_tools=available_tools,
                announce_agent_id=self._timer_announce_agent_id(device_id),
            )
        if name == VOICE_ENROLL_TOOL and self._voice_id is not None:
            return self._start_voice_enrollment(arguments, device_id, language)
        if builtin and name == RING_PHONE_TOOL and self._can_ring_phones():
            return await self._ring_phone_tool(arguments, user_id, device_id, language)
        if builtin and name == CAMERA_TOOL and self._cameras():
            return await async_look(
                self._hass, arguments, self._ha_local._is_exposed,
                self._provider.async_sees_pictures,
            )
        if builtin and name == CREATE_LIST_TOOL and getattr(self, "_hass", None) is not None:
            return await async_create_list(self._hass, arguments)
        # A command that has come due is carried out now; putting it off again
        # could go on forever. The tool list stays the same: a different one
        # would make the next voice turn read the whole prompt in again (7-8 s).
        if _IN_SCHEDULED_RUN.get() and (
            name in SCHEDULER_WRITE_TOOL_NAMES or name in _TIMER_WRITE_TOOL_NAMES
        ):
            return "[This is due now. Carry out the command now with the device tools.]"
        if builtin and name in SCHEDULER_TOOL_NAMES and getattr(self, "_scheduler", None) is not None:
            return await async_call_scheduler_tool(
                self._scheduler,
                self._hass,
                name,
                arguments,
                device_id=device_id,
                user_id=user_id,
                person_id=self._speaking_person(device_id, user_id),
                language=language,
                user_message=user_message,
                resolve_person=self._resolve_person,
                is_exposed=(
                    self._ha_local._is_exposed if self._ha_local is not None else None
                ),
            )
        if builtin and name == TELL_TOOL and getattr(self, "_scheduler", None) is not None:
            speaker = self._speaking_person(device_id, user_id)
            state = self._hass.states.get(speaker) if speaker else None
            return await async_tell(
                self._hass,
                arguments,
                language=language,
                resolve_person=self._resolve_person,
                sender_name=state.attributes.get("friendly_name") if state else None,
            )
        if builtin and name == BROADCAST_TOOL_NAME and self._hass is not None:
            return await async_broadcast(
                self._hass, arguments, language=language, device_id=device_id
            )
        if builtin and name == "move_music" and self._ha_local is not None:
            area = self._move_destination(arguments.get("area") or "", user_message, device_id)
            return await self._ha_local.move_music(area, device_id)
        if builtin and name == CALENDAR_READ_TOOL and getattr(self, "_scheduler", None) is not None:
            return await async_read_events(
                self._hass, arguments, self._scheduler.now(),
                user_message=user_message, language=language,
                speaker=self._speaking_person(device_id, user_id),
                context=_OPEN_QUESTION.get(),
            )
        if builtin and name == CALENDAR_TOOL and getattr(self, "_scheduler", None) is not None:
            return await async_add_event(
                self._hass, arguments, self._scheduler.now(),
                user_message=user_message, language=language,
                speaker=self._speaking_person(device_id, user_id),
                context=_OPEN_QUESTION.get(),
            )
        if builtin and name == CALENDAR_REMOVE_TOOL and getattr(self, "_scheduler", None) is not None:
            return await async_remove_event(
                self._hass, arguments, self._scheduler.now(),
                user_message=user_message, previous_reply=_PREVIOUS_REPLY.get(),
                language=language,
                speaker=self._speaking_person(device_id, user_id),
                context=_OPEN_QUESTION.get(),
            )
        if name in MEMORY_TOOL_NAMES and self._memory is not None:
            if name in MEMORY_WRITE_TOOLS and self._speaker_unrecognised(device_id):
                _LOGGER.debug("AI Plugin: %s refused: voice not recognised", name)
                # Named for what it is: "nothing was saved" on a forget came out
                # as "I couldn't find that in my memory", with the fact listed
                # (2026-11-03), and the user could not know to try again.
                if name == "forget":
                    return (
                        "[Not removed: the speaker's voice was not recognised, so "
                        "their facts cannot be changed. Tell the user you did not "
                        "recognise their voice, so nothing was removed, and to try "
                        "again.]"
                    )
                return (
                    "[Not saved: the speaker's voice was not recognised, so nothing "
                    "can be stored for them. Tell the user you did not recognise "
                    "their voice, so nothing was saved, and to try again.]"
                )
            if (
                name == "remember"
                and user_message
                and not asks_to_remember(
                    user_message, (language or "en").split("-")[0].lower()
                )
            ):
                return (
                    "[Not saved: the user did not ask you to remember this. Do not "
                    "say it was saved or noted. Reply to what they said.]"
                )
            if name == "remember":
                who = self._fact_name(device_id, user_id)
                if who:
                    arguments = {
                        **arguments,
                        "fact": name_the_speaker(
                            str(arguments.get("fact") or ""), who, language or "en"
                        ),
                    }
            result = await self._memory.call_tool(
                name, arguments, user_id=user_id, user_message=user_message
            )
            if name == "recall":
                # The model may recall instead of reading the prompt: with only
                # the speaker's store, "what do you know about Anna?" came back
                # "No facts stored yet." (2026-12-13).
                household = await self._build_household_facts_block(
                    user_id, known=self._fact_name(device_id, user_id) is not None
                )
                if household:
                    result = f"{result}\n\n{household}"
            return result
        if name == "web_search" and self._web_search is not None:
            query = arguments.get("query", "")
            near_user = bool(arguments.get("near_user", False))
            try:
                location = await self._location.async_resolve()
            except Exception:  # noqa: BLE001
                _LOGGER.debug("AI Plugin: location resolve failed", exc_info=True)
                location = {}
            return await self._web_search.async_search(
                query,
                strip_urls=voice_mode,
                near_user=near_user,
                location=location or None,
                language=(location or {}).get("language"),
            )
        if name == "browse_url" and self._browse_url is not None:
            url = arguments.get("url", "")
            return await self._browse_url.async_browse(url, strip_urls=voice_mode)
        if self._mcp is not None:
            if name == "HassLightSet":
                arguments = hass_light_set_args(arguments)
            arguments = name_without_room(arguments)
            if name == "HassListAddItem":
                items = split_list_items(arguments.get("item"))
                if len(items) > 1:
                    # One entry per item, so each can be ticked off alone. It
                    # worked if any item went on: the joined text starts with
                    # the first item's result only.
                    parts = [
                        await self._mcp.call_tool(
                            name, {**arguments, "item": one},
                            device_id=device_id, user_id=user_id,
                        )
                        for one in items
                    ]
                    return ToolResult(
                        "\n".join(parts), ok=any(result_ok(p) for p in parts)
                    )
            arguments = widen_cover_classes(name, arguments)
            result = await self._mcp.call_tool(
                name, arguments, device_id=device_id, user_id=user_id
            )
            if not result_ok(result) and set(
                arguments.get("device_class") or ()
            ) & WINDOW_COVERINGS:
                fallback = await self._cover_fallback(name, arguments, device_id)
                if fallback is not None:
                    return fallback
            return result
        return f"[Tool {name!r} unavailable — no handler configured]"


    def _waits_to_tell(self, tool_msgs: list[dict]) -> bool:
        """True when something is there that will tell the user later: an
        alarm, reminder or alert, a running timer, or a timer started just now."""
        if self._scheduler.jobs() or _any_tool_call(tool_msgs, "start_timer"):
            return True
        try:
            return bool(timer_store.all_timers(self._hass))
        except Exception:  # noqa: BLE001 — no timers in Home Assistant
            return False

    def _resolve_person(self, name: str) -> str | None:
        """The person entity meant by a spoken name, also "Anna's"."""
        return resolve_owner(
            self._hass, name, speaker_person=None, find_person=self._find_person
        ) if name else None

    async def _cover_fallback(
        self, name: str, arguments: dict, device_id: str | None
    ) -> str | None:
        """Window coverings by the plugin's own code, when Home Assistant's
        intent matched none: a cover with no device class at all is never
        matched by a class. Only by area: a named device was meant by name."""
        ha_local = getattr(self, "_ha_local", None)
        if ha_local is None or arguments.get("name"):
            return None
        area = arguments.get("area") or None
        if area is None and not device_id:
            return None  # no room to keep it to: never every cover in the home
        try:
            if name == "HassSetPosition" and arguments.get("position") is not None:
                return await ha_local._set_cover_position(area, arguments["position"])
            if name in ("HassTurnOn", "HassTurnOff"):
                return await ha_local._set_area_state(
                    area, "cover", "turn_on" if name == "HassTurnOn" else "turn_off",
                    device_id=device_id,
                )
        except Exception:  # noqa: BLE001
            _LOGGER.debug("AI Plugin: cover fallback failed", exc_info=True)
        return None

    # ── conversation diary ──────────────────────────────────────────────────

    async def _diary_recall_block(
        self,
        message: str,
        conversation_id: str,
        owner: str | None,
        system_prompt: str,
        tool_tokens: int | None,
    ) -> tuple[str, list[str]]:
        """[EARLIER CONVERSATIONS] for this turn, or "", and the notes it holds.

        Device commands and two-word turns ("Thank you.") go without: nothing
        earlier helps them, and each note costs prompt time on every turn.
        """
        diary = getattr(self, "_diary", None)
        if diary is None or _is_action_command(message) or len(message.split()) < 3:
            return "", []
        try:
            entries = diary.recall(message, owner, getattr(self, "_diary_share", False))
        except Exception:  # noqa: BLE001
            _LOGGER.debug("AI Plugin diary: recall failed", exc_info=True)
            return "", []
        if not entries:
            return "", []
        meta = self.__dict__.setdefault("_diary_convs", {}).setdefault(
            conversation_id, _new_diary_conv()
        )
        meta["known"].update(e["text"] for e in entries)
        block = format_diary_block(entries, self._local_tz(), "someone in the home")
        texts = [e["text"] for e in entries]
        # Kept in history for the prompt cache: the same notes are not repeated.
        if await self._context_mgr.newest_block_is(
            conversation_id, DIARY_MARKER, block, system_prompt, tool_tokens
        ):
            return "", texts
        return block, texts

    def _diary_drop_user_turn(self, conversation_id: str) -> None:
        """Take the newest user line back out of the diary's notes."""
        meta = getattr(self, "_diary_convs", {}).get(conversation_id)
        if meta and meta["turns"] and meta["turns"][-1]["role"] == "user":
            meta["turns"].pop()

    def _diary_note(
        self,
        conversation_id: str,
        role: str,
        content: str,
        owner: str | None = None,
        language: str | None = None,
        acted: bool = False,
    ) -> None:
        """Keep the turn for the diary writer (history itself gets summarised).

        ``acted``: the reply came from the home (calendar, alarms, reminders,
        devices, saved facts), so the whole turn stays out. Those are kept
        where they live, and a note goes stale when they change: "the walk is
        on Saturday" was read back after the walk had been put on Friday, and
        the user was told of a walk today that was not there (2026-11-14).
        """
        if getattr(self, "_diary", None) is None:
            return
        meta = self.__dict__.setdefault("_diary_convs", {}).setdefault(
            conversation_id, _new_diary_conv()
        )
        if acted:
            if meta["turns"] and meta["turns"][-1]["role"] == "user":
                meta["turns"].pop()
            return
        if not content:
            return
        if role == "user":
            if meta["turns"] and meta["owner"] != owner:
                meta["mixed"] = True
            meta["owner"] = owner
            meta["language"] = (language or "en").split("-")[0]
        meta["turns"].append({"role": role, "content": content})
        meta["last"] = time.monotonic()
        meta["when"] = datetime.now(timezone.utc)

    def _turn_used_home_tools(self, tool_msgs: list[dict]) -> bool:
        """True when the turn called anything but a look-up on the web."""
        return any(
            not self._is_lookup_tool(tc.get("function", {}).get("name") or "")
            for m in tool_msgs or []
            for tc in m.get("tool_calls") or []
        )

    async def _async_diary_tick(self, _now=None) -> None:
        """Write the notes of conversations that went quiet; prune once a day."""
        diary = getattr(self, "_diary", None)
        if diary is None:
            return
        if any(lock.locked() for lock in self._conv_locks.values()):
            return  # a turn is running: the model is busy with it
        if any(not t.done() for t in (self._summary_tasks or {}).values()):
            return  # so is a summary
        now = time.monotonic()
        if now - self._diary_pruned > 86400:
            self._diary_pruned = now
            await diary.async_prune(self._diary_days)
        for conv_id, meta in list(self._diary_convs.items()):
            if now - meta["last"] < DIARY_QUIET_S:
                continue
            if not meta["turns"]:
                self._diary_convs.pop(conv_id, None)
                continue
            self._diary_convs.pop(conv_id, None)
            await self._async_write_diary(meta)
            if any(lock.locked() for lock in self._conv_locks.values()):
                return

    async def _async_write_diary(self, meta: dict) -> None:
        owner = None if meta.get("mixed") else meta.get("owner")
        hass = getattr(self, "_hass", None)
        state = hass.states.get(owner) if hass is not None and owner else None
        name = state.attributes.get("friendly_name") if state else None
        prompt = diary_prompt(
            meta["turns"], name, sorted(meta["known"]), meta.get("language") or "en",
            today=meta["when"].astimezone(self._local_tz()).date(),
        )
        if prompt is None:
            return
        try:
            reply = await asyncio.wait_for(self._provider.async_complete(prompt), 120)
        except Exception as exc:  # noqa: BLE001
            _LOGGER.info("AI Plugin diary: writing notes failed: %s", exc)
            return
        dated = [(t, u) for t, u in diary_notes(reply) if not diary_about_weather(t)]
        notes = [t for t, _u in dated]
        if notes and owner is None:
            notes = diary_unname(
                notes, self._household_names(), meta.get("language") or "en"
            )
        if notes:
            added = await self._diary.async_add(
                notes, owner=owner, owner_name=name,
                language=meta.get("language") or "en", when=meta["when"],
                until=[u for _t, u in dated],
            )
            _LOGGER.info("AI Plugin diary: %d note(s) written", len(added))

    def _household_names(self) -> list[str]:
        """The full and first names of everyone with a person in Home Assistant."""
        hass = getattr(self, "_hass", None)
        if hass is None:
            return []
        names: list[str] = []
        for state in hass.states.async_all("person"):
            full = str(state.attributes.get("friendly_name") or state.name or "").strip()
            if full:
                names.append(full)
                names.append(full.split()[0])
        return names

    def _local_tz(self):
        from zoneinfo import ZoneInfo  # noqa: PLC0415

        hass = getattr(self, "_hass", None)
        name = (getattr(getattr(hass, "config", None), "time_zone", None) or "") if hass else ""
        try:
            return ZoneInfo(name) if name else datetime.now().astimezone().tzinfo
        except Exception:  # noqa: BLE001
            return timezone.utc

    def _fact_name(self, device_id: str | None, user_id: str | None) -> str | None:
        """First name of who is speaking, for a fact saved about them."""
        hass = getattr(self, "_hass", None)
        if hass is None:
            return None
        person = self._speaking_person(device_id, user_id)
        state = hass.states.get(person) if person else None
        full = state.attributes.get("friendly_name") if state is not None else None
        if not isinstance(full, str) or not full.strip():
            return None
        return full.split()[0]

    def _signed_in_name(self, user_id: str | None) -> str | None:
        """The name of the person whose Home Assistant login this turn came in on."""
        hass = getattr(self, "_hass", None)
        person = person_for_user(hass, user_id) if hass is not None else None
        state = hass.states.get(person) if person else None
        return state.attributes.get("friendly_name") if state else None

    def _names_household_member(self, message: str) -> bool:
        """True when the message names a person of this home, by full or first name."""
        hass = getattr(self, "_hass", None)
        if hass is None or not message:
            return False
        try:
            states = hass.states.async_all("person")
        except Exception:  # noqa: BLE001
            return False
        for state in states:
            full = state.attributes.get("friendly_name")
            if not isinstance(full, str) or not full.strip():
                continue
            for name in {full.strip(), full.split()[0]}:
                if len(name) >= 2 and re.search(
                    rf"(?<!\w){re.escape(name)}(?!\w)", message, re.IGNORECASE
                ):
                    return True
        return False

    def _speaking_person(self, device_id: str | None, user_id: str | None) -> str | None:
        """The person entity of who is speaking: by voice, else by HA login."""
        speaker = (self._turn_speakers or {}).get(device_id) if device_id else None
        return speaker or person_for_user(self._hass, user_id)

    async def _run_scheduled_command(self, job: Job) -> str:
        """Carry out a command that has come due, as if said right now."""
        token = _IN_SCHEDULED_RUN.set(True)
        try:
            return await self.async_process(
                job.text,
                f"scheduled-{job.id}-{int(time.time())}",
                job.language,
                device_id=job.device_id,
                user_id=job.user_id,
            )
        finally:
            _IN_SCHEDULED_RUN.reset(token)

    def _can_ring_phones(self) -> bool:
        return getattr(self, "_hass", None) is not None and self._feature_on(
            CONF_TOOL_FIND_PHONE
        )

    def _cameras(self) -> dict[str, str]:
        """The cameras the model may look through, by name."""
        ha_local = getattr(self, "_ha_local", None)
        if ha_local is None or not self._feature_on(CONF_TOOL_CAMERA):
            return {}
        return cameras(getattr(self, "_hass", None), ha_local._is_exposed)

    def _feature_on(self, key: str) -> bool:
        """False when the feature is switched off under Configure -> Tools."""
        entry = getattr(self, "_entry", None)
        return entry is None or key not in features_off(entry.options)

    def _tools_off(self) -> frozenset[str]:
        """The built-in tools switched off under Configure -> Tools."""
        entry = getattr(self, "_entry", None)
        return tools_off(entry.options) if entry is not None else frozenset()

    def _brought_tool_ran(self, tool_msgs: list[dict]) -> bool:
        """True when a tool the user brought ran this turn: a script exposed
        through Home Assistant's MCP server, or another server's tool.

        Such a tool may have done what the reply says, so the checks for an
        unbacked claim and the action retry stay out. "Weck mich in einer
        Stunde" ran the user's own alarm script, and the retry then made the
        model call schedule_action as well (simon42 forum, 2026-11-11)."""
        ha_local = getattr(self, "_ha_local", None)
        own = {
            *(ha_local.tool_names if ha_local is not None else ()),
            *SCHEDULER_TOOL_NAMES, *MEMORY_TOOL_NAMES,
            VOICE_ENROLL_TOOL, RING_PHONE_TOOL, CALENDAR_TOOL, CALENDAR_REMOVE_TOOL,
            CALENDAR_READ_TOOL, TELL_TOOL, "move_music", "web_search", "browse_url",
            CAMERA_TOOL,
        } - self._tools_off()
        for m in tool_msgs:
            for tc in m.get("tool_calls") or []:
                name = tc.get("function", {}).get("name") or ""
                if (
                    name not in own
                    and not name.startswith("Hass")
                    and name not in _HOME_ASSISTANT_BUILTIN_TOOLS
                ):
                    return True
        return False

    def _find_person(self, name: str) -> str | None:
        return self._voice_id.find_person(name) if self._voice_id is not None else None

    async def _find_phone_shortcut(
        self,
        owner: str,
        user_id: str | None,
        speaker_task: asyncio.Task | None,
        lang: str,
    ) -> str | None:
        """Ring the phone a find-my-phone turn asks for; None hands the turn
        to the LLM, whose ring_phone tool asks whose phone it is."""
        speaker = person_for_user(self._hass, user_id)
        if speaker is None and speaker_task is not None:
            try:
                identity = await speaker_task
            except Exception:  # noqa: BLE001 — unknown speaker
                identity = None
            speaker = identity.person_id if identity is not None else None
        person_id = resolve_owner(
            self._hass, owner, speaker_person=speaker, find_person=self._find_person
        )
        if person_id is None:
            return None
        return await async_ring_phone(
            self._hass, person_id, lang, own=not owner and person_id == speaker
        )

    async def _ring_phone_tool(
        self,
        arguments: dict,
        user_id: str | None,
        device_id: str | None,
        language: str | None,
    ) -> str:
        """Tool handler: ring the named person's phone, else the speaker's.

        An unknown speaker gets a result naming the people who have a phone,
        so the model asks whose and calls again; nothing rings on a guess.
        """
        lang = (language or "en").split("-")[0].lower()
        name = str(arguments.get("person") or "").strip()
        speaker = (self._turn_speakers or {}).get(device_id) if device_id else None
        speaker = speaker or person_for_user(self._hass, user_id)
        person_id = resolve_owner(
            self._hass, name, speaker_person=speaker, find_person=self._find_person
        )
        if person_id is None:
            known = ", ".join(sorted(people_with_phones(self._hass).values()))
            heard = (
                f"The name {name!r} matches nobody. " if name
                else "The speaker's voice was not recognised. "
            )
            return (
                f"[No phone rang. {heard}Ask the user whose phone to ring "
                f"({known or 'nobody has a phone linked'}), then call ring_phone "
                "with that name.]"
            )
        reply = await async_ring_phone(
            self._hass, person_id, lang, own=not name and person_id == speaker
        )
        if reply is None:
            return (
                f"[No phone rang: {person_id} has no phone with the Home Assistant "
                "app linked to them. Tell the user.]"
            )
        return f"[Done. Tell the user, in their language: {reply}]"

    def _start_voice_enrollment(
        self, arguments: dict, device_id: str | None, language: str | None
    ) -> str:
        """Tool handler: begin a guided enrollment on the calling satellite.

        Without a usable name it asks, also when voice recognition has a
        person in mind: whoever wants their voice learned is often someone it
        gets wrong, and the answers would be saved as the other person's voice
        (2026-12-20). On success the first question becomes the reply
        verbatim (see _tool_loop); on failure the result says plainly that
        nothing started, so the model cannot announce a success.
        """
        vid = self._voice_id
        if not device_id or not vid.enabled or not vid.voice_enroll_allowed:
            return "[Voice enrollment is not available here. Nothing was started.]"
        name = str(arguments.get("person") or "").strip()
        person_id = vid.find_person(name) if name else None
        if person_id is None and not name and len(vid.persons()) == 1:
            person_id = next(iter(vid.persons()))
        if person_id is None:
            if self._enroll_ask is None:
                self._enroll_ask = {}
            self._enroll_ask[device_id] = (time.monotonic(), False)
            known = ", ".join(sorted(str(p["name"]) for p in vid.persons().values()))
            heard = f"The name {name!r} matches nobody. " if name else ""
            return (
                f"[Voice enrollment NOT started. {heard}Ask the user which of these "
                f"people they are: {known or 'none'}. Then call this tool again with "
                "that name.]"
            )
        lang = (language or "en").split("-")[0].lower()
        text = vid.start_enrollment(device_id, person_id, lang)
        if self._enroll_replies is None:
            self._enroll_replies = {}
        self._enroll_replies[device_id] = text
        return f"Voice enrollment started. Say exactly: {text}"

    def _enroll_request(self, message: str, device_id: str, lang: str) -> str | None:
        """"Learn my voice" (with or without "I'm <name>") starts the enrollment
        in code. Left to the model, a conversation where it had once failed was
        copied: "Learn my voice" got "Are you Anna or Ben?" with no tool call,
        so the answer had nothing to go to (2026-12-17)."""
        name = None
        for rx in L.pattern_list("voice_enroll_request", lang):
            found = rx.match((message or "").strip())
            if found:
                name = (found.groupdict().get("name") or "").strip() or None
                break
        else:
            return None
        if not self._voice_id.voice_enroll_allowed or not self._voice_id.enabled:
            return None
        result = self._start_voice_enrollment(
            {"person": name} if name else {}, device_id, lang
        )
        started = (self._enroll_replies or {}).pop(device_id, None)
        if started is not None:
            return started
        if "NOT started" not in result:
            return None
        return self._enroll_ask_who(device_id, lang)

    async def _enroll_correction(self, message: str, device_id: str, lang: str) -> str | None:
        """Someone says, in the middle of an enrollment, that it runs for the
        wrong person: "Learn my voice, I'm <name>" again, "I'm <name>" or "I'm
        not <name>". Its samples are taken back and it starts over for the
        right one. "Learn my voice. I'm ..." was saved as the first answer, and
        seven more followed, all under the other person's name (2026-12-20).
        """
        vid = self._voice_id
        session = vid.sessions.get(device_id)
        if session is None or not session.asked:
            return None  # chosen on the settings screen, not started yet
        text = (message or "").strip()
        if any(rx.match(text) for rx in L.pattern_list("voice_enroll_request", lang)):
            await vid.async_discard_enrollment(device_id, message)
            return self._enroll_request(message, device_id, lang)
        for rx in L.pattern_list("voice_enroll_name", lang):
            found = rx.match(text)
            if not found:
                continue
            # Only a close match: "I'm tired" is an answer, not a name.
            person_id = vid.find_person(found.group("name"), NAME_MATCH_STRONG)
            if person_id is None or (person_id == session.person_id) != bool(found.group("not")):
                return None
            await vid.async_discard_enrollment(device_id, message)
            if found.group("not"):
                return self._enroll_ask_who(device_id, lang)
            return vid.start_enrollment(device_id, person_id, lang)
        return None

    def _enroll_ask_who(self, device_id: str, lang: str) -> str:
        """Ask which person is speaking; the next answer is matched in code."""
        from ..voice_id.enrollment import prompts_for  # noqa: PLC0415

        if self._enroll_ask is None:
            self._enroll_ask = {}
        self._enroll_ask[device_id] = (time.monotonic(), False)
        names = ", ".join(sorted(str(p["name"]) for p in self._voice_id.persons().values()))
        return str(prompts_for(lang)["who"]).format(names=names)

    def _enroll_name_answer(self, message: str, device_id: str, lang: str) -> str | None:
        """The answer to "which of these people are you?" after the enrollment
        tool asked it, matched to a person in code.

        Left to the model, "I'm armed" (speech-to-text for "Arne") got "I didn't
        quite catch that", and every later "learn my voice" the same reply,
        copied (2026-12-17). The name match is fuzzy for such mishearings. A
        short answer that names nobody is asked again, once; anything longer
        goes on to the model as usual.
        """
        asked = (self._enroll_ask or {}).pop(device_id, None)
        if asked is None or time.monotonic() - asked[0] > _ENROLL_ASK_SECONDS:
            return None
        vid = self._voice_id
        text = (message or "").strip()
        for prefix in ("i'm ", "i am ", "it's ", "it is ", "this is ", "ich bin "):
            if text.casefold().startswith(prefix):
                text = text[len(prefix):]
                break
        person_id = vid.find_person(text) or vid.find_person(message)
        if person_id is not None:
            text = vid.start_enrollment(device_id, person_id, lang)
            _LOGGER.info("AI Plugin voice ID: enrollment name %r matched %s", message, person_id)
            return text
        if asked[1] or len(text.split()) > 4:
            return None
        from ..voice_id.enrollment import prompts_for  # noqa: PLC0415

        prompts = prompts_for(lang)
        names = ", ".join(sorted(str(p["name"]) for p in vid.persons().values()))
        self._enroll_ask[device_id] = (time.monotonic(), True)
        return f"{prompts['retry']} {str(prompts['who']).format(names=names)}"

    async def async_close(self) -> None:
        """Close provider/tool sessions and cancel background work."""
        # The read-in first, and waited for: its request must be gone before
        # the session it uses is closed.
        await self._async_stop_warmup()
        for task in list(getattr(self, "_bg_tasks", ())):
            task.cancel()
        if self._web_search is not None:
            await self._web_search.async_close()
        if self._browse_url is not None:
            await self._browse_url.async_close()
        await self._provider.async_close()
