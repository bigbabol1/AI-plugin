"""Keep the voice prompt read in by the model between turns.

Every voice turn starts with the same ~10k tokens: the static system
prompt and the tool schemas. Ollama keeps what it last read and only
reads what is new, so a turn normally starts in well under a second. It
has to read everything again (7-8 s on the voice model) whenever that
head changed since the last turn: after a restart, when an MCP server
connects late or reconnects with other tools, or after something else
used the model with a different prompt. Here a background check notices
such a change while nobody is talking and has the model read the new
head in ahead of the next voice turn.

Which servers get this is the provider's choice (the "Read the voice
prompt in ahead" setting): by default Ollama and any server on the home
network. A server that cannot be reached is asked again later, waiting
longer each time; one that refuses the request for good is not asked
again until the agent is set up again.

A turn with the same head as a read-in in progress leaves it running: it
needs that head read anyway, and stopping would throw away what was read
so far. A turn with another prompt (typed chat) stops it.

A server can also drop what it read after a while, or when something else
used it, without the head changing. With "Re-send the voice prompt
periodically" (voice_prompt_refresh_enabled, off by default) the same loop
sends the unchanged head again once voice_prompt_refresh_seconds (10 minutes
unless changed, 60 to 900) has passed since the model last got it (a
successful read-in, or a real voice turn). On Ollama the interval ends a
minute before keep_alive unloads the model (5 minutes when keep_alive is
empty), since a refresh after the unload only loads it again. Equal heads
alone never mean "still loaded". Which servers are read in at all stays the provider's
choice (prompt_warmup): the refresh never selects one, and a server the
provider does not warm is not asked. Unlike a read-in of a changed head,
which a voice turn with the same head lets finish, a refresh only keeps
something warm: any turn at all cancels it, so it never holds up a turn.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

from ..exceptions import WarmUpRefused
from ..const import VOICE_PROMPT_REFRESH_MIN_S
from ..option_values import voice_prompt_refresh_seconds

_LOGGER = logging.getLogger(__name__)

# How often the head is checked. A change must be seen on two checks in a
# row before it is read in, so MCP servers that are still connecting after
# a restart do not cause one read-in each.
WARM_CHECK_S = 30.0
# No read-in within this long after a turn: a follow-up may still come,
# and it must not queue behind a read-in.
WARM_IDLE_S = 60.0
# After a failed read-in the next one waits this long, doubling per
# failure in a row up to the cap, so a server that is off is not asked
# every check.
WARM_BACKOFF_S = 60.0
WARM_BACKOFF_MAX_S = 900.0
# Longest closing the agent waits for the loop to finish being cancelled.
WARM_CLOSE_TIMEOUT_S = 5.0
# A refresh lands at least this long before the server unloads the model:
# the loop looks every WARM_CHECK_S, so it can be that much late.
WARM_REFRESH_MARGIN_S = 2 * WARM_CHECK_S


def backoff_delay(failures: int) -> float:
    """Seconds to wait after ``failures`` failed read-ins in a row."""
    return min(WARM_BACKOFF_S * 2 ** min(max(failures - 1, 0), 10), WARM_BACKOFF_MAX_S)


def refresh_seconds(options: Any, unload_after: float | None = None) -> float | None:
    """The refresh interval in seconds, or None when there is no refresh.

    Off unless the refresh switch is on; the interval stays within its range
    (see voice_prompt_refresh_seconds). ``unload_after`` is how long the
    server keeps the model loaded while idle (Ollama's keep_alive), or None
    when it does not unload it. A refresh after the unload would only load
    the model again and still leave it cold for the next turn, so the
    interval ends WARM_REFRESH_MARGIN_S before it; when that leaves less
    than the minimum interval (keep_alive 0 or very short) there is no
    refresh.
    """
    interval = voice_prompt_refresh_seconds(options)
    if interval is None or unload_after is None:
        return interval
    cap = unload_after - WARM_REFRESH_MARGIN_S
    if cap < VOICE_PROMPT_REFRESH_MIN_S:
        return None
    return min(interval, cap)


def _retrieve(call: asyncio.Future) -> None:
    """Take a finished read-in's outcome, so a failure after the loop moved
    on is never reported as an exception nobody retrieved."""
    if not call.cancelled():
        call.exception()


def _head_key(system_prompt: str, tools: list[dict]) -> str:
    return json.dumps([system_prompt, tools], sort_keys=True, default=str)


def _tool_name(schema: dict) -> str:
    return str((schema.get("function") or {}).get("name") or "?")


def head_change(old: tuple | None, new: tuple) -> str:
    """Say what differs between two (system prompt, tools) heads."""
    if old is None:
        return "first since start"
    parts = []
    if old[0] != new[0]:
        parts.append("system prompt changed")
    before = {_tool_name(t): json.dumps(t, sort_keys=True, default=str) for t in old[1]}
    after = {_tool_name(t): json.dumps(t, sort_keys=True, default=str) for t in new[1]}
    if added := sorted(after.keys() - before.keys()):
        parts.append(f"{len(added)} tools added ({', '.join(added[:6])})")
    if removed := sorted(before.keys() - after.keys()):
        parts.append(f"{len(removed)} tools removed ({', '.join(removed[:6])})")
    if changed := sorted(n for n in after.keys() & before.keys() if after[n] != before[n]):
        parts.append(f"tools changed ({', '.join(changed[:6])})")
    return "; ".join(parts) or "tool order changed"


class PromptWarmupMixin:
    """Read-in of the voice prompt head. Mixed into Orchestrator."""

    # (key, system prompt, tools) of the head the model last read for a
    # voice turn, or None when that is unknown or another prompt came since.
    _warm_head: tuple | None = None
    _last_llm_at: float = 0.0
    # time.monotonic() when the model last got the head in _warm_head: a
    # successful read-in or a real voice turn.
    _warm_at: float = 0.0
    _voice_turn_seen: bool = False
    # The read-in request in flight and the head key it reads.
    _warm_call: asyncio.Future | None = None
    _warm_call_key: str | None = None
    # Whether that request only refreshes an unchanged head.
    _warm_call_refresh: bool = False
    _warm_task: Any = None
    # Turns running now: no read-in starts while one runs, however long.
    _turn_active: int = 0
    # The "keep_alive too short to refresh" line is logged once.
    _refresh_skip_logged: bool = False

    def _refresh_interval(self) -> float | None:
        """The refresh interval for this agent's options and server."""
        unload = getattr(self._provider, "idle_unload_seconds", None)
        unload_after = unload() if callable(unload) else None
        refresh = refresh_seconds(self._entry.options, unload_after)
        if (
            refresh is None
            and unload_after is not None
            and voice_prompt_refresh_seconds(self._entry.options) is not None
            and not self._refresh_skip_logged
        ):
            self._refresh_skip_logged = True
            _LOGGER.info(
                "AI Plugin: not re-sending the voice prompt: Ollama unloads the "
                "model %.0f s after a request (keep_alive), too soon to refresh "
                "before it",
                unload_after,
            )
        return refresh

    def _turn_begin(self) -> None:
        """A turn starts, before it awaits anything. A refresh in flight is
        cut off here, not only once the turn has built its prompt head: the
        turn may spend a while on voice recognition and shortcuts first."""
        self._turn_active += 1
        self._last_llm_at = time.monotonic()
        call = self._warm_call
        if call is not None and not call.done() and self._warm_call_refresh:
            call.cancel()

    def _turn_end(self) -> None:
        """A turn is over. Idle time counts from here, however long it ran."""
        self._turn_active = max(0, self._turn_active - 1)
        self._last_llm_at = time.monotonic()

    async def _async_stop_warmup(self) -> None:
        """Stop the loop and any request in flight, and wait (bounded) until
        both have ended, so the provider session is not closed under them."""
        task = self._warm_task
        if task is None or task.done():
            return
        task.cancel()
        await asyncio.wait({task}, timeout=WARM_CLOSE_TIMEOUT_S)

    def async_start_warmup(self) -> None:
        """Start the background check; it stops with async_close."""
        if self._hass is None or self._prune_schemas:
            # Pruned schemas differ per message: there is no stable head.
            return
        task = self._hass.async_create_background_task(
            self._keep_voice_prompt_warm(), "ai_plugin voice prompt read-in"
        )
        self._warm_task = task
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    def _note_prompt_head(
        self, system_prompt: str, tools: list[dict], voice_mode: bool
    ) -> None:
        """Record the head a turn is about to send to the model."""
        self._last_llm_at = time.monotonic()
        key = _head_key(system_prompt, tools)
        call = self._warm_call
        if call is not None and not call.done() and (
            self._warm_call_refresh
            or not (voice_mode and key == self._warm_call_key)
        ):
            # A refresh never holds up a turn; a read-in of another prompt
            # only holds the server up. A read-in of this very head is what
            # the turn needs read anyway, and is left to finish.
            call.cancel()
        if not voice_mode:
            # The model now holds the text prompt, not the voice one.
            self._warm_head = None
            return
        self._voice_turn_seen = True
        self._warm_at = self._last_llm_at
        warm = self._warm_head
        if warm is None or warm[0] != key:
            _LOGGER.debug(
                "AI Plugin: voice prompt not read in yet (%s) — this turn reads it all",
                head_change(warm[1:] if warm else None, (system_prompt, tools)),
            )
        self._warm_head = (key, system_prompt, tools)

    def _voice_in_use(self) -> bool:
        """Whether voice turns can reach this agent: one came since start, or
        an Assist pipeline with speech-to-text uses it. Without either, a
        read-in only pushes the text chat's prompt out of the model."""
        if self._voice_turn_seen:
            return True
        try:
            from ..voice_id.pipelines import _pipelines, agent_entity_ids  # noqa: PLC0415

            agents = agent_entity_ids(self._hass, self._entry)
            return any(
                p.stt_engine and p.conversation_engine in agents
                for p in _pipelines(self._hass)
            )
        except Exception:  # noqa: BLE001 — unknown: keep reading in, as before
            _LOGGER.debug("AI Plugin: pipeline check for the read-in failed", exc_info=True)
            return True

    async def _voice_prompt_head(self) -> tuple[str, list[dict]]:
        system_prompt = await self._build_system_prompt(True)
        # Any device id: satellite turns always carry one.
        return system_prompt, self._tool_schemas_for("", True, "read-in")

    async def _keep_voice_prompt_warm(self) -> None:
        pending: str | None = None
        failures = 0
        retry_at = 0.0
        while True:
            await asyncio.sleep(WARM_CHECK_S)
            now = time.monotonic()
            if (
                self._turn_active
                or now - self._last_llm_at < WARM_IDLE_S
                or now < retry_at
            ):
                continue
            if not self._voice_in_use():
                continue
            seen_llm_at = self._last_llm_at
            try:
                system_prompt, tools = await self._voice_prompt_head()
            except Exception:  # noqa: BLE001
                _LOGGER.debug("AI Plugin: voice prompt head failed", exc_info=True)
                continue
            if self._turn_active or self._last_llm_at != seen_llm_at:
                continue  # a turn began while the head was being built
            key = _head_key(system_prompt, tools)
            warm = self._warm_head
            unchanged = warm is not None and warm[0] == key
            refresh = self._refresh_interval()
            stale = (
                unchanged
                and refresh is not None
                and time.monotonic() - self._warm_at >= refresh
            )
            if unchanged and not stale:
                pending = None
                continue
            if not unchanged and pending != key:
                pending = key
                continue
            # Nothing awaits between the checks above and the request being
            # recorded: a turn begins before them (and is seen) or after
            # them (and cancels the request through _note_prompt_head).
            started = time.monotonic()
            call = asyncio.ensure_future(
                self._provider.async_warm(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": "."},
                    ],
                    tools,
                )
            )
            call.add_done_callback(_retrieve)
            self._warm_call, self._warm_call_key = call, key
            self._warm_call_refresh = stale
            try:
                await asyncio.wait({call})
            finally:
                # Also when this loop is cancelled (shutdown): no request
                # outlives it.
                self._warm_call = self._warm_call_key = None
                self._warm_call_refresh = False
                if not call.done():
                    call.cancel()
            if call.cancelled():
                continue  # a turn with another prompt took the server
            failure = call.exception()
            if isinstance(failure, WarmUpRefused):
                _LOGGER.info(
                    "AI Plugin: the model server refused reading the voice prompt in "
                    "ahead (HTTP %s); not asked again until the agent is set up again",
                    failure.status,
                )
                return
            if failure is not None:
                # Only the kind of failure: its text can carry the address.
                failures += 1
                delay = backoff_delay(failures)
                retry_at = time.monotonic() + delay
                _LOGGER.debug(
                    "AI Plugin: voice prompt read-in failed (%s); next try in %.0f s",
                    type(failure).__name__, delay,
                )
                continue
            failures = 0
            done = call.result()
            if done is None:
                return  # this server keeps no prompt between requests
            if self._last_llm_at > started:
                continue  # a turn ran meanwhile and recorded its own head
            if stale:
                _LOGGER.debug(
                    "AI Plugin: refreshed the voice prompt in %.1f s",
                    time.monotonic() - started,
                )
            else:
                _LOGGER.debug(
                    "AI Plugin: read in the voice prompt ahead of the next turn in %.1f s (%s)",
                    time.monotonic() - started,
                    head_change(warm[1:] if warm else None, (system_prompt, tools)),
                )
            self._warm_head = (key, system_prompt, tools)
            self._warm_at = started
            pending = None
