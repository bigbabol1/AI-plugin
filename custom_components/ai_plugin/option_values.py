"""Merging what an options form returned into the saved options."""

from __future__ import annotations

from typing import Any

from .const import (
    CONF_FEEDBACK_LOOP_DEVICES,
    CONF_KEEP_ALIVE,
    CONF_LOCATION_ENTITY,
    CONF_MAX_TOKENS,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    CONF_VOICE_PROMPT_REFRESH_ENABLED,
    CONF_VOICE_PROMPT_REFRESH_SECONDS,
    DEFAULT_VOICE_PROMPT_REFRESH_SECONDS,
    VOICE_PROMPT_REFRESH_MAX_S,
    VOICE_PROMPT_REFRESH_MIN_S,
)

# Advanced fields with no default in the form, so clearing one leaves it out
# of what the form returns.
CLEARABLE_ADVANCED_OPTIONS = (
    CONF_FEEDBACK_LOOP_DEVICES,
    CONF_KEEP_ALIVE,
    CONF_LOCATION_ENTITY,
    CONF_MAX_TOKENS,
    CONF_TEMPERATURE,
    CONF_TOP_P,
)


def merge_advanced_options(
    options: dict[str, Any], user_input: dict[str, Any]
) -> dict[str, Any]:
    """Apply the form's values, treating a cleared field as cleared.

    A plain update keeps the old value of a field the form left out, so
    clearing temperature in the form silently changed nothing (2026-11-03).
    """
    merged = {
        key: value for key, value in options.items()
        if key not in CLEARABLE_ADVANCED_OPTIONS or key in user_input
    }
    merged.update(user_input)
    return merged


def _positive_number(raw: Any) -> bool:
    """Whether ``raw`` is a real number above zero (not a bool, NaN or text)."""
    return (
        not isinstance(raw, bool)
        and isinstance(raw, (int, float))
        and raw == raw
        and raw > 0
    )


def voice_prompt_refresh_interval(options: Any) -> int | float:
    """The refresh interval in seconds, clamped to the supported range.

    Anything that is not a positive number (missing, 0, text) falls back to
    the default, so an interval is always usable once the refresh is on.
    """
    raw = options.get(CONF_VOICE_PROMPT_REFRESH_SECONDS)
    if not _positive_number(raw):
        raw = DEFAULT_VOICE_PROMPT_REFRESH_SECONDS
    return min(max(raw, VOICE_PROMPT_REFRESH_MIN_S), VOICE_PROMPT_REFRESH_MAX_S)


def voice_prompt_refresh_enabled(options: Any) -> bool:
    """Whether the periodic voice-prompt refresh is on.

    The switch decides once it has been saved. Options saved before it existed
    only had the interval, where a positive number meant on and 0 meant off:
    those keep working without being rewritten.
    """
    switch = options.get(CONF_VOICE_PROMPT_REFRESH_ENABLED)
    if isinstance(switch, bool):
        return switch
    return _positive_number(options.get(CONF_VOICE_PROMPT_REFRESH_SECONDS))
