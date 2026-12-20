"""Merging what an options form returned into the saved options."""

from __future__ import annotations

from typing import Any

from .const import (
    CONF_FEEDBACK_LOOP_DEVICES,
    CONF_KEEP_ALIVE,
    CONF_LOCATION_ENTITY,
    CONF_MAX_TOKENS,
    CONF_TEMPERATURE,
    CONF_TIMER_PHONE_SPEAKER,
    CONF_TOOL_LIMIT_TEXT,
    CONF_TOP_P,
    CONF_VOICE_PROMPT_REFRESH_ENABLED,
    CONF_VOICE_PROMPT_REFRESH_SECONDS,
    CONF_WAIT_LINE_DELAY,
    CONF_WAIT_LINE_TEXT,
    DEFAULT_VOICE_PROMPT_REFRESH_SECONDS,
    DEFAULT_WAIT_LINE_DELAY,
    VOICE_PROMPT_REFRESH_MAX_S,
    VOICE_PROMPT_REFRESH_MIN_S,
    WAIT_LINE_DELAY_MAX_S,
)

# Advanced fields with no default in the form, so clearing one leaves it out
# of what the form returns.
CLEARABLE_ADVANCED_OPTIONS = (
    CONF_FEEDBACK_LOOP_DEVICES,
    CONF_KEEP_ALIVE,
    CONF_LOCATION_ENTITY,
    CONF_MAX_TOKENS,
    CONF_TEMPERATURE,
    CONF_TIMER_PHONE_SPEAKER,
    CONF_TOOL_LIMIT_TEXT,
    CONF_TOP_P,
    CONF_WAIT_LINE_TEXT,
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


def _number(raw: Any) -> float | None:
    """``raw`` as a finite number, or None (bools, NaN and text are not)."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, str):
        try:
            raw = float(raw.strip())
        except ValueError:
            return None
    if not isinstance(raw, (int, float)) or raw != raw or raw in (float("inf"), float("-inf")):
        return None
    return float(raw)


def wait_line_delay(options: Any) -> float:
    """Seconds before the wait line is said; 0 means never.

    Anything unusable (missing, negative, text) is the default, and a delay
    above the maximum is lowered to it.
    """
    value = _number(options.get(CONF_WAIT_LINE_DELAY))
    if value is None or value < 0:
        return DEFAULT_WAIT_LINE_DELAY
    return min(value, WAIT_LINE_DELAY_MAX_S)


def wait_line_text(options: Any) -> str | None:
    """The user's own wait line, or None for the translated one."""
    raw = options.get(CONF_WAIT_LINE_TEXT)
    if not isinstance(raw, str):
        return None
    return " ".join(raw.split()) or None


def tool_limit_text(options: Any) -> str | None:
    """The user's own question at the tool call limit, or None for the translated one."""
    raw = options.get(CONF_TOOL_LIMIT_TEXT)
    if not isinstance(raw, str):
        return None
    return " ".join(raw.split()) or None


def voice_prompt_refresh_seconds(options: Any) -> float | None:
    """The refresh interval in seconds, or None when the refresh is off.

    An unusable interval with the switch on is the default; any interval is
    kept within the supported range.
    """
    if options.get(CONF_VOICE_PROMPT_REFRESH_ENABLED) is not True:
        return None
    value = _number(options.get(CONF_VOICE_PROMPT_REFRESH_SECONDS))
    if value is None or value <= 0:
        value = float(DEFAULT_VOICE_PROMPT_REFRESH_SECONDS)
    return min(max(value, VOICE_PROMPT_REFRESH_MIN_S), VOICE_PROMPT_REFRESH_MAX_S)
