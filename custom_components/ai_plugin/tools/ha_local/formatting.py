"""Turning registry objects into text a small model can read.

Responses are capped so a discovery call cannot eat the context window;
an overflow says how many entities it hid, so the model can narrow the
filter and ask again instead of guessing from a truncated list.
"""

from __future__ import annotations

from ...providers import ToolResult


_MAX_RESPONSE_CHARS = 1500


# Attributes worth surfacing to the LLM for common entity types.
_INTERESTING_ATTRS = (
    "brightness",
    "color_mode",
    "rgb_color",
    "color_temp",
    "color_temp_kelvin",
    "current_temperature",
    "temperature",
    "target_temp_low",
    "target_temp_high",
    "current_position",
    "percentage",
    "media_title",
    "media_artist",
    "volume_level",
    "hvac_action",
    "preset_mode",
    "battery_level",
    "humidity",
    "unit_of_measurement",
)



def not_done(text: str) -> ToolResult:
    """A refusal or failure in plain words, recorded as a call that did not work.

    Without it "Unknown area 'Büro'" counted as a change made, so the check for
    false confirmations let "Das Licht im Büro wurde ausgeschaltet" pass."""
    return ToolResult(text, ok=False)


def unknown_area(area: object, area_reg) -> ToolResult:
    """What an area tool answers for a room that does not exist.

    It names the rooms, so the model can take the one that was meant in
    another language without a list_areas call. "None is the same room" is
    said on purpose: with "Try list_areas" alone, "the light in the garage"
    switched the garden on in a home without a garage (replay, 2026-12-20).
    """
    names = sorted({_s(a.name) for a in area_reg.async_list_areas() if _s(a.name)})
    if not names:
        return not_done(f"Unknown area {area!r}. No areas are defined.")
    return not_done(
        f"Unknown area {area!r}. Nothing was changed. The areas are: "
        f"{', '.join(names)}. If one of them is the same room in another "
        "language, call this again with that name; if none is, tell the user "
        "there is no such room."
    )


def _s(val: object) -> str:
    """Coerce anything (including HA's ComputedNameType) to a plain str."""
    if val is None:
        return ""
    return val if isinstance(val, str) else str(val)



def _cap(lines: list[str], header: str = "") -> str:
    """Join lines and cap to _MAX_RESPONSE_CHARS, appending a truncation note."""
    out = header
    kept: list[str] = []
    for i, line in enumerate(lines):
        candidate = out + "\n".join(kept + [line])
        if len(candidate) > _MAX_RESPONSE_CHARS and kept:
            remaining = len(lines) - i
            kept.append(f"…truncated, {remaining} more — narrow the filter")
            break
        kept.append(line)
    return (header + "\n".join(kept)).strip() or "(empty)"
