"""Did the model actually DO what it said it did?

Small models answer a command with a confident sentence and no tool call
("I'll turn off all the lights now!") while nothing moves. Every
predicate here reads the turn's real tool traffic, so the orchestrator
can catch a promise, re-run once with a corrective nudge, and — if the
second attempt also acts on nothing — replace the promise with the
truth.
"""

from __future__ import annotations

import re

from ..i18n import SUPPORTED_LANGS, L
from ..providers import OK_KEY, result_ok
from ..tools.lists import CREATE_LIST_TOOL

# Trigger phrases for questions that MUST be grounded in list_entities.
# "any X on", "which X are off", "welche X sind an", etc. — used by the
# grounding verifier to detect when the model answered from memory instead
# of calling list_entities. Keep conservative to avoid false positives
# (e.g. on plain greetings or commands). The state word must end the
# question or be followed only by where/when ("…on in the kitchen?",
# "…an gerade?"): as a preposition it starts a noun phrase instead
# ("what's on the news", "what is on my calendar"), which is not a state.
_STATE_SET_QUERY_RE = re.compile(
    r"\b(?:any|are\s+any|is\s+any|is\s+anything|which|what(?:'s|\s+is)?|"
    r"what's|welche|sind)\b.*?\b"
    r"(?:on|off|open|closed|playing|active|running|an|aus|offen|auf)\b"
    r"(?=\s*(?:[?.!,]|$)|\s+(?:in|im|upstairs|downstairs|outside|inside|"
    r"right\s+now|now|currently|at\s+the\s+moment|gerade|jetzt|noch|"
    r"oben|unten|drau(?:ss|ß)en)\b)",
    re.IGNORECASE,
)

def _is_state_set_query(text: str) -> bool:
    return bool(_STATE_SET_QUERY_RE.search(text or ""))

def _any_list_entities_call(tool_msgs: list[dict]) -> bool:
    """True if the tool-loop made at least one list_entities call."""
    for m in tool_msgs:
        for tc in m.get("tool_calls") or []:
            if tc.get("function", {}).get("name") == "list_entities":
                return True
    return False

def _any_tool_call(tool_msgs: list[dict], tool_name: str) -> bool:
    """True if the tool-loop invoked a given tool at least once."""
    for m in tool_msgs:
        for tc in m.get("tool_calls") or []:
            if tc.get("function", {}).get("name") == tool_name:
                return True
    return False

_MEDIA_TOOL_NAMES = ("play_music", "media_command", "move_music")

# Alarms, reminders, scheduled actions and calendar entries: they change
# something, so a retry must not offer them and a turn that made one did act.
# Nothing shows that they worked, so their confirmation is always spoken.
_SCHEDULE_WRITE_TOOL_NAMES = (
    "set_alarm", "set_reminder", "schedule_action", "cancel_scheduled",
    "add_calendar_event", "remove_calendar_event", "tell", "HassBroadcast",
)

def _any_media_status_call(tool_msgs: list[dict]) -> bool:
    """True if the tool-loop queried playback via media_command('status')."""
    import json as _json  # noqa: PLC0415

    for m in tool_msgs:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", {})
            if fn.get("name") != "media_command":
                continue
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = _json.loads(args)
                except ValueError:
                    continue
            if isinstance(args, dict) and args.get("command") == "status":
                return True
    return False

def _tool_outcomes(
    tool_msgs: list[dict], tool_names: tuple[str, ...]
) -> list[tuple[str, bool]]:
    """(content, worked) of every completed call of the named tools. Whether
    it worked is what the dispatch recorded (OK_KEY); history from before
    that falls back to reading the text."""
    ids = {
        tc.get("id")
        for m in tool_msgs
        for tc in (m.get("tool_calls") or [])
        if tc.get("function", {}).get("name") in tool_names
    }
    if not ids:
        return []
    out = []
    for m in tool_msgs:
        if m.get("role") == "tool" and m.get("tool_call_id") in ids:
            content = str(m.get("content") or "")
            out.append((content, bool(m.get(OK_KEY, result_ok(content)))))
    return out


def _tool_results(tool_msgs: list[dict], tool_names: tuple[str, ...]) -> list[str]:
    """Result contents of every completed call of the named tools."""
    return [content for content, _ in _tool_outcomes(tool_msgs, tool_names)]

def _any_media_success(tool_msgs: list[dict]) -> bool:
    """True if a media tool call in this turn actually changed playback.

    Media TTS suppression keys on the RESULT, not the attempt: a rejected
    call (unknown command, nothing playing) or the read-only 'status'
    command produces no audible change, so the reply must not be blanked.
    Mutating media results are prefixed "OK" by ha_local.
    """
    return any(
        r.lstrip().startswith("OK")
        for r in _tool_results(tool_msgs, _MEDIA_TOOL_NAMES)
    )

# Actuators dispatched to HA's MCP intent tools. Their failure convention
# is a "["-bracketed result (mcp_client brackets transport errors and
# isError results); any other non-empty result means the intent ran.
_INTENT_ACTUATOR_NAMES = (
    "HassTurnOn", "HassTurnOff", "HassToggle", "HassLightSet",
    "HassFanSetSpeed", "HassSetPosition",
    "HassClimateSetTemperature", "HassClimateSetMode",
    "HassMediaPause", "HassMediaUnpause", "HassMediaNext",
    "HassMediaPrevious",
)

def _any_actuator_success(tool_msgs: list[dict]) -> bool:
    """True if any actuator call in this turn actually performed its action.

    Suppression must never blank the model's explanation of a FAILED
    action — the user would hear silence and assume success. ha_local
    actuators mark success with an "OK" prefix; MCP intent actuators mark
    failure with a "[" prefix.
    """
    if _any_media_success(tool_msgs):
        return True
    if any(
        r.lstrip().startswith("OK")
        for r in _tool_results(
            tool_msgs, ("set_area_state", "set_brightness", "set_climate_mode")
        )
    ):
        return True
    return any(
        content.strip() and ok
        for content, ok in _tool_outcomes(tool_msgs, _INTENT_ACTUATOR_NAMES)
    )

# Actuators whose change the user can neither see nor hear: a new
# thermostat set-point moves nothing in the room, so silence reads as
# "nothing happened" and the user repeats the command. Like list writes,
# their confirmation is spoken, also when the same turn switched a light
# ("lights off and heating to 21" must not confirm only by the light).
_UNOBSERVABLE_ACTUATOR_NAMES = (
    "HassClimateSetTemperature", "HassClimateSetMode", "set_climate_mode",
)

def _any_unobservable_action(tool_msgs: list[dict]) -> bool:
    """True if this turn did something that cannot be seen or heard: changed
    a thermostat, or set something for later."""
    if any(
        _any_tool_call(tool_msgs, t)
        for t in (*_UNOBSERVABLE_ACTUATOR_NAMES, *_SCHEDULE_WRITE_TOOL_NAMES)
    ):
        return True
    # The generic switches reach a thermostat too ("turn the heating off"):
    # HA's intent results name each target entity, set_area_state names
    # the domain it switched.
    return any(
        '"climate.' in r or " climate(s) " in r
        for r in _tool_results(
            tool_msgs, ("HassTurnOn", "HassTurnOff", "set_area_state")
        )
    )

# Action-command grounding verifier.
# Short STT inputs like "Lights on." / "Bedroom off." make weak local
# models narrate ("I'll turn the lights on.") instead of calling an
# actuator tool. _strip_narration then produces an empty reply and the
# user gets the "couldn't produce" fallback while the device stays off.
# Detect imperative-action shape: noun+state, or turn/switch/dim verb.
_ACTION_COMMAND_RE = re.compile(
    r"^\s*(?:"
    # English: "Lights on", "Bedroom off", "X on/off/dim", verbs
    # What follows on/off is what tells a switch from a preposition: "a show on
    # Netflix" got the command retry and its tools on 2026-11-03.
    r"(?:[\w\s]{2,40}\s+(?:on|off|aus|an)"
    r"(?=\s*(?:[.!?,]|$)|\s+(?:please|now|again|in|for|"
    r"bitte|jetzt|wieder|im|mal)\b)|"
    r"(?:(?:please|can\s+you|could\s+you|would\s+you|will\s+you)\s+)*"
    r"(?:turn|switch|toggle|put|set|dim|brighten|fade)\s+\S+)"
    # German: "Licht an/aus", "Schalte X ein/aus"
    r"|(?:licht|lichter|lampe|lampen|fan|ventilator|stehlampe|"
    r"flurlicht|mood\s*light)\s+(?:an|aus|ein|on|off)"
    r"|(?:schalte|mach)\s+\S+\s+(?:ein|aus|an)"
    r")\b.*$",
    re.IGNORECASE,
)

# Words that signal an information question, not an action — exclude.
_QUESTION_INTENT_RE = re.compile(
    r"\b(?:any|are|is|which|what|where|when|why|how|"
    r"welche|sind|ist|wann|wo|warum|wie)\b",
    re.IGNORECASE,
)

# Tool names whose invocation = action taken.
_ACTUATOR_TOOL_NAMES = (
    "set_area_state", "set_brightness", "set_climate_mode", "HassTurnOn",
    "HassTurnOff", "HassToggle", "HassLightSet", "HassFanSetSpeed",
    "HassSetPosition", "HassClimateSetTemperature",
    "HassClimateSetMode", "HassMediaPause", "HassMediaUnpause",
    "HassMediaNext", "HassMediaPrevious",
    "play_music", "media_command", "move_music",
)

# Replies that CLAIM an action is being taken. When no actuator ran this
# turn, such a reply is a lie the user can act on ("I'll turn off all the
# lights in your home now!" while every lamp stays lit — observed on
# qwen3.5:9b). Only consulted on the no-actuator path, so genuine
# post-action confirmations are never touched.
_ACTION_PROMISE_RE = re.compile(
    r"(?:"
    # English: "I'll turn …", "I will switch …", "let me dim …",
    # "I'm turning …", "going to turn …"
    r"(?:i\s*(?:'|’)?ll|i\s+will|i\s+am\s+going\s+to|i'?m\s+going\s+to|"
    r"let\s+me|i'?m|i\s+am)\s+(?:now\s+|just\s+)?"
    r"(?:turn(?:ing)?|switch(?:ing)?|put(?:ting)?|set(?:ting)?|"
    r"dim(?:ming)?|start(?:ing)?|stopp?(?:ing)?|shut(?:ting)?)"
    # German: "ich schalte … aus", "ich mache das Licht an", "ich werde …"
    r"|ich\s+(?:werde\s+)?(?:schalte|schalt|mache|mach|stelle|drehe)"
    r"|ich\s+werde\s+"
    # French / Spanish / Portuguese / Polish
    r"|je\s+vais\s+(?:allumer|éteindre|eteindre|activer|désactiver)"
    r"|voy\s+a\s+(?:encender|apagar|activar|desactivar)"
    r"|vou\s+(?:ligar|desligar|acender|apagar|ativar)"
    r"|(?:zaraz\s+)?(?:włącz|wlacz|wyłącz|wylacz)\w*"
    r")",
    re.IGNORECASE,
)

def _is_action_promise(text: str) -> bool:
    """True when the reply claims an action that no tool actually performed."""
    return bool(text) and bool(_ACTION_PROMISE_RE.search(text))

def claims_action_done(reply: str) -> bool:
    """True when a reply says something was done: "I have moved the music"."""
    lowered = (reply or "").strip().lower()
    return any(
        rx.search(lowered)
        for code in SUPPORTED_LANGS
        for rx in L.pattern_list("action_done_claim", code)
    )

def claims_change_made(reply: str) -> bool:
    """True when a reply reports a change without saying "I": "Das Licht im Büro
    wurde ausgeschaltet", "The lights are now off". It can also be true from
    history or a look-up, so it only counts after a change that failed."""
    lowered = (reply or "").strip().lower()
    return claims_action_done(reply) or any(
        rx.search(lowered)
        for code in SUPPORTED_LANGS
        for rx in L.pattern_list("change_made_claim", code)
    )

def claims_music_playing(reply: str) -> bool:
    """True when a reply says music plays or is about to: "I'll play some jazz".
    An offer ("tell me a genre and I'll play it") or a game is not such a claim."""
    for sentence in re.split(r"(?<=[.!?])\s+", (reply or "").strip().lower()):
        for code in SUPPORTED_LANGS:
            if any(rx.search(sentence) for rx in L.pattern_list("music_playing_claim", code)):
                if not sentence.endswith("?") and not any(
                    rx.search(sentence)
                    for key in ("music_playing_offer", "music_is_a_game")
                    for rx in L.pattern_list(key, code)
                ):
                    return True
    return False

def promises_music_in_vain(message: str, reply: str, tool_msgs: list[dict], *, answer: bool) -> bool:
    """True when music was asked for, the reply says it plays, and no tool ran.

    "Play the music I love. Do you know who I am? Play the music I like." got "I
    recognize you as ..., and I'll play some electronic and pop music for you" and
    silence, 10 of 10 in replay; the question in it kept the command retry away
    (2026-12-20). ``answer`` is True when the turn answers the assistant's own
    question, which names no music verb: "Something I like."
    """
    if _any_actuator_call(tool_msgs) or (reply or "").rstrip().endswith("?"):
        return False
    lowered = (message or "").lower()

    def says(key: str) -> bool:
        return any(
            rx.search(lowered) for code in SUPPORTED_LANGS for rx in L.pattern_list(key, code)
        )

    return (
        (answer or says("music_wanted"))
        and not says("music_is_a_game")
        and claims_music_playing(reply)
    )

def _no_write_landed(tool_msgs: list[dict]) -> bool:
    """True when no tool ran, or when every write that ran failed.

    A turn with only other tools stays out: a look-up or a tool the user brought
    may back the claim, and a true reply replaced is as bad as a false one kept.
    """
    if not tool_msgs:
        return True
    results = _tool_outcomes(
        tool_msgs,
        (
            *_ACTUATOR_TOOL_NAMES, *_LIST_WRITE_TOOL_NAMES,
            *_TIMER_WRITE_TOOL_NAMES, *_SCHEDULE_WRITE_TOOL_NAMES,
        ),
    )
    return bool(results) and not any(ok for _, ok in results)

def _claims_undone_action(message: str, reply: str, tool_msgs: list[dict]) -> bool:
    """True when a reply says something was done and nothing backs it.

    "Did you turn it off?" can be answered from history, so questions stay out.
    "I have moved the music" with no move, and "I've removed eggs" with the list
    unchanged, were both said on real satellites (2026-11-07 and 2026-11-08).
    """
    if not _no_write_landed(tool_msgs):
        return False
    if tool_msgs:
        # Every change that was tried failed, so the request was no mere
        # question, whatever words it holds: "Mach im Büro das Licht aus und
        # sag mir, wie warm es draußen ist" (replay, 2026-12-20).
        return claims_change_made(reply)
    if "?" in (message or "") or _QUESTION_INTENT_RE.search(message or ""):
        return False
    return claims_action_done(reply)

def asks_to_add_to_list(message: str) -> bool:
    """True when the user asked to put something on a to-do list. A question
    about a list ("What did I put on the shopping list?") is not."""
    text = (message or "").strip()
    if "?" in text or _QUESTION_INTENT_RE.match(text):
        return False
    lowered = text.lower()
    return any(
        rx.search(lowered)
        for code in SUPPORTED_LANGS
        for rx in L.pattern_list("list_add_request", code)
    )


def _list_write_landed(tool_msgs: list[dict]) -> bool:
    """True when a to-do list write ran and did not fail."""
    return any(ok for _, ok in _tool_outcomes(tool_msgs, _LIST_WRITE_TOOL_NAMES))


def written_list_name(tool_msgs: list[dict]) -> str:
    """The list the last successful list write went to, as the model named it."""
    from .device_answer import _arguments  # noqa: PLC0415

    landed = {
        m.get("tool_call_id")
        for m in tool_msgs
        if m.get("role") == "tool"
        and m.get(OK_KEY, result_ok(m.get("content")))
    }
    name = ""
    for m in tool_msgs:
        for call in m.get("tool_calls") or []:
            if (
                (call.get("function") or {}).get("name") in _LIST_ADD_TOOL_NAMES
                and call.get("id") in landed
            ):
                name = str(_arguments(call).get("name") or "").strip() or name
    return name


def _drop_sentences(reply: str, detector) -> tuple[str, bool]:
    """``reply`` without the sentences ``detector`` flags, line by line so a
    recipe's ingredient lines stay where they were; and whether any went."""
    from .textproc import _SENTENCE_SPLIT_RE  # noqa: PLC0415

    lines, dropped = [], False
    for line in (reply or "").strip().splitlines():
        parts = [p for p in _SENTENCE_SPLIT_RE.split(line) if p]
        kept = [p for p in parts if not detector(p)]
        dropped = dropped or len(kept) < len(parts)
        if kept or not line.strip():
            lines.append(" ".join(kept))
    return "\n".join(lines).strip(), dropped


def without_claims(reply: str, detector=None) -> str:
    """``reply`` without the sentences that say something was done."""
    return _drop_sentences(reply, detector or claims_action_done)[0]


# A sentence that only acknowledges ("Okay.", "Alles klar!") is no content of
# its own: left alone in front of "I couldn't do that" it reads as a yes.
_ACK_ONLY_RE = re.compile(
    r"^(?:ok(?:ay)?|sure|alright|all\s+right|done|got\s+it|of\s+course|certainly|"
    r"right|yes|yeah|alles\s+klar|gut|klar|gerne|natürlich|na\s+klar|in\s+ordnung|"
    r"d['’]accord|bien\s+sûr|vale|claro|de\s+acuerdo|dobrze|jasne|oké|prima|goed)"
    r"[\s.!,]*$",
    re.IGNORECASE,
)


def _has_substance(text: str) -> bool:
    from .textproc import _SENTENCE_SPLIT_RE  # noqa: PLC0415

    sentences = [
        p.strip() for line in text.splitlines() for p in _SENTENCE_SPLIT_RE.split(line)
    ]
    content = [p for p in sentences if p and not _ACK_ONLY_RE.match(p)]
    return len(" ".join(content).split()) >= 4


def keep_or_replace(reply: str, detector, template: str, *, claim_needed: bool = True) -> str:
    """A reply with a false claim: keep what it says besides the claim and add
    ``template``, or ``template`` alone when nothing worth hearing is left.

    Replacing the whole reply lost a recipe asked for together with a list
    write (2026-12-09), and on a satellite it spoke half the reply, then the
    error. When no single sentence holds the claim (it spans two), the whole
    reply goes, as before, unless ``claim_needed`` is off: then a reply with
    no claim in it is kept as it is."""
    kept, dropped = _drop_sentences(reply, detector)
    if (claim_needed and not dropped) or not _has_substance(kept):
        return template
    return f"{kept}\n\n{template}"


def _claims_unsent_message(message: str, reply: str, tool_msgs: list[dict]) -> bool:
    """True when a reply says a message went out and nothing backs it.

    "I've sent the message to Anna" came with no call and no notification, twice
    in a row, on a real phone (2026-11-08). Only the start of the turn can make it
    a question, because a message itself says "is" or "ist": "Dinner is ready".
    """
    if "?" in (message or "") or _QUESTION_INTENT_RE.match((message or "").strip()):
        return False
    return _no_write_landed(tool_msgs) and claims_message_sent(reply)

def claims_message_sent(reply: str) -> bool:
    """True when a reply says a message went out: "I've sent it to Anna"."""
    lowered = (reply or "").strip().lower()
    return any(
        rx.search(lowered)
        for code in SUPPORTED_LANGS
        for rx in L.pattern_list("message_sent_claim", code)
    )

def _is_action_command(text: str) -> bool:
    """True when the user message is a short imperative action.

    Conservative: must be under 80 chars (commands tend to be terse),
    must match _ACTION_COMMAND_RE, must NOT be a question.
    """
    if not text:
        return False
    text = text.strip()
    if len(text) > 80:
        return False
    if _QUESTION_INTENT_RE.search(text):
        return False
    return bool(_ACTION_COMMAND_RE.search(text))

# To-do list writes (Home Assistant's MCP server, once a list is exposed).
# They change the house like an actuator does, so a grounding retry must
# not offer them and a turn that made one did act — "put butter on the
# shopping list" must not be retried into a second item. Unlike actuators
# their confirmation is spoken: nothing else tells the user it worked.
# The two of them that put items on a list.
_LIST_ADD_TOOL_NAMES = ("HassListAddItem", CREATE_LIST_TOOL)
_LIST_WRITE_TOOL_NAMES = (
    *_LIST_ADD_TOOL_NAMES, "HassListCompleteItem", "HassListRemoveItem",
)

# Voice-timer changes, for the same reasons: "set a timer for 13 minutes"
# reads as an action command, and once start_timer had answered, the
# action-command retry still asked the model again (0.7 s), with an
# instruction about lights that could start a second timer or switch a
# lamp. Their confirmation is spoken too. timer_status only reads.
_TIMER_WRITE_TOOL_NAMES = (
    "start_timer", "cancel_timer", "pause_timer", "unpause_timer",
    "increase_timer", "decrease_timer",
)

def _any_actuator_call(tool_msgs: list[dict]) -> bool:
    """True if any actuator, list, timer or schedule write ran in this turn."""
    return any(
        _any_tool_call(tool_msgs, t)
        for t in (
            *_ACTUATOR_TOOL_NAMES, *_LIST_WRITE_TOOL_NAMES,
            *_TIMER_WRITE_TOOL_NAMES, *_SCHEDULE_WRITE_TOOL_NAMES,
        )
    )

# Phrases get_entity / search_entities return when an entity can't be
# resolved. When the model sees these in a tool result it is supposed
# to broaden the search (search_entities) or list_entities; small models
# sometimes accept the miss and tell the user "can't find X" instead.
_MISS_RESULT_PATTERNS = (
    "no entity matches",
    "no matches for",
    "no results",
    "try search_entities",
)

def _get_entity_missed(tool_msgs: list[dict]) -> str | None:
    """Return the original get_entity argument if a call returned a miss.

    Scans tool result messages; if a get_entity call returned a
    no-match string, return the name/entity_id that was asked about so
    the retry can pass it straight to search_entities.
    """
    import json as _json
    last_get_args: dict | None = None
    for m in tool_msgs:
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {})
                if fn.get("name") == "get_entity":
                    raw = fn.get("arguments", "{}")
                    try:
                        last_get_args = (
                            _json.loads(raw) if isinstance(raw, str) else (raw or {})
                        )
                    except Exception:  # noqa: BLE001
                        last_get_args = {}
        elif m.get("role") == "tool":
            content = (m.get("content") or "").lower()
            if any(p in content for p in _MISS_RESULT_PATTERNS):
                if last_get_args:
                    return (
                        last_get_args.get("name")
                        or last_get_args.get("entity_id")
                        or last_get_args.get("entity")
                        or ""
                    )
                return ""
    return None
