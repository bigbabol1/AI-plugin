"""Turning what a small model says about time into a moment.

The model passes a clock time and a day word, and the plugin does the date
arithmetic: "friday" is resolved here, so a model that miscounts days cannot
put an alarm on the wrong date. Errors are written for the model to read and
act on. No Home Assistant imports, so all of this is plain to test.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
import re

REPEATS = ("daily", "weekdays", "weekends", "weekly", "biweekly")
# The model sometimes repeats the repeat as the day ("every weekday" gave
# day='weekdays', repeat='weekdays'), and refused, it tried the same again.
_REPEAT_WORDS_AS_DAY = {*REPEATS, "weekday", "weekend", "every day", "everyday"}

_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_WEEKDAYS_DE = ("montag", "dienstag", "mittwoch", "donnerstag", "freitag", "samstag", "sonntag")
_DAY_OFFSETS = {"today": 0, "heute": 0, "tomorrow": 1, "morgen": 1}
# Before this hour "tomorrow" still means after the night's sleep, so it is the
# next time that clock comes. The model also adds it unasked: at 01:12 "wake me
# up at 7" with day='tomorrow' would ring a day late, and sound right when said.
_SMALL_HOURS_END = 5
_CLOCK_RE = re.compile(r"^(\d{1,2})(?:[:.h](\d{2}))?\s*([ap])?\.?(?:m\.?)?$", re.IGNORECASE)
_MAX_MINUTES = 366 * 24 * 60


class WhenError(ValueError):
    """The time could not be understood; the message tells the model why."""


def parse_clock(text: object) -> time:
    """A clock time from "07:00", "7", "19.30" or "7 pm"."""
    match = _CLOCK_RE.match(str(text or "").strip())
    if match is None:
        raise WhenError(f"'at' must be a clock time like 07:00, not {text!r}.")
    hour, minute, half = int(match[1]), int(match[2] or 0), (match[3] or "").lower()
    if half:
        if not 1 <= hour <= 12:
            raise WhenError(f"{text!r} is not a clock time.")
        hour = hour % 12 + (12 if half == "p" else 0)
    if hour > 23 or minute > 59:
        raise WhenError(f"{text!r} is not a clock time.")
    return time(hour, minute)


# Weekday names in the plugin's languages, Monday first. Polish has the case
# forms used after "w" ("w sobotę"); Portuguese only the unambiguous forms
# ("segunda" alone is also "second").
_SAID_WEEKDAYS = (
    ("monday", "montag", "lundi", "lunes", "segunda-feira", "poniedziałek", "maandag"),
    ("tuesday", "dienstag", "mardi", "martes", "terça-feira", "terca-feira", "wtorek", "dinsdag"),
    ("wednesday", "mittwoch", "mercredi", "miércoles", "miercoles", "quarta-feira",
     "środa", "środę", "sroda", "srode", "woensdag"),
    ("thursday", "donnerstag", "jeudi", "jueves", "quinta-feira", "czwartek", "donderdag"),
    ("friday", "freitag", "vendredi", "viernes", "sexta-feira", "piątek", "piatek", "vrijdag"),
    ("saturday", "samstag", "sonnabend", "samedi", "sábado", "sabado", "sobota", "sobotę",
     "sobote", "zaterdag"),
    ("sunday", "sonntag", "dimanche", "domingo", "niedziela", "niedzielę", "niedziele", "zondag"),
)
_SAID_WEEKDAY_RE = re.compile(
    r"(?<![\w-])(" + "|".join(sorted((w for names in _SAID_WEEKDAYS for w in names), key=len, reverse=True))
    + r")(?![\w-])",
    re.IGNORECASE,
)


def weekday_said(text: object) -> int | None:
    """The weekday the user named (0 = Monday), when they named exactly one."""
    found = {
        next(i for i, names in enumerate(_SAID_WEEKDAYS) if m.group(1).lower() in names)
        for m in _SAID_WEEKDAY_RE.finditer(str(text or ""))
    }
    return found.pop() if len(found) == 1 else None


# "Today" or "tomorrow" in the plugin's languages. Next to a weekday they
# leave it unclear which one the time is for ("remind me tomorrow to buy
# things for Sunday"). Some also mean "morning" ("Samstag morgen"); then
# the day is left as the model gave it, as before.
_SAID_RELATIVE_DAY_RE = re.compile(
    r"(?<![\w-])(today|tonight|tomorrow|heute|morgen|übermorgen|aujourd'hui|ce soir|demain"
    r"|hoy|mañana|manana|esta noche|hoje|amanhã|amanha|esta noite|dziś|dzis|dzisiaj"
    r"|jutro|pojutrze|vandaag|vanavond|overmorgen)(?![\w-])",
    re.IGNORECASE,
)


def relative_day_said(text: object) -> bool:
    """True when the user said today, tonight or tomorrow."""
    return _SAID_RELATIVE_DAY_RE.search(str(text or "")) is not None


_ASKS_WHEN_RE = re.compile(
    r"(?<![\w-])(when|what time|what day|what date|wann|um wie ?viel uhr|an welchem tag|quand"
    r"|à quelle heure|quel jour|cuándo|cuando|a qué hora|a que hora|qué día|quando|a que horas"
    r"|que dia|kiedy|o której|o ktorej|którego|wanneer|hoe laat|welke dag)(?![\w-])",
    re.IGNORECASE,
)
# Any other word for a day or a stretch of days, or a date in figures.
_SAID_SPAN_RE = re.compile(
    r"\d|(?<![\w-])(week|weeks|weekend|month|day|days|woche|wochen|wochenende|monat|tag|tage|tagen"
    r"|semaine|semaines|week-end|mois|jour|jours|semana|semanas|este mes|próximo mes|día|dia|días|dias"
    r"|mês|tydzień|tydzien|tygodniu|tygodnia|miesiąc|miesiącu|dzień|dni|weekendzie"
    r"|weken|maand|dag|dagen|yesterday|gestern|ayer|ontem|wczoraj|gisteren)(?![\w-])",
    re.IGNORECASE,
)


def names_a_day(text: object) -> bool:
    """True when the words say which day or days are meant: "on Friday",
    "this week", "on the 5th". False for "when is my dentist appointment" and "what day
    is it on"."""
    text = _ASKS_WHEN_RE.sub(" ", str(text or ""))
    return (
        relative_day_said(text)
        or _SAID_WEEKDAY_RE.search(text) is not None
        or _SAID_SPAN_RE.search(text) is not None
    )


def asks_when(text: object) -> bool:
    """True for "when is my dentist appointment": the day is the question."""
    return _ASKS_WHEN_RE.search(str(text or "")) is not None and not names_a_day(text)


# Words that put a day in the past: "what did I have on Saturday", "last
# Saturday". English "was" only next to the words of a question about it:
# alone it is German for "what".
_WEEKDAY_NAMES = "|".join(sorted((w for names in _SAID_WEEKDAYS for w in names), key=len, reverse=True))
_SAID_PAST_RE = re.compile(
    r"(?<![\w-])(?:did(?! you)|had|were|(?:what|when|where|who|how|there|it) was"
    r"|was (?:there|it|i|my|the|on|happening|going)"
    r"|hatte|hatten|hattest|hattet|war|waren|warst|gab es"
    r"|avais|avait|avions|avaient|étais|était|étaient|ai-je eu|il y a eu"
    r"|tenía|tenia|teníamos|tuve|tuvo|tuvimos|había|hubo|estaba|estuve|fue"
    r"|tinha|tínhamos|tive|teve|tivemos|havia|houve|estava|foi"
    r"|miałem|miałam|mieliśmy|miałyśmy|był|była|było|były"
    r"|hadden|wat was"
    rf"|(?:last|past|letzte[nrms]?|vergangene[nrms]?|vorige[nrms]?|afgelopen|vorige"
    rf"|zeszł\w+|ubiegł\w+|ostatni\w*|último|última|el pasado) (?:{_WEEKDAY_NAMES})"
    rf"|(?:{_WEEKDAY_NAMES}) (?:dernier|passé|pasado|passado|passada))(?![\w-])",
    re.IGNORECASE,
)


def past_day_said(text: object) -> bool:
    """True when the user asks about a day gone by."""
    return _SAID_PAST_RE.search(str(text or "")) is not None


# "The last time I was at the hairdresser", "how long ago was that".
_LAST_TIME_RE = re.compile(
    r"(?<![\w-])(?:(?:the )?last time|did i last|how long (?:ago|since|has it been)"
    r"|(?:das )?letzte mal|zum letzten mal|zuletzt|wie lange ist (?:es|das|mein\w*)"
    r"|(?:la )?dernière fois|(?:la |a )?última vez|(?:la )?ultima vez|ostatni raz|ostatnio"
    r"|(?:de )?laatste keer|voor het laatst)(?![\w-])",
    re.IGNORECASE,
)


def asks_when_it_was(text: object) -> bool:
    """True for "when did I last go to the hairdresser", "wann war mein
    Zahnarzttermin": the day is the question, and it is gone by."""
    text = str(text or "")
    if names_a_day(text):
        return False
    return _LAST_TIME_RE.search(text) is not None or (asks_when(text) and past_day_said(text))


# "Last week", "letztes Wochenende": days gone by that have a fixed beginning.
# Not "the last week of January".
_LAST_WORD = (
    r"last|past|previous|letzte[nrms]?|vergangene[nrms]?|vorige[nrms]?"
    r"|(?:la |el |le |o |a )?(?:última|último|ultima|ultimo)|zeszł\w+|ubiegł\w+|ostatni\w*"
    r"|afgelopen|vorig"
)
_AFTER_WORD = r"dernier|dernière|passée?|pasad[oa]|passad[oa]"


def _last_span_re(words: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?<![\w-])(?:(?:{_LAST_WORD}) (?:{words})(?! (?:of|in|im|des|der|de|du|do|van)\b)"
        rf"|(?:{words}) (?:{_AFTER_WORD}))(?![\w-])",
        re.IGNORECASE,
    )


_LAST_WEEKEND_RE = _last_span_re(r"weekend|wochenende|week-end|fin de semana|fim de semana")
_LAST_WEEK_RE = _last_span_re(r"week|woche|semaine|semana|tydzień|tydzien|tygodniu")
_LAST_MONTH_RE = _last_span_re(r"month|monat|mois|mes|mês|miesiąc|miesiącu|maand")


def last_span_said(text: object, today: date) -> tuple[date, int] | None:
    """The first day and the number of days of "last week", "last weekend" or
    "last month", when the user said one of them."""
    text = str(text or "")
    monday = today - timedelta(days=today.weekday())
    if _LAST_WEEKEND_RE.search(text):
        return monday - timedelta(days=2), 2
    if _LAST_WEEK_RE.search(text):
        return monday - timedelta(days=7), 7
    if _LAST_MONTH_RE.search(text):
        end = today.replace(day=1)
        first = (end - timedelta(days=1)).replace(day=1)
        return first, (end - first).days
    return None


def on_weekday_said(day: date, weekday: int, today: date) -> date:
    """``day`` moved to the weekday the user said, in the same week as the
    model meant (the nearest such day), never before today."""
    moved = day + timedelta(days=(weekday - day.weekday() + 3) % 7 - 3)
    return moved + timedelta(days=7) if moved < today else moved


def coming_day(day: date, text: object, today: date) -> date:
    """``day``, or a week later when it is the last such weekday and the user
    meant the coming one. Asked on a Sunday about "Saturday", the model gave
    the day before, so the coming Saturday was never read (2026-12-27)."""
    if (
        today - timedelta(days=7) < day < today
        and weekday_said(text) == day.weekday()
        and not relative_day_said(text)
        and not past_day_said(text)
    ):
        return day + timedelta(days=7)
    return day


def _weekday_index(word: str) -> int | None:
    for names in (_WEEKDAYS, _WEEKDAYS_DE):
        if word in names:
            return names.index(word)
    return None


def parse_day(text: object, today: date) -> date:
    """A date from today/tomorrow, a weekday (the next one, today included)
    or YYYY-MM-DD."""
    word = str(text or "").strip().lower()
    if word in _DAY_OFFSETS:
        return today + timedelta(days=_DAY_OFFSETS[word])
    weekday = _weekday_index(word)
    if weekday is not None:
        return today + timedelta(days=(weekday - today.weekday()) % 7)
    try:
        return date.fromisoformat(word)
    except ValueError:
        raise WhenError(
            f"'day' must be today, tomorrow, a weekday or YYYY-MM-DD, not {text!r}."
        ) from None


def _fits_repeat(day: date, repeat: str | None) -> bool:
    if repeat == "weekdays":
        return day.weekday() < 5
    if repeat == "weekends":
        return day.weekday() >= 5
    return True


def resolve(
    now: datetime,
    *,
    at: object = None,
    day: object = None,
    in_minutes: object = None,
    repeat: str | None = None,
) -> datetime:
    """The moment meant, always later than ``now``. ``now`` is timezone-aware
    and local; so is the result."""
    if repeat is not None and repeat not in REPEATS:
        raise WhenError(f"'repeat' must be one of {', '.join(REPEATS)}.")
    spoken_day = str(day or "").strip().lower()
    if repeat and spoken_day in _REPEAT_WORDS_AS_DAY:
        day = None
    if now.hour < _SMALL_HOURS_END and _DAY_OFFSETS.get(spoken_day) == 1:
        day = None
    if in_minutes not in (None, ""):
        if repeat:
            raise WhenError("A repeat needs a clock time: use 'at', not 'in_minutes'.")
        try:
            minutes = float(in_minutes)
        except (TypeError, ValueError):
            raise WhenError(f"'in_minutes' must be a number, not {in_minutes!r}.") from None
        if not 0 < minutes <= _MAX_MINUTES:
            raise WhenError("'in_minutes' must be more than 0 and at most a year.")
        return now + timedelta(minutes=minutes)
    if at in (None, ""):
        raise WhenError("Ask the user what time: this needs 'at' or 'in_minutes'.")
    clock = parse_clock(at)
    today = now.date()
    if day in (None, ""):
        moment = datetime.combine(today, clock, tzinfo=now.tzinfo)
        if moment <= now:
            moment = datetime.combine(today + timedelta(days=1), clock, tzinfo=now.tzinfo)
    else:
        moment = datetime.combine(parse_day(day, today), clock, tzinfo=now.tzinfo)
        if moment <= now:
            if _weekday_index(str(day).strip().lower()) is None:
                raise WhenError(f"{describe(moment, now)} has already passed.")
            moment += timedelta(days=7)
    while not _fits_repeat(moment.date(), repeat):
        moment = datetime.combine(moment.date() + timedelta(days=1), clock, tzinfo=now.tzinfo)
    return moment


def next_occurrence(due: datetime, repeat: str, now: datetime, clock: str | None = None) -> datetime:
    """The next time a repeating job runs after ``now``, at its wall-clock
    time, so a daily 07:00 stays 07:00 across a daylight-saving change."""
    step = {"weekly": 7, "biweekly": 14}.get(repeat, 1)
    wall = parse_clock(clock) if clock else due.time()
    day = due.astimezone(now.tzinfo).date()
    while True:
        day += timedelta(days=step)
        moment = datetime.combine(day, wall, tzinfo=now.tzinfo)
        if moment > now and _fits_repeat(day, repeat):
            return moment


def describe_day(moment: datetime, now: datetime, dated: bool = False) -> str:
    """"today", "tomorrow (Monday)", "Saturday" or, further off, the date.

    ``dated`` gives the date within the week too, where the weekday alone
    would not say which one is meant.
    """
    days = (moment.date() - now.date()).days
    weekday = _WEEKDAYS[moment.weekday()].capitalize()
    # Date first: from "Saturday 2027-01-02" the model kept the weekday only, and
    # a reminder nine days off was read out as "this Saturday" (2026-12-24).
    date_first = f"{moment.day} {moment.strftime('%B %Y')} ({weekday})"
    if days == 0:
        return "today"
    if days == 1:
        return f"tomorrow, {date_first}" if dated else f"tomorrow ({weekday})"
    if 1 < days < 7 and not dated:
        return weekday
    return date_first


def describe(moment: datetime, now: datetime) -> str:
    """"tomorrow (Monday) at 07:00": unambiguous for the model to repeat."""
    return f"{describe_day(moment, now)} at {moment.strftime('%H:%M')}"
