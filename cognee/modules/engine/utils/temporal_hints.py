"""Date hints for graph extraction, and absolute-date normalization.

Each chunk gets two lists for the graph prompt, and the LLM does the dating:
date hints, the chunk's date-like phrases as written ("27 April", "six weeks
later"), in the document's language and never resolved; and year context, the
last four-digit numbers earlier in the document with the text around them, so
a date without a year can take one that fits. Nothing here reads the clock, and
the chunk text itself is never modified.

``normalize_absolute_date`` is the other half: it turns a date the LLM left
in prose ("23 March 1947") into the normalized shape ``timestamp_from_text``
accepts, at the precision the expression states.
"""

import functools
import re
from dataclasses import dataclass, replace

from dateparser.data import language_order
from dateparser.date import DateDataParser
from dateparser.languages.loader import default_loader
from dateparser.search import search_dates

from cognee.tasks.translation.config import get_translation_config
from cognee.tasks.translation.detect_language import detect_language
from cognee.tasks.translation.exceptions import LanguageDetectionError

# A four-digit number: a stated year, or a quantity that looks like one.
_STATED_YEAR = re.compile(r"\b\d{4}\b")
_SETTINGS = {
    "RETURN_AS_TIMEZONE_AWARE": True,
    "RETURN_TIME_AS_PERIOD": True,
    "TIMEZONE": "UTC",
    "TO_TIMEZONE": "UTC",
}
# Absolute dates only: "four weeks later" must not resolve against today, and
# "March" alone must not inherit the current year.
_ABSOLUTE_SETTINGS = {
    "PARSERS": ["absolute-time"],
    "REQUIRE_PARTS": ["year"],
    "PREFER_DAY_OF_MONTH": "first",
    "RETURN_TIME_AS_PERIOD": True,
}
_FORMATS = {"time": "%Y-%m-%d %H:%M:%S", "day": "%Y-%m-%d", "month": "%Y-%m", "year": "%Y"}
# langdetect codes that dateparser names differently; every other langdetect code is
# also a dateparser language code.
_DATEPARSER_LANGUAGES = {"zh-cn": "zh-Hans", "zh-tw": "zh-Hant", "no": "nb"}
# dateparser's locale keys whose words mark a possible relative date ("six weeks later").
_UNIT_KEYS = ("hour", "day", "week", "month", "year")
# Time words dateparser's data lacks (parts of the day, seasons, "fortnight"), per
# language. "fall" is left out (usually the verb); "nights" is the one plural that dates
# things ("two nights later").
_EXTRA_UNIT_WORDS = {
    "en": ("morning", "afternoon", "evening", "night", "nights", "fortnight")
    + ("spring", "summer", "autumn", "winter"),
}
_UNIT_CONTEXT_WORDS = 4  # words kept on each side of a time-unit word
_YEAR_MENTIONS = 5  # the last four-digit numbers before a chunk that its prompt shows
_SNIPPET_CHARS = 150  # text kept on each side of such a number


@dataclass(frozen=True)
class TemporalHints:
    """A chunk's date material for the graph prompt.

    ``date_hints`` are the chunk's date-like phrases as written, never resolved;
    ``year_context`` lists the last four-digit numbers earlier in the document, each
    with the text around it. Equal values mean the chunk needs no re-extraction.
    """

    date_hints: tuple[str, ...] = ()
    year_context: tuple[str, ...] = ()


@dataclass(frozen=True)
class DocumentHintState:
    """What the next chunk's hints need from the chunks before it, in one document.

    ``language`` is set at the first chunk (``detected`` tells "not yet" from "none
    usable"). ``text`` is the trailing text of the earlier chunks that the remembered
    year mentions still need for their snippets; ``mentions`` are their positions in it.
    """

    language: str | None = None
    detected: bool = False
    text: str = ""
    mentions: tuple[int, ...] = ()


def document_language(text: str) -> str | None:
    """dateparser's code for the language of ``text``, or None when none is usable.

    None when detection fails (too little text), is less sure than the translation
    confidence threshold, or finds a language dateparser has no data for: the document
    then gets year context but no date hints.
    """
    try:
        detected = detect_language(text)
    except LanguageDetectionError:
        return None
    if detected.confidence < get_translation_config().confidence_threshold:
        return None
    code = _DATEPARSER_LANGUAGES.get(detected.language_code, detected.language_code)
    return code if code in language_order else None


def date_hints(text: str, language: str) -> tuple[str, ...]:
    """The chunk's date-like phrases and time-unit snippets, as written, in text order."""
    located = [(text.find(phrase), phrase) for phrase in date_phrases(text, language)]
    located += time_unit_snippets(text, language)
    ordered = sorted(located, key=lambda item: item[0])
    return tuple(dict.fromkeys(phrase for _, phrase in ordered))


def date_phrases(text: str, language: str) -> list[str]:
    """Every phrase dateparser's search finds in ``text``, unfiltered and unresolved.

    Some are not dates ("May I?"); the prompt tells the model to skip those.
    """
    try:
        matches = search_dates(
            text, languages=[language], settings=_SETTINGS, add_detected_language=False
        )
    except OverflowError:
        # dateparser converts every match to UTC, and "9999-12-31 23:00 EST" lands past
        # datetime.max. The phrases are optional; the chunk is not.
        return []
    return [span.strip() for span, _ in matches or []]


def time_unit_snippets(text: str, language: str) -> list[tuple[int, str]]:
    """(position, snippet) for every time-unit word, with the words around it.

    A time-unit word marks a possible relative date ("six weeks later"), which the
    date search does not find.
    """
    snippets = []
    for match in _time_unit_pattern(language).finditer(text):
        before = text[: match.start()].split()[-_UNIT_CONTEXT_WORDS:]
        after = text[match.end() :].split()[:_UNIT_CONTEXT_WORDS]
        snippets.append((match.start(), " ".join([*before, match.group(), *after])))
    return snippets


@functools.cache
def _time_unit_pattern(language: str) -> re.Pattern:
    """The time-unit words of ``language`` in dateparser's data, plus our own extras.

    Words of three letters or more match as whole words; one- or two-letter
    abbreviations ("h", "d") only right after a number ("3 h"), since alone they are
    ordinary words in many languages.
    """
    info = default_loader.get_locale(language).info
    words = {word for key in _UNIT_KEYS for word in info.get(key, [])}
    words |= set(_EXTRA_UNIT_WORDS.get(language, ()))
    full = "|".join(sorted((re.escape(w) for w in words if len(w) >= 3), key=len, reverse=True))
    short = "|".join(sorted((re.escape(w) for w in words if len(w) < 3), key=len, reverse=True))
    # An empty alternative would match every number, or the empty string everywhere.
    parts = [rf"\b(?:{full})\b"] if full else []
    parts += [rf"\d ?(?:{short})\b"] if short else []
    return re.compile("|".join(parts) or r"(?!)", re.IGNORECASE)


def year_context(state: DocumentHintState, text: str) -> tuple[str, ...]:
    """The remembered year mentions before the chunk ``text``, each with its snippet.

    Snippets are cut from the earlier text followed by this chunk, so a mention near
    the end of the previous chunk keeps the words after it.
    """
    surrounding = state.text + text
    return tuple(_year_snippet(surrounding, at) for at in state.mentions)


def _year_snippet(text: str, at: int) -> str:
    """``- 1815: "…text around the mention…"``, on one line."""
    around = text[max(0, at - _SNIPPET_CHARS) : at + 4 + _SNIPPET_CHARS]
    return f'- {text[at : at + 4]}: "…{" ".join(around.split())}…"'


def remember_year_mentions(state: DocumentHintState, text: str) -> DocumentHintState:
    """``state`` after the chunk ``text``: its last year mentions and the text they need.

    Only the text from the oldest kept mention's snippet onward is kept, so the state
    stays small however long the document is.
    """
    surrounding = state.text + text
    new = [m.start() for m in _STATED_YEAR.finditer(surrounding) if m.start() >= len(state.text)]
    mentions = (*state.mentions, *new)[-_YEAR_MENTIONS:]
    keep_from = max(0, mentions[0] - _SNIPPET_CHARS) if mentions else len(surrounding)
    return replace(
        state,
        text=surrounding[keep_from:],
        mentions=tuple(at - keep_from for at in mentions),
    )


def _format_date(value, period: str) -> str:
    return value.strftime(_FORMATS.get(period, "%Y-%m-%d"))


def normalize_absolute_date(text: str) -> str | None:
    """Normalize a date expression to the shapes ``timestamp_from_text`` accepts.

    "23 March 1947" becomes "1947-03-23" and "March 1947" becomes "1947-03":
    the output precision follows dateparser's own period detection, so a month
    name never fabricates a day. Relative or year-less expressions return None.
    The year must be written as four digits: dateparser would otherwise read
    the day in "July 24" as the year 2024, and ``REQUIRE_PARTS`` does not
    catch that.
    """
    if not _STATED_YEAR.search(text):
        return None
    date_data = DateDataParser(languages=["en"], settings=_ABSOLUTE_SETTINGS).get_date_data(text)
    if date_data.date_obj is None:
        return None
    return _format_date(date_data.date_obj, date_data.period)


def next_chunk_hints(
    text: str, state: DocumentHintState
) -> tuple[TemporalHints, DocumentHintState]:
    """The hints for the next chunk of a document, and the state for the chunk after it.

    The document's language is detected once, at its first chunk; without a usable
    language the chunk still gets its year context.
    """
    if not state.detected:
        state = replace(state, language=document_language(text), detected=True)
    hints = TemporalHints(
        date_hints=date_hints(text, state.language) if state.language else (),
        year_context=year_context(state, text),
    )
    return hints, remember_year_mentions(state, text)


def document_temporal_hints(chunk_texts: list[str]) -> list[TemporalHints]:
    """Hints for every chunk of one document, in document order.

    A pure function of the texts: the state (language, recent year mentions) is a
    local that advances from one chunk to the next, so the same texts always yield the
    same hints, however the chunks are later batched for extraction. Nothing carries
    across documents — call once per document.
    """
    state = DocumentHintState()
    hints: list[TemporalHints] = []
    for text in chunk_texts:
        chunk_hints, state = next_chunk_hints(text, state)
        hints.append(chunk_hints)
    return hints


def attach_temporal_hints(chunks) -> None:
    """Compute ``document_temporal_hints`` for ``chunks`` (one document, in order)
    and store each chunk's hints on it, where extraction reads them."""
    for chunk, hints in zip(chunks, document_temporal_hints([chunk.text for chunk in chunks])):
        chunk._temporal_hints = hints


def chunk_temporal_hints(chunk) -> TemporalHints | None:
    """The hints attached to ``chunk``, or None when no document-level pass ran."""
    return getattr(chunk, "_temporal_hints", None)
