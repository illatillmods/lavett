"""Deterministic text analysis: terms, sentences, chunks, entities and dates.

Everything here is a pure function of its input, so derived indexes can be
rebuilt byte for byte from stored sources.
"""

from __future__ import annotations

import functools
import re
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from lavett.util import memo

# A compact multilingual stopword list (English plus common Swedish function words).
STOPWORDS = frozenset("""
a about above after again against all also am an and any are aren't as at be because been before being below
between both but by can can't cannot could couldn't did didn't do does doesn't doing don't down during each few
for from further get got had hadn't has hasn't have haven't having he her here hers herself him himself his how
i i'd i'll i'm i've if in into is isn't it it's its itself just let's me more most much my myself no nor not now
of off on once one only or other our ours ourselves out over own please really same she should shouldn't so some
such than that that's the their theirs them themselves then there there's these they they'd they'll they're they've
this those through to too under until up us use used using very was wasn't we we'd we'll we're we've were weren't
what what's when where which while who whom why will with won't would wouldn't you you'd you'll you're you've your
yours yourself yourselves via vs etc ok okay yes yeah hi hey thanks thank lets let make made want need know think
like still even ever every maybe something anything thing things way also again
och att det som en ett är jag du vi ni de den detta för med på av till från inte men om så har hade var vara
kan ska skulle bara också eller när där här vad hur varför vilken vilket vilka
""".split())

QUESTION_WORDS = frozenset("what how why when where which who whom whose".split())
_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:[./:-][A-Za-z0-9_]+)+|[A-Za-z]+[0-9]+[A-Za-z0-9]*|[a-z]+(?:[A-Z][a-z0-9]+)+|[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+")
_CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")


@memo(maxsize=65536)
def fold(text: str) -> str:
    """Case- and accent-insensitive comparison form."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def words(text: str) -> list[str]:
    return [m.group(0) for m in _WORD_RE.finditer(text)]


@memo(maxsize=65536)
def stem(word: str) -> str:
    """Strip possessives before suffixes. Keep at least four letters after stemming."""
    w = word
    if len(w) > 3 and w.endswith(("'s", "’s")):
        w = w[:-2]
    for suffix, keep in (("ational", "ate"), ("ization", "ize"), ("ations", "ate"), ("ation", "ate"),
                         ("ments", ""), ("ment", ""), ("ingly", ""), ("edly", ""), ("ness", ""), ("ences", ""),
                         ("ence", ""), ("ances", ""), ("ance", ""),
                         ("ings", ""), ("ing", ""), ("ies", "y"), ("ied", "y"), ("ed", ""), ("ly", ""),
                         ("es", ""), ("s", "")):
        if w.endswith(suffix) and len(w) - len(suffix) + len(keep) >= 4:
            w = w[: len(w) - len(suffix)] + keep
            break
    if len(w) >= 5 and w[-1] == w[-2] and w[-1] not in "ls":
        w = w[:-1]
    return w


def split_identifier(token: str) -> list[str]:
    parts = re.split(r"[^A-Za-z0-9]+", token)
    out: list[str] = []
    for part in parts:
        out.extend(p.lower() for p in _CAMEL_RE.findall(part) if p)
    return out


def terms(text: str, *, keep_stopwords: bool = False) -> list[str]:
    """Folded content words, identifiers split into parts, in order (duplicates kept)."""
    return list(_terms(text, keep_stopwords))


@memo(maxsize=16384)
def _terms(text: str, keep_stopwords: bool) -> tuple[str, ...]:
    out: list[str] = []
    for w in words(text):
        f = fold(w).replace("’", "'")
        if not keep_stopwords and (f in STOPWORDS or len(f) < 2 and not f.isdigit()):
            continue
        out.append(f)
    for ident in _IDENT_RE.findall(text):
        for part in split_identifier(ident):
            if part not in STOPWORDS and len(part) > 1:
                out.append(part)
    return tuple(out)


def term_set(text: str) -> set[str]:
    return set(_term_set(text))


@memo(maxsize=16384)
def _term_set(text: str) -> frozenset[str]:
    return frozenset(stem(t) for t in _terms(text, False))


def identifiers(text: str) -> list[str]:
    return list(dict.fromkeys(_IDENT_RE.findall(text)))


# --------------------------------------------------------------------------- sentences and lines
_SENT_END = re.compile(r"(?<=[.!?…])[\"'”’)\]]*\s+(?=[\"'“‘(\[]?[A-ZÅÄÖÉÜ0-9`*#-])")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_TITLE_ABBREV = re.compile(r"(?:^|[\s(\"'“‘])(?:dr|mr|mrs|ms|mx|prof|st|mt|sr|jr|rev|gen|capt|lt|vs|e\.g|i\.e|cf)\.$",
                           re.I)
_NUMBER_ABBREV = re.compile(r"(?:^|[\s(\"'“‘])(?:no|nr|nos|kl|ca|approx|tel|ref|fig|vol|ch|sec|art|p|pp|jan|feb|mar|"
                            r"apr|jun|jul|aug|sep|sept|oct|nov|dec)\.$", re.I)


def _abbreviation_end(before: str, after: str) -> bool:
    """Does a sentence-like break follow an abbreviation (so the sentence goes on)?"""
    if _TITLE_ABBREV.search(before):
        return True
    return bool(after[:1].isdigit() and _NUMBER_ABBREV.search(before))


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    line: int  # 1-based line number of ``start``

    def text(self, source: str) -> str:
        return source[self.start:self.end]


def line_starts(text: str) -> list[int]:
    starts = [0]
    for index, char in enumerate(text):
        if char == "\n":
            starts.append(index + 1)
    return starts


def line_of(starts: list[int], offset: int) -> int:
    import bisect

    return bisect.bisect_right(starts, offset)


def sentences(text: str) -> list[Span]:
    """Sentence-ish spans: lines, bullets and sentence punctuation; fenced code is one unit."""
    spans: list[Span] = []
    starts = line_starts(text)
    in_fence = False
    fence_start = 0
    offset = 0
    for raw_line in text.splitlines(keepends=True):
        line = raw_line.rstrip("\r\n")
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            if in_fence:
                end = offset + len(line)
                spans.append(Span(fence_start, end, line_of(starts, fence_start)))
                in_fence = False
            else:
                in_fence = True
                fence_start = offset
            offset += len(raw_line)
            continue
        if in_fence or not stripped:
            offset += len(raw_line)
            continue
        lead = len(line) - len(line.lstrip())
        body_start = offset + lead
        bullet = _BULLET.match(line)
        if bullet:
            body_start = offset + bullet.end()
        segment = text[body_start: offset + len(line)]
        cursor = 0
        for match in _SENT_END.finditer(segment):
            if _abbreviation_end(segment[max(cursor, match.start() - 12):match.start()], segment[match.end():]):
                continue
            piece_end = match.start()
            if piece_end - cursor >= 2:
                spans.append(Span(body_start + cursor, body_start + piece_end, line_of(starts, body_start + cursor)))
            cursor = match.end()
        if len(segment) - cursor >= 1:
            tail = segment[cursor:].rstrip()
            if tail:
                spans.append(Span(body_start + cursor, body_start + cursor + len(tail),
                                  line_of(starts, body_start + cursor)))
        offset += len(raw_line)
    if in_fence:
        spans.append(Span(fence_start, len(text), line_of(starts, fence_start)))
    return spans


# --------------------------------------------------------------------------- chunks
@dataclass(frozen=True)
class Chunk:
    ord: int
    start: int
    end: int
    line_start: int
    line_end: int
    text: str


_BOUNDARY = re.compile(r"^(?:#{1,6}\s|```|~~~|def |class |async def |function |func |fn |impl |pub fn |\s*$|---+$|===+$|\*\*\*)")


def chunk_text(text: str, *, target: int = 900, hard: int = 1800, min_size: int = 120) -> list[Chunk]:
    """Line-aligned chunks that prefer natural boundaries; every chunk is an exact substring."""
    if not text:
        return []
    if len(text) <= hard:
        stripped_end = len(text)
        return [Chunk(0, 0, stripped_end, 1, text.count("\n", 0, max(0, stripped_end - 1)) + 1, text)]
    lines = text.splitlines(keepends=True)
    chunks: list[Chunk] = []
    start = 0
    start_line = 1
    size = 0
    offset = 0
    line_no = 0
    pending_end = 0
    for index, line in enumerate(lines):
        line_no = index + 1
        boundary = bool(_BOUNDARY.match(line))
        if (size >= target and boundary) or size >= target * 1.4 or (size + len(line) > hard and size >= min_size):
            chunks.append(_make(text, len(chunks), start, offset, start_line))
            start = offset
            start_line = line_no
            size = 0
        if len(line) > hard:
            # A single very long line: split at sentence or space boundaries.
            piece_start = offset
            while piece_start < offset + len(line):
                cut = min(offset + len(line), piece_start + hard)
                if cut < offset + len(line):
                    space = text.rfind(" ", piece_start + min_size, cut)
                    cut = space + 1 if space > piece_start else cut
                if size and start < piece_start:
                    chunks.append(_make(text, len(chunks), start, piece_start, start_line))
                chunks.append(_make(text, len(chunks), piece_start, cut, line_no))
                piece_start = cut
                start = cut
                size = 0
            start_line = line_no + 1
            offset += len(line)
            continue
        size += len(line)
        offset += len(line)
        pending_end = offset
    if start < len(text):
        chunks.append(_make(text, len(chunks), start, len(text), start_line))
    del pending_end
    return [c for c in chunks if c.text.strip()] or chunks[:1]


def _make(text: str, ordinal: int, start: int, end: int, start_line: int) -> Chunk:
    body = text[start:end]
    newlines = body.count("\n")
    line_end = start_line + newlines - (1 if body.endswith("\n") and newlines else 0)
    return Chunk(ordinal, start, end, start_line, max(start_line, line_end), body)


# --------------------------------------------------------------------------- entities
_PATH_RE = re.compile(r"(?<![\w/])(?:[\w.-]+/)+[\w.-]+\.[A-Za-z0-9]{1,8}\b|`[^`\n]{2,80}`")
_URL_RE = re.compile(r"https?://[^\s)>\]\"']+")
_CAP_RE = re.compile(r"\b(?:[A-ZÅÄÖ][\w'’-]*[a-zåäö0-9][\w'’-]*|[A-Z]{2,}[0-9]*)(?:\s+(?:of|de|von|van|the)?\s*[A-ZÅÄÖ][\w'’-]*)*")
_VERSION_RE = re.compile(r"\bv?\d+\.\d+(?:\.\d+)*(?:[-+][\w.]+)?\b")
_ALIAS_PATTERNS = (
    re.compile(r"(?P<a>[\w .'-]{2,40}?)\s*\((?:aka|a\.k\.a\.|also called|also known as|called|i\.e\.|=)\s*(?P<b>[^)]{2,40})\)", re.I),
    re.compile(r"(?P<a>[\w.'-]{2,40}(?:\s[\w.'-]{1,20}){0,3}),?\s+(?:also known as|aka|a\.k\.a\.|also called|which we call|we call it|nicknamed)\s+[\"'“]?(?P<b>[\w .'-]{2,40}?)[\"'”]?(?=[.,;:!?)]|$)", re.I),
    re.compile(r"(?:call|name|rename[sd]?)\s+(?:it|this|that|the [\w-]+)\s+[\"'“`]?(?P<b>[\w .'-]{2,40}?)[\"'”`]?(?=[.,;:!?)]|$)", re.I),
    re.compile(r"(?P<a>[\w.'-]{2,40}) (?:is|was) (?:now )?(?:renamed|called) (?:to )?[\"'“`]?(?P<b>[\w .'-]{2,40}?)[\"'”`]?(?=[.,;:!?)]|$)", re.I),
)
_CAP_STOP = frozenset({"I", "The", "A", "An", "This", "That", "These", "Those", "It", "We", "You", "He", "She",
                       "They", "My", "Our", "Your", "If", "When", "Then", "But", "And", "Or", "So", "Please",
                       "Yes", "No", "Not", "Do", "Don't", "Use", "Let's", "Also", "Now", "Today", "Here", "There",
                       "What", "How", "Why", "Where", "Which", "Who", "Can", "Could", "Should", "Would", "Is",
                       "Are", "Was", "Were", "Ok", "OK", "Okay", "Thanks", "Hi", "Hey", "Note", "Dev", "Lead",
                       "Tester", "User", "Assistant", "Actually", "Instead", "After", "Before", "Next", "First",
                       "Run", "Try", "Make", "Add", "Fix", "Keep", "Check", "Remove", "Update", "Write", "Read"})


def entity_candidates(text: str) -> list[tuple[str, str]]:
    """(surface, kind) candidates: paths/code, URLs, versions and capitalized names."""
    found: dict[str, str] = {}
    for match in _PATH_RE.finditer(text):
        surface = match.group(0).strip("`")
        if len(surface) >= 3:
            found.setdefault(surface, "code")
    for match in _URL_RE.finditer(text):
        found.setdefault(match.group(0).rstrip(".,;"), "url")
    for match in _VERSION_RE.finditer(text):
        found.setdefault(match.group(0), "version")
    for ident in identifiers(text):
        if len(ident) >= 4:
            found.setdefault(ident, "code")
    for match in _CAP_RE.finditer(text):
        surface = match.group(0).strip()
        first = surface.split()[0]
        if first in _CAP_STOP and len(surface.split()) == 1:
            continue
        if surface.split()[0] in _CAP_STOP:
            surface = " ".join(surface.split()[1:])
            if not surface:
                continue
        if len(surface) >= 2 and not surface.isdigit():
            found.setdefault(surface, "name")
    return list(found.items())


# Words without which no alias pattern can match: a text lacking all of them is skipped without running the
# patterns (they scan every position of a long log otherwise). Each pattern's own cue is listed.
_ALIAS_CUES = re.compile(r"\(\s*(?:aka|a\.k\.a\.|also called|also known as|called|i\.e\.|=)|also known as|aka|a\.k\.a\.|"
                         r"also called|which we call|we call it|nicknamed|call\s|name\s|renamed?[sd]?\s|called", re.I)


def alias_pairs(text: str) -> list[tuple[str, str]]:
    """Explicitly stated aliases ("Postgres (aka the main DB)", "we call it Atlas")."""
    pairs: list[tuple[str, str]] = []
    if not _ALIAS_CUES.search(text):
        return pairs
    for pattern in _ALIAS_PATTERNS:
        for match in pattern.finditer(text):
            a = (match.groupdict().get("a") or "").strip(" .,'\"")
            b = (match.group("b") or "").strip(" .,'\"")
            if b and a and fold(a) != fold(b):
                pairs.append((_tail_phrase(a), b))
            elif b and not a:
                pairs.append(("", b))
    return pairs


def _tail_phrase(value: str, max_words: int = 4) -> str:
    parts = value.split()
    kept = [p for p in parts if fold(p) not in STOPWORDS] or parts
    return " ".join(kept[-max_words:])


def norm_entity(surface: str) -> str:
    value = fold(surface).strip(" `'\".,;:()[]{}")
    value = re.sub(r"^(?:the|a|an)\s+", "", value)
    return re.sub(r"\s+", " ", value)


# --------------------------------------------------------------------------- time
MONTHS = {m: i for i, m in enumerate(
    "january february march april may june july august september october november december".split(), 1)}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})
MONTHS.update({"sept": 9, "januari": 1, "februari": 2, "mars": 3, "maj": 5, "juni": 6, "juli": 7, "augusti": 8,
               "oktober": 10})
WEEKDAYS = {d: i for i, d in enumerate("monday tuesday wednesday thursday friday saturday sunday".split())}
_ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MONTH_DAY = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + "|".join(sorted(MONTHS, key=len, reverse=True)) +
                        r")\b(?:\s+(\d{4}))?|\b(" + "|".join(sorted(MONTHS, key=len, reverse=True)) +
                        r")\s+(\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s+(\d{4}))?", re.I)
_MONTH_ONLY = re.compile(r"\b(?:in|during|since|before|after|by|until)\s+(" +
                         "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\b(?:\s+(\d{4}))?", re.I)
_RELATIVE = re.compile(r"\b(today|yesterday|this week|last week|this month|last month|this year|last year|"
                       r"(\d+)\s+(day|week|month)s?\s+ago|last\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
                       r"recently|lately)\b", re.I)


@dataclass(frozen=True)
class TimeRange:
    start: float
    end: float
    label: str


def _day_range(day: datetime, label: str, days: int = 1) -> TimeRange:
    start = day.replace(hour=0, minute=0, second=0, microsecond=0)
    return TimeRange(start.timestamp(), (start + timedelta(days=days)).timestamp(), label)


def time_ranges(text: str, *, reference: float | None = None) -> list[TimeRange]:
    """Absolute UTC ranges mentioned in ``text``, resolved against ``reference`` (default now)."""
    ref = datetime.fromtimestamp(reference if reference is not None else time.time(), tz=timezone.utc)
    found: list[TimeRange] = []
    for match in _ISO_DATE.finditer(text):
        try:
            day = datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)), tzinfo=timezone.utc)
        except ValueError:
            continue
        found.append(_day_range(day, match.group(0)))
    for match in _MONTH_DAY.finditer(text):
        if match.group(1):
            day_s, month_s, year_s = match.group(1), match.group(2), match.group(3)
        else:
            month_s, day_s, year_s = match.group(4), match.group(5), match.group(6)
        try:
            year = int(year_s) if year_s else ref.year
            day = datetime(year, MONTHS[month_s.lower()], int(day_s), tzinfo=timezone.utc)
            if not year_s and day > ref + timedelta(days=1):
                day = day.replace(year=year - 1)
        except (ValueError, KeyError):
            continue
        found.append(_day_range(day, match.group(0)))
    for match in _MONTH_ONLY.finditer(text):
        month = MONTHS[match.group(1).lower()]
        year = int(match.group(2)) if match.group(2) else ref.year
        if not match.group(2) and month > ref.month:
            year -= 1
        start = datetime(year, month, 1, tzinfo=timezone.utc)
        end = datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=timezone.utc)
        found.append(TimeRange(start.timestamp(), end.timestamp(), match.group(0)))
    for match in _RELATIVE.finditer(text):
        label = match.group(0).lower()
        today = ref.replace(hour=0, minute=0, second=0, microsecond=0)
        if label == "today":
            found.append(_day_range(today, label))
        elif label == "yesterday":
            found.append(_day_range(today - timedelta(days=1), label))
        elif label == "this week":
            found.append(_day_range(today - timedelta(days=today.weekday()), label, 7))
        elif label == "last week":
            found.append(_day_range(today - timedelta(days=today.weekday() + 7), label, 7))
        elif label == "this month":
            found.append(TimeRange(today.replace(day=1).timestamp(), ref.timestamp() + 1, label))
        elif label == "last month":
            first = today.replace(day=1)
            prev = (first - timedelta(days=1)).replace(day=1)
            found.append(TimeRange(prev.timestamp(), first.timestamp(), label))
        elif label == "this year":
            found.append(TimeRange(today.replace(month=1, day=1).timestamp(), ref.timestamp() + 1, label))
        elif label == "last year":
            start = today.replace(year=today.year - 1, month=1, day=1)
            found.append(TimeRange(start.timestamp(), today.replace(month=1, day=1).timestamp(), label))
        elif label in ("recently", "lately"):
            found.append(TimeRange((today - timedelta(days=14)).timestamp(), ref.timestamp() + 1, label))
        elif match.group(2):
            amount = int(match.group(2))
            unit = match.group(3).lower()
            days = amount * {"day": 1, "week": 7, "month": 30}[unit]
            center = today - timedelta(days=days)
            span = {"day": 1, "week": 4, "month": 15}[unit]
            found.append(TimeRange((center - timedelta(days=span)).timestamp(),
                                   (center + timedelta(days=span + 1)).timestamp(), label))
        elif match.group(4):
            target = WEEKDAYS[match.group(4).lower()]
            delta = (today.weekday() - target) % 7 or 7
            found.append(_day_range(today - timedelta(days=delta), label))
    return found


ORDER_HINTS = {
    "latest": re.compile(r"\b(latest|current(?:ly)?|now|newest|most recent|final|today|still|anymore|any more|"
                         r"these days|right now|nu|senaste)\b", re.I),
    "earliest": re.compile(r"\b(first|originally|original|initially|initial|earliest|at the start|in the beginning|"
                           r"before (?:we|the) (?:changed|switched))\b", re.I),
}


def order_hint(text: str) -> str:
    if ORDER_HINTS["earliest"].search(text):
        return "earliest"
    if ORDER_HINTS["latest"].search(text):
        return "latest"
    return ""
