"""Find what matters: cheap exact/lexical recall first, broader routes only when needed.

Arms (each capped, fused by weighted reciprocal rank):

* ``fts``     BM25 over chunks (exact words plus light stems as prefixes);
* ``phrase``  quoted phrases and code identifiers as exact phrases;
* ``entity``  names and stated aliases ("Postgres (aka the main DB)");
* ``state``   decisions, corrections, questions and todos sharing query terms;
* ``time``    events inside dates the query names ("last week", "2026-10-02");
* ``dense``   optional local embeddings, for paraphrases (only when present);
* ``recent``  the latest user turns, for vague continuation questions.

A unique top hit from any arm is kept (interleave guarantee), near-duplicates
are diversified (MMR), and the result reports which arms found each hit and
how well the query terms were covered. Under ``effort="auto"`` partial coverage
escalates cheaply (relaxed terms, synonyms, sub-questions), weak coverage also
asks the optional embedder, and an ambiguous ranking is reranked (cross-encoder
when installed, else stored-vector similarity); ``effort="full"`` asks every
installed model; ``effort="cheap"`` never escalates. The hook, API, MCP and
bench share these rules through one model stack. An empty or weak result is
reported as such, never padded.
"""

from __future__ import annotations

import math
import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

from lavett.store import Store, handle_for
from lavett.text import (alias_pairs, entity_candidates, fold, identifiers, norm_entity, order_hint, stem, term_set,
                         terms, time_ranges)

RRF_K = 60
# Each retrieval route contributes up to MESSAGE_ROUTE messages. Keep the top
# MESSAGE_HEAD after reciprocal rank fusion with MESSAGE_OFFSET.
MESSAGE_HEAD = 24
MESSAGE_ROUTE = 40
MESSAGE_OFFSET = 10
MESSAGE_ROUTE_WEIGHTS = {"lexical": 1.0, "dense": 1.0, "hits": 0.5, "exact": 4.0, "trigram": 0.7}
TRIGRAMS = 64  # character trigrams a request is matched by, at most
TRIGRAM_SHARE = 0.5  # a passage found by trigrams alone holds at least this share of the request's trigrams
# The order in which an occurrence of shared content stands for its message: what the person said first, then a file,
# then the assistant's and tools' copies (the latest of each). Identical bytes said by the person and later repeated by
# the assistant are the person's message; the copy never lends its authority (or loses the person's).
OCCURRENCE_ORDER = "CASE e.role WHEN 'user' THEN 0 WHEN 'note' THEN 0 WHEN 'file' THEN 1 WHEN 'assistant' THEN 2 " \
                   "WHEN 'tool' THEN 3 ELSE 4 END"
# A request about what the other side said (the assistant, a tutor or coach): their messages rank as the person's do.
COUNTERPART = re.compile(
    r"\b(?:you (?:said|told|suggested|recommended|mentioned|proposed|wrote|gave|listed|explained|answered|replied|"
    r"advised|offered|shared|provided|described)|your (?:suggestions?|recommendations?|advice|answers?|reply|replies|"
    r"list|explanation|tips?|ideas?)|did you|the assistant|assistant'?s|(?:the |my )?(?:tutor|coach|teacher)(?:'s)?|"
    r"you previously|you earlier|remind me what you)\b", re.I)
DENSE_BELOW = 0.5  # effort "auto": coverage below which the optional embedder is asked
DENSE_BEST_LINE = 0.6  # ... or when no single passage carries this share of the request's subject words
SIM_FLOOR, SIM_SPAN = 0.20, 0.30  # embedding similarity -> coverage (see semantic_coverage)
ARM_WEIGHTS = {"fts": 1.0, "phrase": 1.25, "entity": 0.8, "state": 1.0, "time": 1.1, "dense": 0.95, "recent": 0.45,
               "relaxed": 0.6, "subq": 0.9, "intent": 0.9,
               # verified exact matches: the named path, the definition of the named identifier, the literal itself
               "path": 4.0, "definition": 4.0, "literal": 2.5,
               # character trigrams: words of any language by their parts (compounds, inflections, typos)
               "trigram": 0.7}
EXACT_ORDER = ("definition", "path", "literal")
EXACT_ARMS = frozenset(EXACT_ORDER)
# A literal the request names: quoted (`x`, "x", «x», “x”) or written as an identifier (snake_case, camelCase, a path,
# a version, a dotted or @-name). It is matched exactly, character for character, apart from the index's word forms.
_QUOTED_LITERAL = re.compile(r"`([^`\n]{1,200})`|\"([^\"\n]{1,200})\"|«([^»\n]{1,200})»|“([^”\n]{1,200})”")
_EDGE = ".,;:!?()[]{}'\"“”‘’«»<>"
_DEFINES = re.compile(r"\b(?:defin(?:e|es|ed|ing|ition|itions)|declar(?:e|es|ed|ation)|where is \S+ (?:implemented|"
                      r"written)|implementation of)\b", re.I)
_PATHLIKE = re.compile(r"[/\\]|^[^\s/\\]+\.[A-Za-z0-9]{1,8}$")


def trigram_expression(text: str) -> str:
    """An FTS5 OR-expression of the character trigrams of a request's content words (any language; stopwords of
    the languages the word index knows are left out), at most ``TRIGRAMS``, longest words first."""
    words = sorted({w for w in terms(text) if len(w) >= 3 and not w.isdigit()}, key=lambda w: (-len(w), w))
    grams: list[str] = []
    for word in words:
        for i in range(len(word) - 2):
            gram = word[i:i + 3]
            if gram not in grams:
                grams.append(gram)
    return " OR ".join(_fts_quote(g) for g in grams[:TRIGRAMS])


def trigram_share(query: str, text: str) -> float:
    """The share of the character trigrams of a request's content words that a text contains (case and accents
    folded): an inflected or compounded form of an asked word still shares most of them; scattered letters do not."""
    words = {fold(w) for w in terms(query) if len(w) >= 3 and not w.isdigit()}
    wanted = {w[i:i + 3] for w in words for i in range(len(w) - 2)}
    if not wanted:
        return 0.0
    body = fold(text)
    return sum(1 for g in wanted if g in body) / len(wanted)


def literals(text: str) -> list[str]:
    """The exact literals a request names, quoted ones first (see ``_QUOTED_LITERAL``)."""
    found = [next(g for g in m.groups() if g is not None).strip() for m in _QUOTED_LITERAL.finditer(text)]
    unquoted = _QUOTED_LITERAL.sub(" ", text)
    for token in unquoted.split():
        token = token.strip(_EDGE)
        if not token or len(token) < 2 and token.isalnum() or \
                token.isalpha() and (token.islower() or token.isupper() or token.istitle()):
            continue
        inner = token[1:-1]
        if any(c in inner for c in "_/\\.@") or any(c.isdigit() for c in token) and any(c.isalpha() for c in token) \
                or any(a.islower() and b.isupper() for a, b in zip(token, token[1:])) \
                or any(c in token for c in "+#") and any(c.isalpha() for c in token) \
                or not any(c.isalnum() for c in token) and any(ord(c) > 127 for c in token):  # ("✅", "C++", "C#")
            found.append(token)
    return [x for x in dict.fromkeys(found) if x]


def _exactness(literal: str, text: str) -> int:
    """3: the literal stands as its own token, exactly; 2: exactly, inside other text; 1: equal only after Unicode
    normalization (NFC: composed and decomposed forms); 0: not there. Case and accents are never folded."""
    import unicodedata

    if literal in text:
        return 3 if re.search(r"(?<![\w])" + re.escape(literal) + r"(?![\w])", text) else 2
    if unicodedata.normalize("NFC", literal) in unicodedata.normalize("NFC", text):
        return 1
    return 0


def python_definitions(text: str) -> frozenset[str]:
    """Names a Python source defines (functions, classes, module-level assignments), as Python reads them (NFKC).
    Parsed, never executed; empty when the text is not Python."""
    import ast
    import unicodedata

    if len(text) > 400_000:
        return frozenset()
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return frozenset()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                if isinstance(target, ast.Name):
                    names.add(target.id)
    return frozenset(unicodedata.normalize("NFKC", n) for n in names)
ARM_CAP = 40
ROLE_PRIOR = {"user": 1.0, "note": 1.0, "file": 0.85, "assistant": 0.72, "tool": 0.55, "system": 0.4}
TOOL_QUERY = re.compile(r"\b(error|errors|fail(?:ed|ing|ure)?|test(?:s)?|log|logs|output|stack ?trace|exception|"
                        r"build|exit code|warning|traceback|stderr|crash(?:ed)?)\b", re.I)
VAGUE = re.compile(r"^\s*(?:continue|go on|keep going|where (?:were|was) (?:we|i)|what (?:were|was) (?:we|i) "
                    r"(?:doing|working on)|status|recap|summary|catch me up|what'?s next|next\??|resume|fortsätt)\b", re.I)
INTENTS = (
    ("open", re.compile(r"\b(open|unresolved|unanswered|undecided|pending|outstanding|still (?:need|to do|left|broken|failing)|"
                        r"todo|to-do|remaining|left to do|not (?:yet )?(?:done|fixed|decided)|blocking|blockers?|"
                        r"what(?:'s| is) (?:left|next)|next steps?)\b", re.I),
     ("question", "issue", "todo", "goal"), ("open",)),
    ("done", re.compile(r"\b(fixed|done|finished|completed?|resolved|shipped|solved|closed|works now|already)\b", re.I),
     ("done", "issue", "todo"), ("current", "resolved", "done")),
    ("rejected", re.compile(r"\b(rule[ds]? out|rejected?|not (?:to )?use|avoid|dropped|abandoned|stopped using|"
                            r"don'?t use|should(?:n'?t| not) (?:be )?use|no longer|instead of|ruled|fail(?:ed|s)?|"
                            r"did(?:n'?t| not) work|tried|attempt(?:ed|s)?|gave up|dead ends?)\b", re.I),
     ("rejection", "correction", "issue"), ("current", "superseded", "open")),
    ("changed", re.compile(r"\b(changed?|switched|corrected|correction|replaced|updated|revised|instead|anymore|"
                           r"no longer|used to|originally|before)\b", re.I),
     ("correction", "decision", "constraint", "preference", "statement"), ("current", "superseded")),
    ("decided", re.compile(r"\b(decid(?:e|ed|ing)|decisions?|chose|chosen|choice|agreed|settled|the plan|picked|"
                           r"should (?:we|i) (?:use|pick|go with)|(?:which|what) [\w -]{1,40} (?:should|do|are) (?:we|i) "
                           r"(?:use|using|pick)|(?:are|do) we (?:use|using))\b", re.I),
     ("correction", "decision", "accepted", "constraint", "preference", "instruction"), ("current", "accepted")),
    ("constraint", re.compile(r"\b(constraints?|rules?|must|never|always|requirements?|allowed|limits?|policy)\b", re.I),
     ("constraint", "rejection"), ("current",)),
    ("goal", re.compile(r"\b(goals?|aim|objective|trying to|purpose|why are we)\b", re.I), ("goal",), ("open", "done")),
    ("uncertain", re.compile(r"\b(uncertain|unclear|unknown|unsure|not sure|ambiguous|tentative|unverified|unconfirmed|"
                             r"open question|remains? (?:open|uncertain|unclear))\b", re.I),
     ("question", "statement", "issue", "decision"), ("open", "current")),
    ("advice", re.compile(r"\b(advice|advised?|recommend(?:ed|ations?)?|suggest(?:ed|ions?)?|tips?|told (?:me|us|them) to|"
                          r"what should (?:i|we) do|guidance|instructions?)\b", re.I),
     ("instruction", "proposal", "decision", "correction", "accepted"), ("current", "accepted", "open", "superseded")),
    ("issue", re.compile(r"\b(struggl\w*|problems?|issues?|obstacles?|weakness(?:es)?|difficult\w*|hard|bugs?|"
                         r"blockers?|blocked|mistakes?|wrong|failing|broken|recurring|active|ongoing|"
                         r"still (?:happening|there|an issue|a problem))\b", re.I),
     ("issue", "rejection", "statement"), ("open", "current")),
    ("preference", re.compile(r"\b(prefer(?:s|ence|red)?|like|dislike|favou?rite)\b", re.I),
     ("preference",), ("current", "superseded")),
)
SYNONYMS = {
    "db": ["database"], "database": ["db"], "repo": ["repository"], "repository": ["repo"],
    "auth": ["authentication", "login"], "authentication": ["auth", "login"], "login": ["auth", "sign"],
    "config": ["configuration", "settings"], "configuration": ["config", "settings"], "settings": ["config"],
    "deploy": ["release", "ship", "rollout"], "release": ["deploy", "ship"], "ship": ["deploy", "release"],
    "bug": ["issue", "defect", "error"], "issue": ["bug", "problem"], "problem": ["issue", "bug"],
    "test": ["spec", "check"], "tests": ["spec", "checks"], "doc": ["documentation", "docs"],
    "docs": ["documentation"], "documentation": ["docs"], "perf": ["performance", "latency"],
    "performance": ["perf", "latency", "speed"], "slow": ["latency", "performance"], "fast": ["performance"],
    "meeting": ["call", "sync"], "call": ["meeting"], "price": ["cost", "pricing"], "cost": ["price", "spend"],
    "budget": ["cost", "spend"], "deadline": ["due", "date"], "remove": ["delete", "drop"], "delete": ["remove"],
    "bigger": ["larger"], "smaller": ["reduce"], "use": ["using", "chose", "choose"], "chosen": ["pick", "selected"],
    "choose": ["pick", "select"], "picked": ["chose", "selected"], "decide": ["decision", "chose"],
    "decided": ["decision", "chose"], "decision": ["decided", "chose"], "plan": ["approach", "idea"],
    "approach": ["plan", "idea", "strategy"], "idea": ["approach", "plan"], "fix": ["resolve", "repair"],
    "broken": ["fail", "error"], "move": ["relocate", "switch"], "switch": ["move", "migrate"],
    "home": ["house", "apartment"], "apartment": ["flat", "home"], "flat": ["apartment"], "car": ["vehicle"],
    "doctor": ["gp", "physician"], "gp": ["doctor"], "kid": ["child", "children"], "child": ["kid"],
    "job": ["work", "role"], "work": ["job"], "trip": ["travel", "vacation"], "travel": ["trip"],
    "vacation": ["holiday", "trip"], "holiday": ["vacation"], "language": ["lang"],
    "uncertain": ["unclear", "unsure", "unknown", "ambiguous"], "unclear": ["uncertain", "unsure"],
    "unknown": ["unclear", "uncertain"], "struggle": ["weakness", "recurring", "mistake", "difficulty"],
    "resolved": ["fixed", "stable", "solved", "done"], "fixed": ["resolved", "solved", "stable"],
    "active": ["recurring", "still", "ongoing"], "advice": ["suggest", "recommend", "should", "try"],
}


@dataclass(eq=False)
class Hit:
    chunk: int
    blob: str
    event: int
    key: str
    role: str
    kind: str
    origin: str
    ts: float
    session: str
    path: str
    line_start: int
    line_end: int
    start: int
    end: int
    text: str
    score: float = 0.0
    arms: dict[str, int] = field(default_factory=dict)
    occurrences: int = 1
    statuses: list[str] = field(default_factory=list)
    topical: float = 0.0  # share of the request's informative subject words (IDF-weighted) this passage contains
    sim: float | None = None  # embedding similarity to the request, when the optional embedder was asked

    @property
    def handle(self) -> str:
        return handle_for(self.key, self.line_start, self.line_end)

    def as_dict(self) -> dict[str, Any]:
        from lavett.applicability import scope
        return {"scope": sorted(scope(self.text)), "handle": self.handle, "role": self.role, "origin": self.origin, "sha256": self.blob, "kind": self.kind, "ts": self.ts, "path": self.path,
                "lines": [self.line_start, self.line_end], "score": round(self.score, 5), "arms": self.arms,
                "occurrences": self.occurrences, "statuses": self.statuses, "topical": round(self.topical, 3),
                "sim": None if self.sim is None else round(self.sim, 3), "text": self.text}


# Words that frame a question rather than name its subject ("remind me...", "what questions are still open?").
FRAME_WORDS = frozenset({"remind", "recall", "tell", "told", "say", "said", "mention", "mentioned", "earlier",
                         "previously", "again", "exactly", "question", "questions", "thing", "things", "item", "items",
                         "stuff", "part", "parts", "point", "points", "topic", "topics", "option", "options", "one",
                         "ones", "currently", "current", "latest", "now", "today", "anymore", "approach",
                         "approaches", "idea", "ideas", "solution", "solutions", "way", "ways", "method", "methods",
                         "statement", "statements", "versus", "since", "given", "give",
                         # asking for whatever is known about something ("what's the status of Falcon?")
                         "status", "update", "updates", "progress", "situation", "news", "overview"})
_DATE_SPANS = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,9}\b(?:\s+\d{4})?|"
                         r"\b(?:yesterday|last week|this week|last month|this month|last year|this year|"
                         r"\d+\s+(?:day|week|month)s?\s+ago|recently|lately)\b", re.I)


# The literal cue words of each intent pattern ("decid", "rule", "open", "struggl", ...): a word inside an intent
# match is the intent's cue only if it starts with one of these; the subject a pattern spans ("which *package
# manager* do we use") stays part of the topic.
INTENT_CUES = {name: tuple(sorted({w for w in re.findall(r"[a-z]{3,}", pattern.pattern)}, key=len, reverse=True))
               for name, pattern, _, _ in INTENTS}


def topic_stems(text: str) -> dict[str, str]:
    """stem -> word for the words that name what a request is about: its content words without the intent cue
    ("what did we decide", "still open"), dates and question framing. Empty for a pure intent question such as
    "What is still open?"; then the intent alone selects."""
    cues: set[str] = set()
    for name, pattern, _, _ in INTENTS:
        for match in pattern.finditer(text):
            for word in terms(match.group(0), keep_stopwords=True):
                if any(word == cue or len(cue) >= 4 and word.startswith(cue) or
                       len(word) >= 3 and cue.startswith(word) and len(cue) - len(word) <= 2  # "bugs?" names "bug"
                       for cue in INTENT_CUES[name]):
                    cues.add(word)
    stripped = _DATE_SPANS.sub(" ", text)
    out: dict[str, str] = {}
    for t in terms(stripped):
        if len(t) > 2 and t not in FRAME_WORDS and t not in cues and not t.isdigit():
            out.setdefault(stem(t), t)
    return out


@dataclass(eq=False)
class Message:
    """One whole stored message (an occurrence) proposed for a packet, with the routes that found it."""

    event: int
    key: str
    role: str
    kind: str
    origin: str
    host: str
    ts: float
    session: str
    path: str
    blob: str
    chunk: int  # the best matching chunk of the message (its excerpt is the fallback when the whole cannot fit)
    score: float = 0.0
    ranks: dict[str, int] = field(default_factory=dict)
    occurrences: int = 1
    sim: float | None = None

    @property
    def handle(self) -> str:
        return handle_for(self.key)

    def as_dict(self) -> dict[str, Any]:
        return {"handle": self.handle, "role": self.role, "kind": self.kind, "origin": self.origin, "ts": self.ts,
                "path": self.path, "sha256": self.blob, "score": round(self.score, 5), "ranks": self.ranks,
                "occurrences": self.occurrences, "sim": None if self.sim is None else round(self.sim, 3)}


@dataclass
class Query:
    text: str
    terms: list[str]
    stems: set[str]
    phrases: list[str]
    entities: list[str]
    ranges: list[Any]
    order: str
    tool_focus: bool
    vague: bool
    intents: list[str] = field(default_factory=list)
    topic: dict[str, str] = field(default_factory=dict)  # subject stem -> a word of the request
    literals: list[str] = field(default_factory=list)  # exact literals the request names (``literals``)
    defines: bool = False  # the request asks where something is defined

    @classmethod
    def parse(cls, text: str, *, reference: float | None = None) -> "Query":
        quoted = [m.group(1) or m.group(2) for m in re.finditer(r"\"([^\"]{2,120})\"|`([^`]{2,120})`", text)]
        idents = [i for i in identifiers(text) if len(i) >= 4]
        found_entities = [norm_entity(s) for s, kind in entity_candidates(text) if kind in ("name", "code", "version")]
        content = terms(text)
        intents = [name for name, pattern, _, _ in INTENTS if pattern.search(text)]
        return cls(text=text, terms=content, stems={stem(t) for t in content}, phrases=list(dict.fromkeys(quoted + idents)),
                   entities=[e for e in dict.fromkeys(found_entities) if len(e) >= 2],
                   ranges=time_ranges(text, reference=reference), order=order_hint(text),
                   tool_focus=bool(TOOL_QUERY.search(text)), vague=bool(VAGUE.match(text)) or len(content) < 2,
                   intents=intents, topic=topic_stems(text), literals=literals(text), defines=bool(_DEFINES.search(text)))


@dataclass
class Result:
    query: Query
    hits: list[Hit]
    coverage: float
    effort: str
    arms: dict[str, int]
    timings: dict[str, float]
    escalated: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    best_line: float = 0.0  # the highest share of the request's subject one passage carries (IDF-weighted)
    best_sim: float | None = None  # the highest embedding similarity among the hits, when the embedder was asked
    messages: list[Message] = field(default_factory=list)  # whole messages a packet considered (``Retriever.messages``)

    @property
    def sufficient(self) -> bool:
        return bool(self.hits) and self.coverage >= 0.5

    def as_dict(self) -> dict[str, Any]:
        return {"query": self.query.text, "coverage": round(self.coverage, 3), "sufficient": self.sufficient,
                "best_line": round(self.best_line, 3),
                "best_sim": None if self.best_sim is None else round(self.best_sim, 3),
                "effort": self.effort, "escalated": self.escalated, "arms": self.arms,
                "timings_ms": {k: round(v * 1000, 2) for k, v in self.timings.items()}, "notes": self.notes,
                "hits": [h.as_dict() for h in self.hits],
                **({"messages": [m.as_dict() for m in self.messages]} if self.messages else {})}


def _fts_quote(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


def fts_expression(words: Iterable[str], *, prefixes: bool = True) -> str:
    parts: list[str] = []
    for word in dict.fromkeys(words):
        if not word:
            continue
        parts.append(_fts_quote(word))
        s = stem(word)
        if prefixes and len(s) >= 4:
            # The stem as a prefix also when it is the word itself: "session" must find "sessions" and
            # "work" "worker", not only the exact form.
            parts.append(_fts_quote(s) + "*")
    return " OR ".join(parts)


class Retriever:
    """Searches one read snapshot. Callers give each concurrent request its own retriever.

    Models come from one :class:`lavett.models.Models` (``models=``), so the automatic hook path, the API, MCP
    and the comparison harness use the same optional embedder and reranker under the same rules. Each model
    loads only when a search needs it. ``embedder``/``reranker`` may still be passed directly (a model, None,
    or a zero-argument factory).
    """

    def __init__(self, store: Store, *, embedder=None, reranker=None, models=None):
        self.store = store
        self.conn: sqlite3.Connection = store.conn
        self.models = models
        self._embedder = embedder
        self._reranker = reranker
        self._eligible = self._eligibility(set(), None, None, None, None)
        self._dense_sims: dict[int, float] = {}
        self._query_vector = None
        self._query_vector_text = ""
        self._weights_for = None
        self._weights: dict[str, float] = {}
        self._selective: set[str] = set()
        self._unknown: set[str] = set()
        self.trigram = True  # the character-trigram route (``recall.trigram``), where the store has its index

    @property
    def embedder(self):
        if self._embedder is None and self.models is not None and self.models.available("embedder"):
            self._embedder = self.models.get("embedder")
        if callable(self._embedder) and not hasattr(self._embedder, "embed"):
            try:
                self._embedder = self._embedder()
            except Exception:
                self._embedder = None
        return self._embedder

    def _has_vectors(self) -> bool:
        return self.conn.execute("SELECT 1 FROM vectors LIMIT 1").fetchone() is not None

    @property
    def has_dense(self) -> bool:
        """Dense recall is possible: an embedder can be had and the store has vectors (nothing is loaded here)."""
        if self._embedder is not None:
            return hasattr(self._embedder, "embed") or callable(self._embedder) and self._has_vectors()
        return self.models is not None and self.models.available("embedder") and self._has_vectors()

    @property
    def reranker(self):
        """The cross-encoder when installed, else stored-vector similarity when an embedder is, else None."""
        if self._reranker is None and self.models is not None:
            mode = self.models.rerank_mode()
            if mode == "cross-encoder":
                from lavett.models import CrossEncoderReranker

                model = self.models.get("reranker")
                self._reranker = CrossEncoderReranker(model) if model is not None else False
            elif mode == "embedding" and self.has_dense:
                from lavett.models import Reranker

                model = self.embedder
                self._reranker = Reranker(model, conn=self.conn) if model is not None else False
            else:
                self._reranker = False
        return self._reranker or None

    @reranker.setter
    def reranker(self, value) -> None:
        self._reranker = value

    @property
    def rerank_available(self) -> bool:
        if self._reranker is not None:
            return bool(self._reranker)
        if self.models is None:
            return False
        mode = self.models.rerank_mode()
        return mode == "cross-encoder" or (mode == "embedding" and self.has_dense)

    def query_vector(self, text: str):
        """The query's embedding, computed once per search and shared by the dense arm and the reranker."""
        if self._query_vector is None or self._query_vector_text != text:
            model = self.embedder
            if model is None:
                return None
            self._query_vector = model.embed([text])[0]
            self._query_vector_text = text
        return self._query_vector

    # ------------------------------------------------------------------ arms
    @staticmethod
    def _eligibility(exclude, exclude_session_since, roles, since, until):
        where = ["e.blob=c.blob", "e.state='live'",
                 "NOT EXISTS (SELECT 1 FROM retracted_spans r WHERE r.event=e.id AND r.start < c.end AND c.start < r.end)"]
        params: list[Any] = []
        if exclude:
            where.append(f"e.key NOT IN ({','.join('?' * len(exclude))})")
            params.extend(sorted(exclude))
        if exclude_session_since:
            # (session, in view since[, context epoch start]): nothing of the conversation's latest messages, and
            # of its earlier part since the context was last reset only what the person said (hook._own_conversation).
            session, in_view = exclude_session_since[:2]
            epoch = exclude_session_since[2] if len(exclude_session_since) > 2 else in_view
            where.append("NOT (e.session=? AND (e.ts >= ? OR (e.ts >= ? AND e.role NOT IN ('user','note'))))")
            params.extend((session, in_view, epoch))
            if len(exclude_session_since) > 3:
                where[-1] = "(e.host!=? OR " + where[-1] + ")"
                params.insert(len(params) - 3, exclude_session_since[3])
        if roles is not None:
            where.append(f"e.role IN ({','.join('?' * len(roles))})")
            params.extend(sorted(roles))
        if since is not None:
            where.append("e.ts >= ?")
            params.append(since)
        if until is not None:
            where.append("e.ts < ?")
            params.append(until)
        return " AND ".join(where), params

    def _eligible_chunks(self):
        predicate, params = self._eligible
        return f"EXISTS (SELECT 1 FROM events e WHERE {predicate})", params

    def _arm_fts(self, expression: str, limit: int = ARM_CAP) -> list[int]:
        if not expression:
            return []
        condition, args = self._eligible_chunks()
        rows = self.conn.execute(
            "SELECT c.id FROM chunks_fts JOIN chunks c ON c.id=chunks_fts.rowid WHERE chunks_fts MATCH ? "
            f"AND {condition} ORDER BY bm25(chunks_fts), c.blob, c.ord LIMIT ?", (expression, *args, limit)).fetchall()
        return [r[0] for r in rows]

    def _arm_phrase(self, q: Query) -> list[int]:
        out: list[int] = []
        for phrase in q.phrases[:6]:
            parts = [p for p in re.split(r"[^\w]+", phrase) if p]
            if not parts:
                continue
            expression = _fts_quote(" ".join(parts))
            for chunk_id in self._arm_fts(expression, limit=20):
                if chunk_id not in out:
                    out.append(chunk_id)
        return out

    def _literal_candidates(self, literal: str, limit: int = 200) -> list[int]:
        """Eligible chunks that may hold the literal: its indexed word forms as a phrase, else (a literal of no
        indexed word: an emoji, a sign) a bounded scan for the exact characters."""
        condition, args = self._eligible_chunks()
        parts = [p for p in re.split(r"[^\w]+", literal) if p]
        found: list[int] = []
        if parts:
            try:
                found = [r[0] for r in self.conn.execute(
                    "SELECT c.id FROM chunks_fts JOIN chunks c ON c.id=chunks_fts.rowid WHERE chunks_fts MATCH ? "
                    f"AND {condition} ORDER BY bm25(chunks_fts), c.blob, c.ord LIMIT ?",
                    (_fts_quote(" ".join(parts)), *args, limit))]
            except sqlite3.OperationalError:
                found = []
        if not found:
            found = [r[0] for r in self.conn.execute(
                f"SELECT c.id FROM chunks c WHERE instr(c.text, ?) > 0 AND {condition} ORDER BY c.blob, c.ord LIMIT ?",
                (literal, *args, limit))]
        return found

    def _arm_literal(self, q: Query) -> list[int]:
        """Chunks holding a literal the request names, the exact ones only, best match first (``_exactness``)."""
        scored: dict[int, tuple[int, int]] = {}
        for order, literal in enumerate(q.literals[:4]):
            for chunk_id in self._literal_candidates(literal):
                row = self.conn.execute("SELECT text FROM chunks WHERE id=?", (chunk_id,)).fetchone()
                if row is None:
                    continue  # (erased since it was found: each read is its own snapshot)
                exact = _exactness(literal, row[0])
                if exact and (-exact, order) < scored.get(chunk_id, (0, 99)):
                    scored[chunk_id] = (-exact, order)
        return sorted(scored, key=lambda c: (*scored[c], c))[:ARM_CAP]

    def _arm_path(self, q: Query) -> list[int]:
        """The stored versions of a file the request names by path, the latest first (a path is matched as given,
        or as the end of a stored path; never through the words of the file's text)."""
        out: list[int] = []
        predicate, args = self._eligible
        for literal in q.literals[:4]:
            if not _PATHLIKE.search(literal):
                continue
            path = literal.replace("\\", "/").lstrip("./") if not literal.startswith("/") else literal
            tail = "%/" + path.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            for row in self.conn.execute(
                    f"SELECT c.id, max(e.ts) AS t, max(e.path=?) AS same FROM chunks c JOIN events e ON e.blob=c.blob "
                    f"WHERE {predicate} AND e.role IN ('file','tool') AND (e.path=? OR e.path LIKE ? ESCAPE '\\') "
                    "GROUP BY c.id ORDER BY same DESC, t DESC, c.ord LIMIT ?", (path, *args, path, tail, ARM_CAP)):
                if row[0] not in out:
                    out.append(row[0])
        return out[:ARM_CAP]

    def _arm_definition(self, q: Query, literal_chunks: list[int]) -> list[int]:
        """Of the chunks naming an identifier, those of a Python source that defines it (parsed, never run): a
        definition, not a caller, a comment or an import."""
        import unicodedata

        wanted = {unicodedata.normalize("NFKC", x) for x in q.literals if x.isidentifier()}
        if not wanted:
            return []
        out: list[int] = []
        seen: dict[str, frozenset[str]] = {}
        parsed = 0  # (bounded work on the prompt path: at most 2 MB of source parsed per request)
        for chunk_id in literal_chunks[:40]:
            row = self.conn.execute("SELECT blob FROM chunks WHERE id=?", (chunk_id,)).fetchone()
            if row is None:
                continue  # (erased since it was found)
            blob = row[0]
            if blob not in seen:
                text = self.store.blob_text(blob) or ""
                parsed += len(text)
                if parsed > 2_000_000:
                    break
                seen[blob] = python_definitions(text)
            if seen[blob] & wanted:
                out.append(chunk_id)
        return out

    def _arm_entity(self, q: Query) -> tuple[list[int], list[str]]:
        names = sorted(q.entities)
        for t in q.terms:
            if len(t) >= 3:
                names.append(t)
        names = list(dict.fromkeys(names))[:16]
        if not names:
            return [], []
        marks = ",".join("?" * len(names))
        entity_ids = [r[0] for r in self.conn.execute(
            f"SELECT DISTINCT entity FROM aliases WHERE alias IN ({marks})", names)]
        if not entity_ids:
            return [], []
        emarks = ",".join("?" * len(entity_ids))
        expansions = [r[0] for r in self.conn.execute(
            f"SELECT DISTINCT alias FROM aliases WHERE entity IN ({emarks}) AND alias NOT IN ({marks}) ORDER BY alias LIMIT 12",
            (*entity_ids, *names))]
        condition, args = self._eligible_chunks()
        rows = self.conn.execute(
            f"SELECT m.chunk, count(*) AS n FROM mentions m JOIN chunks c ON c.id=m.chunk WHERE m.entity IN ({emarks}) AND {condition} GROUP BY m.chunk "
            f"ORDER BY n DESC, c.blob, c.ord LIMIT ?", (*entity_ids, *args, ARM_CAP)).fetchall()
        return [r[0] for r in rows], expansions

    def _eligible_item(self):
        predicate, args = self._eligible
        return ("EXISTS (SELECT 1 FROM chunks c WHERE c.blob=e.blob AND c.start<=i.start AND i.start<c.end AND "
                + predicate + ")"), args

    def _arm_state(self, q: Query) -> list[int]:
        stems = sorted(q.stems)
        if not stems:
            return []
        marks = ",".join("?" * len(stems))
        condition, args = self._eligible_item()
        rows = self.conn.execute(
            f"SELECT i.event, i.start, count(*) AS n, max(i.status IN ('current','open','accepted')) AS live "
            f"FROM item_terms t JOIN items i ON i.id=t.item JOIN events e ON i.event=e.id WHERE t.term IN ({marks}) AND {condition} GROUP BY i.id "
            f"ORDER BY n DESC, live DESC, i.ts DESC, e.key, i.start LIMIT ?", (*stems, *args, ARM_CAP * 2)).fetchall()
        out: list[int] = []
        for row in rows:
            chunk = self._chunk_for(row["event"], row["start"])
            if chunk is not None and chunk not in out:
                out.append(chunk)
        return out[:ARM_CAP]

    def _arm_intent(self, q: Query) -> list[int]:
        """State the question asks about directly ("what is still open?", "what did we rule out?").

        Items that share the request's selective subject words come first, then those sharing other words,
        then the newest; an item of the right kind about something else ranks low in fusion (see ``_fuse``).
        """
        out: list[int] = []
        stems = {s for s in q.stems if len(s) > 2}
        topic = self.selective_topic(q)
        for name, _, kinds, statuses in INTENTS:
            if name not in q.intents:
                continue
            from lavett.state import newest

            condition, args = self._eligible_item()
            rows = newest(self.conn, kinds, statuses, where=f" AND i.authority IN ('user','user-reply') AND {condition}", params=args, limit=200,
                          select="i.id, i.ts, i.event, i.start, i.terms")
            scored = sorted(rows, key=lambda r: (-len(set(r["terms"].split()) & topic),
                                                 -len(set(r["terms"].split()) & stems)))
            for row in scored:
                chunk = self._chunk_for(row["event"], row["start"])
                if chunk is not None and chunk not in out:
                    out.append(chunk)
        return out[:ARM_CAP]

    # ------------------------------------------------------------------ relevance
    def topic_weights(self, q: Query) -> dict[str, float]:
        """Smoothed IDF weight of each subject stem in this store: a word in most passages says little about
        which one is meant, but still something (it may be what the whole project is about)."""
        if self._weights_for == q.text:
            return self._weights
        weights: dict[str, float] = {}
        selective: set[str] = set()
        unknown: set[str] = set()
        if q.topic:
            total = int(self.conn.execute("SELECT count(*) FROM chunks").fetchone()[0] or 0)
            for s, word in sorted(q.topic.items()):
                expression = fts_expression([word])
                try:
                    df = int(self.conn.execute(
                        "SELECT count(*) FROM (SELECT 1 FROM chunks_fts WHERE chunks_fts MATCH ? LIMIT 5000)",
                        (expression,)).fetchone()[0])
                except sqlite3.OperationalError:
                    df = 0
                weights[s] = math.log(1 + total / (df + 0.5))
                if df == 0:
                    unknown.add(s)
                elif total < 4 or df <= total / 2:
                    selective.add(s)
        self._weights_for, self._weights = q.text, weights
        self._selective, self._unknown = selective, unknown
        return weights

    def unknown_topic(self, q: Query) -> set[str]:
        """The request's subject stems never stored here (a word memory has never seen)."""
        self.topic_weights(q)
        return self._unknown

    def name_only(self, q: Query, text: str) -> bool:
        """Detect a name match that lacks evidence about the requested subject."""
        unknown = self.unknown_topic(q)
        if not unknown:
            return False
        shared = set(q.topic) & term_set(text)
        names = query_names(q.text)
        return bool(shared) and shared <= names

    def selective_topic(self, q: Query) -> set[str]:
        """The subject stems that pick out some stored passages rather than most (a speaker label or the
        project's own name in every line selects nothing; a word never stored selects nothing either). Empty
        means the request's intent or date alone selects lexically."""
        self.topic_weights(q)
        return self._selective

    def known_share(self, q: Query, text: str) -> float:
        """The IDF-weighted share of the request's *stored* subject words a passage contains, a word counting
        when the passage has it or one of its listed synonyms (what the relevance gate weighs: words never
        stored say nothing about which passage is meant)."""
        weights = {s: w for s, w in self.topic_weights(q).items() if s not in self._unknown}
        if not weights:
            return 0.0
        found = term_set(text)
        hit = 0.0
        for s, w in weights.items():
            forms = {s} | {stem(x) for x in SYNONYMS.get(q.topic.get(s, s), [])}
            if forms & found:
                hit += w
        return hit / sum(weights.values())

    def topical(self, q: Query, text: str) -> float:
        """The IDF-weighted share of the request's subject words a passage contains (1.0 without a subject)."""
        weights = self.topic_weights(q)
        if not weights:
            return 1.0
        found = term_set(text)
        total = sum(weights.values()) or 1.0
        return sum(w for s, w in weights.items() if s in found) / total

    def _relevance(self, q: Query, hits: list[Hit]) -> None:
        for hit in hits:
            hit.topical = self.topical(q, hit.text)
            if hit.sim is None and hit.chunk in self._dense_sims:
                hit.sim = self._dense_sims[hit.chunk]

    def _fill_sims(self, q: Query, hits: list[Hit]) -> None:
        """Embedding similarity for the final hits from stored vectors (one query; no passage is embedded)."""
        if self._query_vector is None or self._query_vector_text != q.text or not hits:
            return
        missing = [h.chunk for h in hits if h.sim is None]
        if not missing:
            return
        try:
            import numpy as np

            from lavett.models import stored_vectors

            model = self.embedder
            vectors = stored_vectors(self.conn, model.name, missing) if model is not None else {}
            for hit in hits:
                if hit.sim is None and hit.chunk in vectors:
                    hit.sim = float(np.dot(vectors[hit.chunk], self._query_vector))
        except Exception:  # an optional model must never break recall
            return

    def _chunk_for(self, event_id: int, offset: int) -> int | None:
        row = self.conn.execute("SELECT c.id FROM events e JOIN chunks c ON c.blob=e.blob WHERE e.id=? AND "
                                "c.start <= ? AND c.end > ? LIMIT 1", (event_id, offset, offset)).fetchone()
        if row is None:
            row = self.conn.execute("SELECT c.id FROM events e JOIN chunks c ON c.blob=e.blob WHERE e.id=? "
                                    "ORDER BY c.ord LIMIT 1", (event_id,)).fetchone()
        return int(row[0]) if row else None

    def _arm_time(self, q: Query) -> list[int]:
        if not q.ranges:
            return []
        out: list[int] = []
        condition, args = self._eligible
        for rng in q.ranges[:3]:
            rows = self.conn.execute(
                "SELECT c.id FROM events e JOIN chunks c ON c.blob=e.blob WHERE e.state='live' AND e.ts >= ? AND e.ts < ? "
                f"AND e.role IN ('user','note','assistant','file') AND {condition} ORDER BY e.ts DESC, e.key DESC,c.ord LIMIT ?",
                (rng.start, rng.end, *args, ARM_CAP)).fetchall()
            out.extend(r[0] for r in rows if r[0] not in out)
        return out[:ARM_CAP]

    def _arm_recent(self, limit: int = 12) -> list[int]:
        condition, args = self._eligible
        rows = self.conn.execute(
            "SELECT c.id FROM events e JOIN chunks c ON c.blob=e.blob WHERE e.state='live' AND e.role IN ('user','note') "
            f"AND e.kind IN ('prompt','note','user_reply') AND {condition} ORDER BY e.ts DESC, e.key DESC,c.ord LIMIT ?", (*args, limit)).fetchall()
        return [r[0] for r in rows]

    def _arm_dense(self, text: str, limit: int = ARM_CAP) -> list[int]:
        if not self.has_dense or self.embedder is None:
            return []
        try:
            from lavett.models import dense_search

            scored = dense_search(self.conn, self.embedder, text, limit=limit, with_scores=True,
                                  query_vector=self.query_vector(text), eligibility=self._eligible_chunks())
        except Exception:  # an optional model must never break recall
            return []
        self._dense_sims.update(dict(scored))
        return [chunk for chunk, _ in scored]

    # ------------------------------------------------------------------ whole messages
    def _stem_index(self) -> bool:
        row = self.conn.execute("SELECT value FROM meta WHERE key='stem_index'").fetchone()
        return bool(row and row[0] == "1")

    def _trigram_index(self) -> bool:
        row = self.conn.execute("SELECT value FROM meta WHERE key='trigram_index'").fetchone()
        return bool(self.trigram and row and row[0] == "1")

    def _arm_trigram(self, text: str, limit: int = ARM_CAP) -> list[int]:
        expression = trigram_expression(text)
        if not expression or not self._trigram_index():
            return []
        condition, args = self._eligible_chunks()
        try:
            rows = self.conn.execute(
                "SELECT c.id, c.text FROM chunks_tri JOIN chunks c ON c.id=chunks_tri.rowid WHERE chunks_tri MATCH ? "
                f"AND {condition} ORDER BY bm25(chunks_tri), c.blob, c.ord LIMIT ?", (expression, *args, limit)).fetchall()
        except sqlite3.OperationalError:
            return []
        # (only passages that hold most of the asked words' trigrams: scattered letters are no match)
        return [r[0] for r in rows if trigram_share(text, r[1]) >= TRIGRAM_SHARE]

    def _message_for(self, chunk_id: int, predicate: str, params: list[Any], latest: bool,
                     cache: dict[str, Message | None]) -> Message | None:
        """The eligible occurrence that stands for a chunk's message (``OCCURRENCE_ORDER``), or None."""
        chunk = self.conn.execute("SELECT id, blob FROM chunks WHERE id=?", (chunk_id,)).fetchone()
        if chunk is None:
            return None
        if chunk["blob"] in cache:
            return cache[chunk["blob"]]
        order = "DESC" if latest else "ASC"
        row = self.conn.execute(
            "SELECT e.id, e.key, e.role, e.kind, e.origin, e.host, e.ts, e.session, e.path, e.blob, count(*) OVER () "
            f"AS occurrences FROM events e JOIN chunks c ON c.id=? WHERE {predicate} ORDER BY {OCCURRENCE_ORDER}, "
            f"e.ts {order}, e.key {order} LIMIT 1", (chunk_id, *params)).fetchone()
        found = None if row is None else Message(
            event=row["id"], key=row["key"], role=row["role"], kind=row["kind"], origin=row["origin"], host=row["host"],
            ts=row["ts"], session=row["session"], path=row["path"], blob=row["blob"], chunk=chunk_id,
            occurrences=row["occurrences"])
        cache[chunk["blob"]] = found
        return found

    def messages(self, text: str, *, limit: int = MESSAGE_HEAD, effort: str = "auto", exclude_keys: Iterable[str] = (),
                 exclude_session_since: tuple | None = None, roles: Iterable[str] | None = None,
                 since: float | None = None, until: float | None = None, reference: float | None = None,
                 hits: Iterable[Hit] = (), use_dense: bool | None = None) -> list[Message]:
        """Whole messages for a request, best first: Porter BM25 over the eligible messages, the embedder's nearest
        messages when vectors exist (``effort`` auto or full; never ``cheap``), and the fused passage hits of
        ``search`` (which carry the name, state, intent and date routes), fused by reciprocal rank. Every eligibility
        rule (role, time, withdrawal, conversation in view, exclusions) applies inside SQL before any limit, so
        excluded messages never use up a route's allowance. Uses the persistent indexes only: nothing is rebuilt per
        request. A cross-encoder reorders the head only when the person opted in to it (``rerank: cross-encoder``):
        the first eight under ``effort="auto"``, the whole head under ``full``."""
        started = time.perf_counter()
        q = Query.parse(text, reference=reference)
        predicate, params = self._eligibility(set(exclude_keys), exclude_session_since,
                                              set(roles) if roles is not None else None, since, until)
        eligible = f"EXISTS (SELECT 1 FROM events e WHERE {predicate})"
        latest = q.order != "earliest"
        routes: dict[str, list[int]] = {}
        words = list(dict.fromkeys(terms(text)))
        if words:
            if self._stem_index():
                table, expression = "chunks_stem", " OR ".join(_fts_quote(w) for w in words)
            else:  # (a store not yet upgraded by a writer: the exact-form index with stems as prefixes)
                table, expression = "chunks_fts", fts_expression(words)
            try:
                routes["lexical"] = [r[0] for r in self.conn.execute(
                    f"SELECT c.id FROM {table} JOIN chunks c ON c.id={table}.rowid WHERE {table} MATCH ? AND {eligible} "
                    f"ORDER BY bm25({table}), c.blob, c.ord LIMIT ?", (expression, *params, MESSAGE_ROUTE * 3))]
            except sqlite3.OperationalError:
                routes["lexical"] = []
        if words and self._trigram_index():
            saved = self._eligible
            self._eligible = (predicate, params)
            try:
                routes["trigram"] = self._arm_trigram(text, limit=MESSAGE_ROUTE * 3)
            finally:
                self._eligible = saved
        sims: dict[int, float] = {}
        if effort in ("auto", "full") and use_dense is not False and words and self.has_dense and \
                self.embedder is not None:
            try:
                from lavett.models import dense_search

                scored = dense_search(self.conn, self.embedder, text, limit=MESSAGE_ROUTE * 3, with_scores=True,
                                      query_vector=self.query_vector(text), eligibility=(eligible, params))
                sims = dict(scored)
                routes["dense"] = [chunk for chunk, _ in scored]
            except Exception:  # an optional model must never break recall
                pass
        hit_list = list(hits)
        if hit_list:
            routes["hits"] = [h.chunk for h in hit_list]
            exact = [h.chunk for h in hit_list if {"path", "definition", "literal"} & set(h.arms)]
            if exact:  # (verified exact matches lead: the named file, the definition, the literal)
                routes["exact"] = exact
        cache: dict[str, Message | None] = {}
        found: dict[int, Message] = {}
        for route, chunk_ids in routes.items():
            rank = 0
            for chunk_id in chunk_ids:
                message = self._message_for(chunk_id, predicate, params, latest, cache)
                if message is None or route in message.ranks:
                    continue
                rank += 1
                message = found.setdefault(message.event, message)
                message.ranks[route] = rank
                if route == "dense" and chunk_id in sims:
                    message.sim = max(message.sim or -1.0, sims[chunk_id])
                if rank >= MESSAGE_ROUTE:
                    break
        counterpart = bool(COUNTERPART.search(text))
        for message in found.values():
            weight = 1.0 if message.role in ("user", "note") or counterpart and message.role == "assistant" or \
                q.tool_focus and message.role == "tool" else ROLE_PRIOR.get(message.role, 0.5)
            message.score = weight * sum(MESSAGE_ROUTE_WEIGHTS.get(route, 0.5) / (MESSAGE_OFFSET + rank)
                                         for route, rank in message.ranks.items())
        ordered = sorted(found.values(), key=lambda m: (-m.score, m.key))
        if len(ordered) > 2 and effort != "cheap" and self.models is not None and \
                self.models.rerank_mode() == "cross-encoder":
            head = ordered[: (len(ordered) if effort == "full" else 8)][:limit]
            try:
                model = self.models.get("reranker")
                if model is not None:
                    texts = [self.store.blob_text(m.blob) or "" for m in head]
                    probs = model.score(text, texts)
                    by_model = {id(m): r for r, (_, m) in enumerate(sorted(zip(probs, head), key=lambda x: (-x[0], x[1].key)), 1)}
                    for r, m in enumerate(head, 1):  # blend the two ranks (offset 10), so one model score cannot sink a match
                        m.ranks["rerank"] = by_model[id(m)]
                        m.score = 1 / (MESSAGE_OFFSET + r) + 1 / (MESSAGE_OFFSET + by_model[id(m)])
                    ordered = sorted(head, key=lambda m: (-m.score, m.key)) + ordered[len(head):]
            except Exception:  # an optional model must never break recall
                pass
        self.message_seconds = time.perf_counter() - started
        return ordered[:limit]

    # ------------------------------------------------------------------ search
    def search(self, text: str, *, limit: int = 8, effort: str = "auto", exclude_keys: Iterable[str] = (),
               exclude_session_since: tuple[str, float] | None = None, roles: Iterable[str] | None = None,
               since: float | None = None, until: float | None = None, reference: float | None = None,
               diversify: bool = True, use_state: bool = True, use_entities: bool = True,
               use_dense: bool | None = None) -> Result:
        started = time.perf_counter()
        timings: dict[str, float] = {}
        self._dense_sims = {}
        exclude_keys, roles = set(exclude_keys), set(roles) if roles is not None else None
        self._eligible = self._eligibility(exclude_keys, exclude_session_since, roles, since, until)
        self._weights_for = self._newest_ts = None
        q = Query.parse(text, reference=reference)
        if self.models is not None:
            self.models.timings.clear()
        arms: dict[str, list[int]] = {}

        def run(name: str, fn):
            t0 = time.perf_counter()
            value = fn()
            timings[name] = time.perf_counter() - t0
            if value:
                arms[name] = value

        expansion_terms: list[str] = []
        run("fts", lambda: self._arm_fts(fts_expression(q.terms)))
        run("phrase", lambda: self._arm_phrase(q))
        if use_entities:
            def entity():
                chunks, expansions = self._arm_entity(q)
                expansion_terms.extend(expansions)
                return chunks
            run("entity", entity)
        if use_state:
            run("state", lambda: self._arm_state(q))
            if q.intents:
                run("intent", lambda: self._arm_intent(q))
        run("time", lambda: self._arm_time(q))
        if q.topic:
            run("trigram", lambda: self._arm_trigram(text))
        if q.literals:
            run("literal", lambda: self._arm_literal(q))
            run("path", lambda: self._arm_path(q))
            if q.defines:
                run("definition", lambda: self._arm_definition(q, arms.get("literal", [])))
        if q.vague:
            run("recent", self._arm_recent)
        if expansion_terms:
            run("alias", lambda: self._arm_fts(fts_expression(
                [w for e in expansion_terms for w in terms(e)], prefixes=False), limit=20))
            if "alias" in arms:
                arms["entity"] = list(dict.fromkeys(arms.get("entity", []) + arms.pop("alias")))
        dense_allowed = use_dense if use_dense is not None else (effort == "full")
        if dense_allowed:
            run("dense", lambda: self._arm_dense(text))
        exclude = set(exclude_keys)
        hits = self._fuse(arms, q, exclude=exclude, exclude_session_since=exclude_session_since,
                          roles=set(roles) if roles else None, since=since, until=until)
        self._relevance(q, hits[:10])
        coverage = self._coverage(q, hits[:5], self._dense_sims)
        best_line = max((h.topical for h in hits[:10]), default=0.0)
        escalated: list[str] = []
        if effort in ("auto", "full") and (coverage < 0.75 or not hits) and q.terms:
            relaxed = {s for t in q.terms for s in SYNONYMS.get(t, [])} | {stem(t) for t in q.terms}
            relaxed -= set(q.terms)
            if relaxed:
                run("relaxed", lambda: self._arm_fts(fts_expression(sorted(relaxed)), limit=30))
                escalated.append("relaxed")
        # The model costs a load on the prompt path: ask it when lexical recall is weak (a paraphrase, an unknown
        # word), not when one passage already carries most of the request's subject.
        # No passage carrying most of the subject (often words never stored: perhaps a paraphrase, which only
        # the embedder can tell) also asks the model, even when the request's intent selected items lexically.
        weak = coverage < DENSE_BELOW or not hits or (bool(q.topic) and best_line < DENSE_BEST_LINE)
        if effort in ("auto", "full") and q.terms and use_dense is not False and self.has_dense and \
                "dense" not in arms and (effort == "full" or weak):
            run("dense", lambda: self._arm_dense(text))
            escalated.append("dense")
        if effort in ("auto", "full") and (coverage < 0.75 or not hits) and q.terms:
            parts = split_question(text)
            if len(parts) > 1:
                sub: list[int] = []
                for part in parts[:4]:
                    for chunk in self._arm_fts(fts_expression(terms(part)), limit=15):
                        if chunk not in sub:
                            sub.append(chunk)
                if sub:
                    arms["subq"] = sub
                    escalated.append("subquestions")
        if escalated:
            hits = self._fuse(arms, q, exclude=exclude, exclude_session_since=exclude_session_since,
                              roles=set(roles) if roles else None, since=since, until=until)
            self._relevance(q, hits[:10])
            coverage = self._coverage(q, hits[:5], self._dense_sims)
        if effort != "cheap" and len(hits) > 2 and self.rerank_available and (
                effort == "full" or "dense" in arms or _ambiguous(hits, coverage, q)):
            t0 = time.perf_counter()
            reranker = self.reranker
            if reranker is not None:
                try:
                    kind = getattr(reranker, "kind", "")
                    vector = self.query_vector(text) if kind == "embedding" else None
                    hits = reranker.rerank(text, hits, query_vector=vector) if kind == "embedding" else \
                        reranker.rerank(text, hits)
                    escalated.append(f"rerank:{kind or 'custom'}")
                except Exception:  # an optional model must never break recall
                    pass
            timings["rerank"] = time.perf_counter() - t0
        if diversify:
            exact = [h for h in hits if EXACT_ARMS & set(h.arms)][:limit]
            hits = exact + mmr([h for h in hits if h not in exact], limit=limit - len(exact))
        else:
            hits = hits[:limit]
        hits = exact_first(hits)
        self._relevance(q, hits)
        self._fill_sims(q, hits)
        if self.models is not None:
            timings.update(self.models.timings)  # model loading, when this search paid for it
        timings["total"] = time.perf_counter() - started
        notes = []
        if not hits:
            notes.append("no stored evidence matched")
        elif coverage < 0.5:
            notes.append("weak match: some query terms have no stored evidence")
        sims = [h.sim for h in hits if h.sim is not None]
        return Result(q, hits, coverage, effort, {k: len(v) for k, v in arms.items()}, timings, escalated, notes,
                      best_line=max((h.topical for h in hits), default=0.0), best_sim=max(sims) if sims else None)

    def _fuse(self, arms: dict[str, list[int]], q: Query, *, exclude: set[str],
              exclude_session_since: tuple[str, float] | None, roles: set[str] | None,
              since: float | None, until: float | None) -> list[Hit]:
        scores: dict[int, float] = {}
        ranks: dict[int, dict[str, int]] = {}
        for arm, chunk_ids in arms.items():
            weight = ARM_WEIGHTS.get(arm, 0.6)
            for rank, chunk_id in enumerate(chunk_ids[:ARM_CAP], 1):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (RRF_K + rank)
                ranks.setdefault(chunk_id, {})[arm] = rank
        if not scores:
            return []
        candidates = sorted(scores, key=lambda c: -scores[c])[:160]
        hits: list[Hit] = []
        latest = q.order != "earliest"
        selective = self.selective_topic(q)
        for chunk_id in candidates:
            hit = self._materialize(chunk_id, exclude=exclude, exclude_session_since=exclude_session_since,
                                    roles=roles, since=since, until=until, latest=latest)
            if hit is None:
                continue
            prior = ROLE_PRIOR.get(hit.role, 0.5)
            if hit.role == "tool" and q.tool_focus:
                prior = 1.0
            score = scores[chunk_id] * prior
            if hit.statuses and all(s in ("superseded", "rejected") for s in hit.statuses):
                score *= 0.75
            if hit.statuses and all(s == "asked" for s in hit.statuses):
                score *= 0.45  # an earlier question is not evidence for its own answer
            if hit.statuses and any(s in ("current", "accepted") for s in hit.statuses):
                score *= 1.1
            if q.order == "latest":
                score *= 1.0 + 0.15 * _recency(hit.ts, self._newest())
            elif q.order == "earliest":
                score *= 1.0 + 0.15 * (1.0 - _recency(hit.ts, self._newest()))
            if set(ranks[chunk_id]) <= {"intent", "recent"} and selective and not term_set(hit.text) & selective:
                score *= 0.5  # the right kind of item, about something other than what the request names
            hit.score = score
            hit.arms = ranks[chunk_id]
            hits.append(hit)
        hits.sort(key=lambda h: (-h.score, h.key, h.start))
        # Interleave guarantee: the best hit of each arm stays in the first ranks.
        top_by_arm = {}
        for hit in hits:
            for arm, rank in hit.arms.items():
                if rank == 1 and arm not in top_by_arm:
                    top_by_arm[arm] = hit
        guaranteed = list(dict.fromkeys(top_by_arm.values()))
        rest = [h for h in hits if h not in guaranteed]
        merged = sorted(guaranteed, key=lambda h: -h.score) + rest
        return exact_first(merged)

    _newest_ts: float | None = None

    def _newest(self) -> float:
        if self._newest_ts is None:
            row = self.conn.execute("SELECT max(ts) FROM events").fetchone()
            self._newest_ts = float(row[0] or 0)
        return self._newest_ts

    def _materialize(self, chunk_id: int, *, exclude: set[str], exclude_session_since, roles, since, until,
                     latest: bool) -> Hit | None:
        chunk = self.conn.execute("SELECT * FROM chunks WHERE id=?", (chunk_id,)).fetchone()
        if chunk is None:
            return None
        # One statement for all occurrences of this content (a repeated prompt or output can have thousands): the
        # filters and the retraction check run inside SQLite instead of one query per occurrence.
        predicate, params = self._eligible
        order = "DESC" if latest else "ASC"
        chosen = self.conn.execute(
            "SELECT e.id, e.key, e.role, e.kind, e.origin, e.ts, e.session, e.path, count(*) OVER () AS occurrences "
            f"FROM events e JOIN chunks c ON c.id=? WHERE {predicate} ORDER BY e.ts {order}, e.key {order} LIMIT 1",
            (chunk_id, *params)).fetchone()
        if chosen is None:
            return None
        from lavett.indexer import current_withheld
        statuses = [] if current_withheld(self.store) else [r[0] for r in self.conn.execute(
            "SELECT status FROM items WHERE event=? AND start >= ? AND start < ?",
            (chosen["id"], chunk["start"], chunk["end"]))]
        return Hit(chunk=chunk_id, blob=chunk["blob"], event=chosen["id"], key=chosen["key"], role=chosen["role"],
                   kind=chosen["kind"], origin=chosen["origin"], ts=chosen["ts"], session=chosen["session"],
                   path=chosen["path"], line_start=chunk["line_start"], line_end=chunk["line_end"],
                   start=chunk["start"], end=chunk["end"], text=chunk["text"], occurrences=chosen["occurrences"],
                   statuses=statuses)

    def _coverage(self, q: Query, hits: list[Hit], dense_sims: dict[int, float] | None = None) -> float:
        """How much of the request the top hits bear on: the share of its words they contain, or the embedding
        similarity of the best one (``semantic_coverage``), whichever is higher.

        A request with no selective subject of its own ("what is still open?", "what did we decide on
        2026-10-02?") is covered by the items its intent or date selects. One that names a subject is not
        covered by items of the right kind about something else, so the embedder may still be asked.
        """
        if not hits:
            return 0.0
        if not self.selective_topic(q) and (q.ranges and any("time" in h.arms for h in hits[:5]) or
                                            q.intents and any("intent" in h.arms for h in hits[:5])):
            return 1.0
        semantic = 0.0
        if dense_sims:
            semantic = semantic_coverage(max((dense_sims.get(h.chunk, 0.0) for h in hits[:5]), default=0.0))
        wanted = {s for s in q.stems if len(s) > 2}
        if not wanted:
            return 1.0
        found: set[str] = set()
        for hit in hits:
            found |= term_set(hit.text)
        return max(len(wanted & found) / len(wanted), semantic)


_NAME_WORD = re.compile(r"(?<![\w'’])([A-ZÅÄÖÉÜ][a-zåäöéüæøß]+)(?:['’]s)?\b")


def query_names(text: str) -> set[str]:
    """Stems of the capitalised names inside a request (not its first word): people, places, products."""
    out = set()
    for match in _NAME_WORD.finditer(text):
        if match.start() == len(text) - len(text.lstrip()):
            continue
        out.add(stem(fold(match.group(1))))
    return out


def semantic_coverage(sim: float) -> float:
    """Map cosine similarity from the pinned embedder to a bounded coverage score."""
    return max(0.0, min(1.0, (sim - SIM_FLOOR) / SIM_SPAN))


def exact_first(hits: list[Hit]) -> list[Hit]:
    """Verified exact matches lead, in their own order (a definition, then the named path, then the literal by
    exactness): a fused score of word matches, a reranker or diversification cannot push the exact thing the request
    names below a passage that only shares words with it. The rest keep their order."""
    exact = [h for h in hits if EXACT_ARMS & set(h.arms)]
    if not exact:
        return hits

    def order(h: Hit) -> tuple[int, int]:
        return min((EXACT_ORDER.index(arm), rank) for arm, rank in h.arms.items() if arm in EXACT_ARMS)

    return sorted(exact, key=order) + [h for h in hits if not EXACT_ARMS & set(h.arms)]


def _ambiguous(hits: list[Hit], coverage: float, q: Query) -> bool:
    """Is reranking likely to change the outcome? The top candidates nearly tie, or the request is long and
    specific (word overlap ranks such requests poorly). Weak coverage is the embedder's job, not this."""
    if len(hits) < 3:
        return False
    top, second = hits[0].score, hits[1].score
    close = top > 0 and second / top >= 0.85
    return close or len(q.terms) >= 8


def _recency(ts: float, newest: float, half_life_days: float = 30.0) -> float:
    if newest <= 0:
        return 0.0
    age_days = max(0.0, (newest - ts) / 86400.0)
    return math.exp(-age_days / half_life_days)


def mmr(hits: list[Hit], *, limit: int, lam: float = 0.75) -> list[Hit]:
    if limit <= 0:
        return []  # (exact hits may already fill the limit: nothing is left to diversify)
    if len(hits) <= 1:
        return hits[:limit]
    sets = {id(h): term_set(h.text) for h in hits[: limit * 4]}
    pool = hits[: limit * 4]
    top = max(h.score for h in pool) or 1.0
    chosen: list[Hit] = []
    while pool and len(chosen) < limit:
        best, best_value = None, -1e9
        for hit in pool:
            relevance = hit.score / top
            similarity = max((_jaccard(sets[id(hit)], sets[id(c)]) for c in chosen), default=0.0)
            value = lam * relevance - (1 - lam) * similarity
            if similarity > 0.92:
                value -= 1.0  # near-duplicate
            if value > best_value:
                best, best_value = hit, value
        chosen.append(best)
        pool.remove(best)
    return chosen


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def split_question(text: str) -> list[str]:
    """Sub-questions of a compound question ("what X ... and when Y ...?")."""
    parts = re.split(r"\?\s+|;\s+|\.\s+(?=[A-Z])|,?\s+and\s+(?=(?:what|when|where|which|who|how|why|did|does|is|are|"
                     r"should|can)\b)|,?\s+also\s+", text.strip(), flags=re.I)
    return [p.strip() for p in parts if len(terms(p)) >= 1]


def explain(result: Result) -> list[str]:
    lines = [f"query: {result.query.text!r} coverage={result.coverage:.2f} effort={result.effort}"
             + (f" escalated={','.join(result.escalated)}" if result.escalated else "")]
    for hit in result.hits:
        arms = ", ".join(f"{a}#{r}" for a, r in sorted(hit.arms.items(), key=lambda x: x[1]))
        lines.append(f"{hit.handle} {hit.role}/{hit.kind} score={hit.score:.4f} via {arms}"
                     + (f" status={','.join(sorted(set(hit.statuses)))}" if hit.statuses else ""))
    return lines


__all__ = ["Retriever", "Result", "Hit", "Message", "Query", "fts_expression", "literals", "python_definitions", "trigram_share", "mmr", "split_question", "explain",
           "alias_pairs", "fold"]
