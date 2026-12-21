"""Typed decisions over stored evidence: yes/no, choice, multi-label, score and number.

A batch of questions is answered from the store, each answer bound to exact source
sentences, or the question abstains with a reason. Three sources of judgement, in order:

1. **Deterministic**: arithmetic is calculated exactly ("17% of 230"); a person's
   decision in force that names an option or the proposition decides it (a rejected or
   ruled-out option counts against it); a stated number answers a number question.
2. **Evidence**: for questions no recorded decision settles (new semantic questions),
   the relevant sentences are retrieved and each is judged against the proposition or
   option: *supports*, *contradicts* or *does not settle*. With the optional local
   entailment model (``lavett models get nli``) that judgement is the model's
   probability; without it, a legible lexical rule (the proposition's distinctive terms
   in the sentence, and whether the sentence negates or rejects it) at lower confidence.
3. **Abstention**: no evidence (``unknown``), evidence on both sides (``contested``),
   two options equally supported (``tie``), only superseded evidence (``stale``) or
   evidence too weak to decide (``weak``).

Evidence is weighted by who said it (a person's message > a file > a tool's output >
an assistant's proposal; generated summaries never count) and only current evidence
can support an answer: superseded sentences are listed as history. Every evidence quote
is an exact substring of the cited source. Confidence is a model probability or a rule
score, labelled as such and uncalibrated until measured (``lavett bench run --families
decide`` reports reliability). A typed answer is a proposal for the reader, never a
source of truth: the verifier and the sources decide.

``ReuseCache`` (opt-in experiment) returns an earlier answer only when the same
question (or, with embeddings, a near-identical one) meets unchanged evidence: every
cited occurrence still live, every cited item still current, and no newer decision on
the same subject.
"""

from __future__ import annotations

import ast
import json
import math
import operator
from fractions import Fraction

from lavett import applicability, indexer
import re
import time
from dataclasses import dataclass, field
from typing import Any

from lavett.retrieval import Retriever
from lavett.state import NEGATION, distinctive, key_terms, strip_speaker
from lavett.store import Store, handle_for
from lavett.text import fold, sentences, terms

TYPES = ("yesno", "choice", "multi", "score", "number")
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos,
        ast.FloorDiv: operator.floordiv}
NUMBER = re.compile(r"(?<![\w.])(-?\d+(?:[.,]\d+)?)(\s*%|\s*(?:ms|s|sec|seconds|minutes|min|hours|h|days|d|weeks|gb|mb|kb|"
                    r"tokens|usd|\$|eur|sek|kr|items|times|retries|attempts|workers|threads|percent|points|stars|"
                    r"/\s*\d+))?", re.I)
RANGE = re.compile(r"\(?\b(-?\d+(?:\.\d+)?)\s*(?:-|–|to|\.\.)\s*(-?\d+(?:\.\d+)?)\)?|\bout of (\d+(?:\.\d+)?)\b", re.I)
WH = re.compile(r"^(?:which|what|who|whom|where|when|how many|how much|how)\b", re.I)
AUX = r"(?:do|does|did|is|are|was|were|should|shall|will|would|can|could|must|may|might|has|have|had)"
_SUBJECT_STOP = frozenset("still already now currently on in at for to from with by a an the ready done being "
                          "really actually ever also just not".split())
DETERMINERS = frozenset("the a an our my your their this that these those its his her".split())
AUTHORITY_WEIGHT = {"user": 1.0, "user-reply": 1.0, "note": 1.0, "file": 0.85, "tool": 0.7, "assistant": 0.5,
                    "host": 0.0, "generated": 0.0}
ROLE_AUTHORITY = {"user": "user", "note": "note", "file": "file", "tool": "tool", "assistant": "assistant",
                  "system": "host"}
DECIDING = frozenset({"decision", "correction", "accepted", "preference", "instruction", "constraint", "rejection"})
DECIDE = 0.55  # a side needs at least this much weighted support to win
LEAN = 0.35  # the other side must stay below this, or the answer is contested


@dataclass
class Question:
    id: str
    type: str
    text: str
    options: list[str]
    low: float | None = None
    high: float | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any], index: int) -> "Question":
        kind = str(value.get("type", "yesno")).lower()
        if kind not in TYPES:
            raise ValueError(f"unknown question type {kind!r}; use one of {', '.join(TYPES)}")
        options = [str(o) for o in value.get("options") or []]
        if kind in ("choice", "multi") and (not isinstance(value.get("options"), list) or len(set(options)) < 2
                                            or len(set(options)) != len(options) or any(not o.strip() for o in options)):
            raise ValueError("choice and multi questions need at least two options")
        text = str(value.get("question") or value.get("text") or "")
        if not text.strip():
            raise ValueError("a question needs its text")
        low, high = value.get("min"), value.get("max")
        if kind == "score" and (low is None or high is None):
            found = RANGE.search(text)
            if found and found.group(3):
                low, high = 0.0, float(found.group(3))
            elif found:
                low, high = float(found.group(1)), float(found.group(2))
            else:
                low, high = 0.0, 1.0
        if any(v is not None and not math.isfinite(float(v)) for v in (low, high)) or (
                low is not None and high is not None and float(low) > float(high)):
            raise ValueError("invalid numeric range")
        return cls(str(value.get("id", f"q{index + 1}")), kind, text, options,
                   None if low is None else float(low), None if high is None else float(high))


@dataclass
class Sentence:
    """One exact sentence of one stored occurrence, with who said it and whether it still stands."""

    handle: str
    text: str
    event: int
    role: str
    authority: str
    standing: str  # current | superseded
    ts: float
    terms: set[str] = field(default_factory=set)

    def as_evidence(self, stance: str, score: float) -> dict[str, Any]:
        return {"handle": self.handle, "quote": self.text, "stance": stance, "standing": self.standing,
                "by": self.authority, "score": round(score, 3)}


def calculate(expression: str) -> Fraction | None:
    """Exact arithmetic for + - * / ** % and percentages ("17% of 230"); None if not arithmetic."""
    if len(expression) > 512 or "," in expression:
        return None  # ambiguous decimal or thousands separator
    text = expression.lower()
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", r"(\1/100*\2)", text)
    text = re.sub(r"\b(what is|what's|calculate|compute)\b", " ", text).replace("?", " ").replace("=", " ").strip()
    text = text.replace("×", "*").replace("÷", "/").replace("^", "**")
    if not text or not re.fullmatch(r"[\d\s.+\-*/%()]+", text):
        return None

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(ast.get_source_segment(text, node))
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 64 or right.denominator != 1):
                raise ValueError("exponent too large")
            result = Fraction(_OPS[type(node.op)](left, right))
            if result.numerator.bit_length() + result.denominator.bit_length() > 2048:
                raise ValueError("result too large")
            return result
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("not arithmetic")

    try:
        value = ev(ast.parse(text, mode="eval"))
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError):
        return None
    return value


# --------------------------------------------------------------------------- propositions
def _split_subject(words: list[str]) -> tuple[list[str], list[str]]:
    """Guess where a short noun phrase ends ("the billing service | still on Heroku")."""
    if not words:
        return [], []
    if fold(words[0]) not in DETERMINERS:
        return words[:1], words[1:]
    end = 1
    while end < len(words) and end < 4:
        word = fold(words[end])
        if word in _SUBJECT_STOP or word.endswith(("ed", "ing")) and end > 1:
            break
        end += 1
    return words[:end], words[end:]


def statement(question: str) -> str:
    """A declarative proposition for a yes/no question ("Is the cache shared?" -> "the cache is shared")."""
    text = question.strip().rstrip("?").strip()
    match = re.match(rf"^({AUX})\s+(.*)$", text, re.I)
    if not match:
        return text
    aux, rest = match.group(1).lower(), match.group(2).split()
    subject, predicate = _split_subject(rest)
    if aux in ("do", "does", "did"):
        return " ".join(subject + predicate)
    return " ".join(subject + [aux] + predicate)


def hypothesis(question: str, option: str) -> str:
    """The proposition that ``option`` answers ``question`` ("Which DB do we use?" + "Postgres" -> ...)."""
    text = question.strip().rstrip("?").strip()
    match = re.match(rf"^(?:which|what)\s+((?:[\w-]+\s+){{0,3}}?)({AUX})\s+(.*)$", text, re.I)
    if match:
        category, aux, rest = match.group(1).strip(), match.group(2).lower(), match.group(3).split()
        subject, predicate = _split_subject(rest)
        clause = " ".join(subject + ([] if aux in ("do", "does", "did") else [aux]) + predicate)
        return f"{option} is the {category} {clause}".replace("  ", " ") if category else f"{option}: {clause}"
    match = re.match(r"^who\s+(.*)$", text, re.I)
    if match:
        return f"{option} {match.group(1)}"
    match = re.match(rf"^where\s+({AUX})\s+(.*)$", text, re.I)
    if match:
        subject, predicate = _split_subject(match.group(2).split())
        aux = match.group(1).lower()
        verb = [] if aux in ("do", "does", "did") else [aux]
        return " ".join(subject + verb + predicate + ["in", option])
    return f"{option} — {text}"


def _proposition(question: str) -> str:
    """What a yes/no question asks about ("Should we use Heroku for the API?" -> "Heroku for the API")."""
    text = question.strip().rstrip("?")
    text = re.sub(r"^(?:should|shall|do|does|did|will|would|can|could|is|are|am|was|were|have|has|had|must)\s+"
                  r"(?:we|i|you|it|they|the|this|that)?\s*", "", text, flags=re.I)
    text = re.sub(r"^(?:still|really|actually)\s+", "", text, flags=re.I)
    text = re.sub(r"^(?:use|using|go with|keep|pick|choose|adopt|try|deploy to|run on|switch to)\s+", "", text, flags=re.I)
    return text.strip()


def _core(proposition: str) -> str:
    """The thing itself, without its context ("Heroku for the API" -> "Heroku")."""
    return re.split(r"\s+(?:for|as|in|on|with|to|at|from|instead of|over)\s+", proposition, maxsplit=1, flags=re.I)[0]


def _names(haystack: str, option: str) -> bool:
    """Does ``haystack`` name ``option`` itself: all of its distinctive terms, not merely its context?"""
    sharp = distinctive(option)
    if sharp:
        return sharp <= key_terms(haystack)
    wanted = key_terms(option)
    return bool(wanted) and len(wanted & key_terms(haystack)) / len(wanted) >= 0.8


_CLAUSES = re.compile(r"\s*(?:[;:]|,(?!\d)|\s(?:but|while|whereas|although|though|however|yet)\s)\s*", re.I)
_WORD = re.compile(r"[\w'’.-]*\w")
PRE_CUES = frozenset("not never no without avoid avoiding stop don't doesn't didn't won't isn't aren't wasn't weren't "
                     "cannot can't shouldn't mustn't except nor neither instead rather unlike".split())
POST_CUES = frozenset("not never failed fails broke broken rejected deprecated unsupported removed dropped isn't aren't "
                      "wasn't weren't doesn't didn't won't obsolete outdated superseded wrong".split())


def polarity(sentence: str, focus: set[str], weights: dict[str, float] | None = None) -> tuple[float, bool]:
    """(share of ``focus`` terms in the best clause, whether that clause denies them).

    The clause that holds the focus terms decides, so "reads from the replica, never from the primary"
    affirms the replica and denies the primary; a negation counts when it comes before a focus term ("not X",
    "instead of X") or right after it ("X is not supported", "X failed"). With ``weights`` (rarer terms
    weigh more), the clause naming the specific thing wins over one naming only its common subject.
    """
    body = strip_speaker(sentence)
    best: tuple[float, list[str]] | None = None
    for clause in _CLAUSES.split(body):
        words = _WORD.findall(clause)
        present = {_stem(w) for w in words} & focus
        hits = sum((weights or {}).get(t, 1.0) for t in present)
        if best is None or hits > best[0]:
            best = (hits, words)
    if best is None or not focus:
        return 0.0, False
    words = best[1]
    stems = [_stem(w) for w in words]
    coverage = len({s for s in stems if s in focus}) / len(focus)
    for index, value in enumerate(stems):
        if value not in focus:
            continue
        before = [fold(w) for w in words[max(0, index - 5):index]]
        after = [fold(w) for w in words[index + 1:index + 4]]
        if any(w in PRE_CUES for w in before) or "no longer" in " ".join(before) or \
                any(w in POST_CUES for w in after) or " ".join(after[:2]) in ("ruled out", "no longer"):
            return coverage, True
        break  # the first focus term decides
    return coverage, False


def _stem(word: str) -> str:
    found = key_terms(word)
    return next(iter(found)) if found else fold(word)


# --------------------------------------------------------------------------- the decider
class Decider:
    def __init__(self, store: Store, retriever: Retriever | None = None, *, embedder=None, nli=None, models=None):
        self.store = store
        self.retriever = retriever or Retriever(store, models=models)
        self.embedder = embedder
        self.models = models
        self._nli = nli
        self.model_name = ""
        self._judged_by = ""

    @property
    def nli(self):
        if self._nli is None and self.models is not None and self.models.available("nli"):
            self._nli = self.models.get("nli") or False
        model = self._nli or None
        self.model_name = getattr(model, "name", "") if model is not None else ""
        return model

    # ---- recorded decisions (deterministic)
    def _items(self, text: str) -> list[dict[str, Any]]:
        stems = sorted(s for s in key_terms(text) if len(s) > 2)
        if not stems:
            return []
        marks = ",".join("?" * len(stems))
        rows = self.store.conn.execute(
            f"SELECT i.*, e.key, count(*) AS n FROM item_terms t JOIN items i ON i.id=t.item JOIN events e ON e.id=i.event "
            f"WHERE t.term IN ({marks}) AND e.state='live' AND i.authority IN ('user','user-reply') "
            f"AND i.status IN ('current','accepted') GROUP BY i.id ORDER BY n DESC, i.ts DESC, e.key, i.start LIMIT 60", stems).fetchall()
        return [dict(r) for r in rows if applicability.applies(r["text"], text)]

    def _option_support(self, option: str, items: list[dict[str, Any]]) -> tuple[float, list[str], list[str]]:
        """A person's decisions in force for (+) or against (-) an option. Statements are left to the evidence
        judgement, which reads their wording; only deciding kinds decide here."""
        support, pro, con = 0.0, [], []
        for item in items:
            if item["kind"] not in DECIDING:
                continue
            handle = handle_for(item["key"], item["line"])
            text, value, rejected = item["text"], item["value"] or "", item["rejected"] or ""
            if rejected and any(_names(part, option) for part in rejected.split(" | ")):
                support -= 1.0
                con.append(handle)
            elif item["kind"] == "rejection" and not rejected and _names(text, option):
                support -= 1.0
                con.append(handle)
            elif value and _names(value, option):
                if NEGATION.search(value):
                    support -= 1.0
                    con.append(handle)
                else:
                    support += 1.0
                    pro.append(handle)
            elif _names(text, option) and item["kind"] != "rejection":
                _, denied = polarity(text, key_terms(option))
                support += -0.6 if denied else 0.6
                (con if denied else pro).append(handle)
        return support, pro, con

    # ---- evidence sentences
    def _sentences(self, question: Question) -> list[Sentence]:
        query = question.text + (" " + " ".join(question.options) if question.options else "")
        result = self.retriever.search(query, limit=10, effort="auto")
        wanted = distinctive(query) - {"which", "what", "who", "where", "when", "how"}
        out: list[Sentence] = []
        seen: set[tuple[int, int]] = set()
        for hit in result.hits:
            from lavett.state import authority_for
            authority = authority_for(hit.role, hit.kind, hit.origin)
            if authority not in ("user", "user-reply"):
                continue
            if hit.kind == "summary" or authority == "host":
                continue  # generated or host text is never evidence for a decision
            items = self.store.conn.execute(
                "SELECT start, end, status, authority FROM items WHERE event=? AND start >= ? AND start < ?",
                (hit.event, hit.start, hit.end)).fetchall()
            for span in sentences(hit.text)[:40]:
                body = hit.text[span.start:span.end].strip()
                if len(body) < 3 or len(body) > 600:
                    continue
                sentence_terms = key_terms(strip_speaker(body))
                if wanted and not sentence_terms & wanted:
                    continue
                absolute = (hit.start + span.start, hit.start + span.end)
                key = (hit.event, absolute[0])
                if key in seen:
                    continue
                seen.add(key)
                covering = [r for r in items if absolute[0] <= r["start"] < absolute[1]]
                if not applicability.applies(body, question.text) or not covering:
                    continue
                stale = any(r["status"] not in ("current", "accepted") for r in covering)
                if covering and covering[0]["authority"] in ("user", "user-reply"):
                    authority = covering[0]["authority"]
                line = hit.line_start + hit.text.count("\n", 0, span.start)
                out.append(Sentence(handle_for(hit.key, line), body, hit.event, hit.role, authority,
                                    "superseded" if stale else "current", hit.ts, sentence_terms))
        return out

    def _judge(self, pairs: list[tuple[Sentence, str, set[str]]], *, ordered: str = "") -> list[dict[str, float]]:
        """(entailment, contradiction) per (sentence, proposition): the entailment model, else the lexical rule."""
        model = self.nli
        cut: set[int] = set()
        if model is not None and pairs:
            try:
                judged = model.judge([(strip_speaker(s.text), p) for s, p, _ in pairs])
                cut = {i for i, j in enumerate(judged) if j.get("truncated")}
                if not cut:
                    self._judged_by = getattr(model, "name", "model")
                    return [{"entail": j["entailment"], "contra": j["contradiction"], "basis": "model"}
                            for j in judged]
                # A pair cut to fit the model's input may have lost its decisive words: those pairs are judged by
                # the rule instead, and the answer says so (never a model judgment of text it did not read).
                self.truncated_pairs = getattr(self, "truncated_pairs", 0) + len(cut)
            except Exception:  # an optional model must never break an answer
                cut = set()
        if pairs:
            self._judged_by = "rule" + (" (model input truncated)" if cut else "")
        out = []
        for sentence, proposition, focus in pairs:
            sharp = distinctive(proposition)
            if not sharp:
                out.append({"entail": 0.0, "contra": 0.0, "basis": "rule"})
                continue
            coverage = len(sharp & sentence.terms) / len(sharp)
            if coverage < 0.75:
                out.append({"entail": 0.0, "contra": 0.0, "basis": "rule"})
                continue
            strength = 0.55 + 0.25 * (coverage - 0.75) / 0.25
            weights = self._specificity(focus or sharp)
            if ordered:
                # In "S V O" the later words (what is asserted about the subject) decide which clause counts.
                order = [t for t in dict.fromkeys(_stem(w) for w in _WORD.findall(ordered)) if t in weights]
                for index, term in enumerate(order):
                    weights[term] *= 1.0 + index / max(1, len(order))
            _, denied = polarity(sentence.text, focus or sharp, weights)
            denied = denied != bool(NEGATION.search(proposition))
            out.append({"entail": 0.0 if denied else strength, "contra": strength if denied else 0.0, "basis": "rule"})
        return out

    def _specificity(self, terms_: set[str]) -> dict[str, float]:
        """Inverse document frequency of each term in this store: a rare word names the specific thing."""
        cache = self.__dict__.setdefault("_idf", {})
        total = cache.get("_total")
        if total is None:
            total = cache["_total"] = int(self.store.conn.execute("SELECT count(*) FROM chunks").fetchone()[0]) or 1
        out = {}
        for term in terms_:
            if term not in cache:
                try:
                    df = int(self.store.conn.execute("SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?",
                                                     ('"' + term.replace('"', '""') + '"*',)).fetchone()[0])
                except Exception:  # an FTS syntax edge: treat as common
                    df = total
                cache[term] = math.log(1 + total / (1 + df))
            out[term] = cache[term]
        return out

    @staticmethod
    def _weigh(sentence: Sentence, value: float) -> float:
        return value * AUTHORITY_WEIGHT.get(sentence.authority, 0.5)

    # ---- answers
    def decide(self, questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        answers = []
        for index, value in enumerate(questions):
            try:
                if not isinstance(value, dict):
                    raise ValueError("expected an object")
                answers.append(self.answer(Question.from_dict(value, index)))
            except (TypeError, ValueError, OverflowError) as exc:
                ident = value.get("id") if isinstance(value, dict) else None
                answers.append({"id": str(ident or f"q{index + 1}"), "answer": None, "abstain": "invalid",
                                "basis": str(exc), "confidence": 0.0, "evidence": []})
        return answers

    def answer(self, question: Question) -> dict[str, Any]:
        base = {"id": question.id, "type": question.type, "question": question.text}
        self._judged_by = ""
        if question.type in ("number", "score"):
            value = calculate(question.text)
            if value is not None:
                if (question.low is not None and value < Fraction(str(question.low))) or (
                        question.high is not None and value > Fraction(str(question.high))):
                    return {**base, "answer": None, "confidence": 0.0, "abstain": "outside range", "evidence": []}
                number = value.numerator if value.denominator == 1 else float(value)
                if not math.isfinite(number) or (not number and value):
                    raise ValueError("number outside representable range")
                return {**base, "answer": number, "exact": str(value), "confidence": 1.0,
                        "basis": "deterministic-calculation", "evidence": []}
            if re.fullmatch(r"[0-9., +/*^%=()?-]+", question.text):
                return {**base, "answer": None, "confidence": 0.0, "abstain": "invalid arithmetic", "evidence": []}
        if reason := indexer.current_withheld(self.store):
            return {**base, "answer": None, "confidence": 0.0, "abstain": "withheld", "basis": reason["message"],
                    "evidence": []}
        if question.type in ("choice", "multi", "yesno"):
            typed = self._typed(question)
            if typed is not None:
                return {**base, **typed, "calibration": "exact rule"}
        items = self._items(question.text + " " + " ".join(question.options))
        if question.type == "choice":
            if exact := applicability.exact_choice(question, items, self.store):
                return {**base, **exact, "calibration": "uncalibrated"}
        found = self._sentences(question)
        current = [s for s in found if s.standing == "current"]
        history = [s.as_evidence("history", 0.0) for s in found if s.standing == "superseded"][:4]
        if question.type == "yesno":
            out = self._yesno(question, items, current)
        elif question.type in ("choice", "multi"):
            out = self._options(question, items, current)
        elif question.type == "number":
            out = self._number(question, items, current)
        else:
            out = self._score(question, current)
        if out.get("answer") in (None, []) and not out.get("evidence") and history:
            out["abstain"] = "stale"
            out["basis"] = "only superseded evidence speaks to this"
        if history:
            out["history"] = history
        out.setdefault("judged_by", self._judged_by or ("recorded decision" if out.get("answer") not in (None, [])
                                                         else "nothing to judge"))
        out.setdefault("calibration", "uncalibrated")
        if question.type == "number" and out.get("answer") is not None:
            value = out["answer"]
            if ((question.low is not None and value < question.low) or
                    (question.high is not None and value > question.high) or
                    (isinstance(value, float) and not math.isfinite(value))):
                out.update(answer=None, confidence=0.0, abstain="outside range")
        return {**base, **out}

    def _typed(self, question: Question) -> dict[str, Any] | None:
        """Answer from the person's typed decisions (``lavett.validity``) when the question names exactly one typed
        subject: the scope values it names (from the recorded vocabulary only), now, as known now. A value the
        decisions settle answers a choice when it is an option; anything unsettled is an abstention with its reason.
        None when no typed subject is named: the question goes to the other rules."""
        from lavett import validity

        subjects = validity.subjects_in(self.store, question.text)
        if len(subjects) != 1:
            return None
        subject = subjects[0]
        cell = validity.cell_from_text(self.store, subject, question.text)
        result = validity.evaluate(self.store, subject, cell=cell)
        evidence = [{"handle": h, "stance": "supports"} for h in result.support]
        out = {"judged_by": "typed decision", "evidence": evidence, "typed": result.as_dict()}
        if result.status != "applies":
            return {**out, "answer": None, "confidence": 0.0, "abstain": result.status,
                    "basis": result.reason or result.status}
        if question.type == "yesno":
            return None  # (a yes/no question about a typed subject is about something else than its value)
        chosen = [o for o in question.options if o.casefold() == result.answer.casefold()]
        if not chosen:
            return {**out, "answer": None, "confidence": 0.0, "abstain": "not an option",
                    "basis": f"the typed decisions give {result.answer!r}, which is not among the options"}
        answer = chosen[0] if question.type == "choice" else chosen
        return {**out, "answer": answer, "confidence": 1.0,
                "basis": f"typed decision for {subject} " + ", ".join(f"{d} {v}" for d, v in sorted(cell.items()))}

    def _yesno(self, question: Question, items, current: list[Sentence]) -> dict[str, Any]:
        proposition = _proposition(question.text)
        core = _core(proposition)
        support, pro, con = self._option_support(core, items) if core else (0.0, [], [])
        if support and core != proposition and distinctive(proposition) - distinctive(core):
            # The decision names the thing; does it also concern the context the question asks about?
            context = distinctive(proposition) - distinctive(core)
            if not any(context & key_terms(i["text"]) for i in items if handle_for(i["key"], i["line"]) in pro + con):
                support *= 0.5
        if pro and con:
            return {"answer": None, "abstain": "contested", "confidence": 0.0, "basis": "current decisions disagree",
                    "evidence": [{"handle": h, "stance": "supports"} for h in pro] +
                                [{"handle": h, "stance": "contradicts"} for h in con]}
        if support > 0:
            return {"answer": "yes", "confidence": round(min(0.95, 0.6 + 0.2 * support), 3),
                    "basis": "a current decision of yours affirms it", "judged_by": "recorded decision",
                    "evidence": [{"handle": h, "stance": "supports"} for h in pro]}
        if support < 0:
            return {"answer": "no", "confidence": round(min(0.95, 0.6 + 0.2 * -support), 3),
                    "basis": "you rejected or ruled it out", "judged_by": "recorded decision",
                    "evidence": [{"handle": h, "stance": "contradicts"} for h in con]}
        claim = statement(question.text)
        judged = self._judge([(s, claim, distinctive(proposition)) for s in current], ordered=claim)
        return self._verdict(current, judged, yes="yes", no="no")

    def _verdict(self, sentences_: list[Sentence], judged: list[dict[str, float]], *, yes: Any, no: Any) -> dict:
        pro = [(self._weigh(s, j["entail"]), s) for s, j in zip(sentences_, judged) if j["entail"] > 0.5]
        con = [(self._weigh(s, j["contra"]), s) for s, j in zip(sentences_, judged) if j["contra"] > 0.5]
        best_pro = max((v for v, _ in pro), default=0.0)
        best_con = max((v for v, _ in con), default=0.0)
        basis_kind = judged[0]["basis"] if judged else "rule"
        evidence = sorted([s.as_evidence("supports", v) for v, s in pro] + [s.as_evidence("contradicts", v)
                                                                             for v, s in con],
                          key=lambda e: -e["score"])[:6]
        how = "the entailment model" if basis_kind == "model" else "the lexical rule (no decision model installed)"
        if best_pro >= DECIDE and best_con >= DECIDE:
            return {"answer": None, "abstain": "contested", "confidence": 0.0, "evidence": evidence,
                    "basis": f"current sources say both (judged by {how})"}
        if best_pro >= DECIDE and best_con < LEAN:
            return {"answer": yes, "confidence": round(best_pro, 3), "evidence": evidence,
                    "basis": f"a current source states it (judged by {how})"}
        if best_con >= DECIDE and best_pro < LEAN:
            return {"answer": no, "confidence": round(best_con, 3), "evidence": evidence,
                    "basis": f"a current source denies it (judged by {how})"}
        if evidence:
            return {"answer": None, "abstain": "weak" if max(best_pro, best_con) < DECIDE else "contested",
                    "confidence": 0.0, "evidence": evidence,
                    "basis": f"the evidence does not settle it (judged by {how})"}
        return {"answer": None, "abstain": "unknown", "confidence": 0.0, "evidence": [],
                "basis": "nothing on record decides this"}

    def _options(self, question: Question, items, current: list[Sentence]) -> dict[str, Any]:
        recorded = {o: self._option_support(o, items) for o in question.options}
        # Evidence judgement for every option at once (one batched model call).
        pairs, owners = [], []
        topic = distinctive(question.text) - {"which", "what", "who", "where", "when"}
        item_terms = {handle_for(i["key"], i["line"]): key_terms(i["text"]) for i in items}

        def topical(handles: list[str]) -> float:
            """A general decision answers a specific question less well than a source about that very thing."""
            if not topic or not handles:
                return 1.0
            best = max(len(topic & item_terms.get(h, set())) / len(topic) for h in handles)
            return max(0.5, best)
        for option in question.options:
            option_terms = key_terms(option)
            hyp = hypothesis(question.text, option)
            for sentence in current:
                if not option_terms or not (option_terms <= sentence.terms or
                                            len(option_terms & sentence.terms) / len(option_terms) >= 0.6):
                    continue
                if topic and not (topic & sentence.terms) and len(current) > 3:
                    continue
                pairs.append((sentence, hyp, option_terms))
                owners.append(option)
        judged = self._judge(pairs) if pairs else []
        scored: dict[str, dict[str, Any]] = {}
        for option in question.options:
            support, pro, con = recorded[option]
            entry = {"recorded": support, "pro": 0.0, "con": 0.0, "evidence": []}
            if support > 0:
                entry["pro"] = min(0.95, 0.6 + 0.2 * support) * topical(pro)
            if support < 0:
                entry["con"] = min(0.95, 0.6 + 0.2 * -support)  # a rejection is about the option itself
            entry["evidence"] += [{"handle": h, "stance": "supports", "by": "you (decision)"} for h in pro]
            entry["evidence"] += [{"handle": h, "stance": "contradicts", "by": "you (decision)"} for h in con]
            scored[option] = entry
        for (sentence, _, _), option, j in zip(pairs, owners, judged):
            entry = scored[option]
            if j["entail"] > 0.5:
                value = self._weigh(sentence, j["entail"])
                if support_only_from_items(entry):  # a recorded decision outranks prose
                    value *= 0.9
                entry["pro"] = max(entry["pro"], value)
                entry["evidence"].append(sentence.as_evidence("supports", value))
            elif j["contra"] > 0.5:
                value = self._weigh(sentence, j["contra"])
                entry["con"] = max(entry["con"], value)
                entry["evidence"].append(sentence.as_evidence("contradicts", value))
        how = "the entailment model" if judged and judged[0]["basis"] == "model" else \
            "recorded decisions and the lexical rule"
        net = {o: e["pro"] - e["con"] for o, e in scored.items()}
        rejected = [o for o, e in scored.items() if e["con"] >= DECIDE and e["pro"] < LEAN]
        evidence_of = lambda options: [ev for o in options for ev in scored[o]["evidence"]][:8]  # noqa: E731
        if question.type == "multi":
            chosen = [o for o, e in scored.items() if e["pro"] >= DECIDE and e["con"] < LEAN]
            unclear = [o for o, e in scored.items() if o not in chosen and o not in rejected and (e["pro"] or e["con"])]
            if not chosen:
                return {"answer": [], "abstain": "unknown" if not unclear else "weak", "confidence": 0.0,
                        "rejected": rejected, "unclear": unclear, "evidence": evidence_of(rejected + unclear),
                        "basis": f"no option is supported on record ({how})"}
            return {"answer": chosen, "confidence": round(min(scored[o]["pro"] for o in chosen), 3),
                    "rejected": rejected, "unclear": unclear, "evidence": evidence_of(chosen + rejected),
                    "basis": f"options supported by current sources ({how})"}
        ranked = sorted(question.options, key=lambda o: -net[o])
        best = ranked[0]
        runner = ranked[1] if len(ranked) > 1 else None
        if scored[best]["pro"] < DECIDE:
            return {"answer": None, "abstain": "unknown" if not any(e["evidence"] for e in scored.values()) else "weak",
                    "confidence": 0.0, "rejected": rejected, "evidence": evidence_of(question.options),
                    "basis": f"no option is supported on record ({how})"}
        if runner is not None and scored[runner]["pro"] >= DECIDE and net[best] - net[runner] < 0.15:
            return {"answer": None, "abstain": "tie", "confidence": 0.0, "rejected": rejected,
                    "evidence": evidence_of([best, runner]),
                    "basis": f"{best!r} and {runner!r} are equally supported ({how})"}
        if scored[best]["con"] >= LEAN:
            return {"answer": None, "abstain": "contested", "confidence": 0.0, "rejected": rejected,
                    "evidence": evidence_of([best]), "basis": f"current sources both support and reject {best!r}"}
        margin = net[best] - (net[runner] if runner is not None else 0.0)
        confidence = min(scored[best]["pro"], 0.5 + 0.5 * max(0.0, margin))
        basis = "named in a current decision" if scored[best]["recorded"] > 0 else f"stated in a current source ({how})"
        return {"answer": best, "confidence": round(confidence, 3), "rejected": rejected,
                "evidence": evidence_of([best] + rejected), "basis": basis}

    def _number(self, question: Question, items, current: list[Sentence]) -> dict[str, Any]:
        topic = distinctive(question.text) - {"many", "much", "number", "count", "value", "what"}
        candidates: list[tuple[float, float, str, Sentence | None, str]] = []
        for item in items:
            match = next(iter(NUMBER.finditer(item["value"] or item["text"])), None)
            if match and "," not in match.group(1):
                overlap = len(topic & key_terms(item["text"])) / max(1, len(topic))
                if overlap < 0.5:
                    continue
                candidates.append((0.75 + 0.2 * overlap, (float(match[1]) if "." in match[1] else int(match[1])),
                                   (match.group(2) or "").strip(), None, handle_for(item["key"], item["line"])))
        for sentence in current:
            overlap = len(topic & sentence.terms) / max(1, len(topic))
            if overlap < 0.5:
                continue
            for match in NUMBER.finditer(strip_speaker(sentence.text)):
                if "," in match.group(1):
                    continue
                weight = self._weigh(sentence, 0.55 + 0.3 * overlap)
                candidates.append((weight, (float(match[1]) if "." in match[1] else int(match[1])), (match.group(2) or "").strip(),
                                   sentence, sentence.handle))
                break
        if not candidates:
            return {"answer": None, "abstain": "unknown", "confidence": 0.0, "basis": "no stated value",
                    "evidence": []}
        candidates.sort(key=lambda c: -c[0])
        score, value, unit, sentence, handle = candidates[0]
        if any(c[0] >= score - 0.05 and c[2] and unit and c[2] != unit for c in candidates[1:]):
            return {"answer": None, "confidence": 0.0, "abstain": "inconsistent units", "evidence": []}
        rivals = {c[1] for c in candidates[1:] if c[0] >= score - 0.05 and c[1] != value}
        if rivals:
            return {"answer": None, "abstain": "contested", "confidence": 0.0,
                    "basis": f"current sources state different values ({value} and {sorted(rivals)[0]})",
                    "evidence": [{"handle": c[4], "stance": "states", "value": c[1]} for c in candidates[:4]]}
        evidence = [sentence.as_evidence("states", score)] if sentence else [{"handle": handle, "stance": "states"}]
        return {"answer": value, "unit": unit, "confidence": round(min(0.95, score), 3), "evidence": evidence,
                "basis": "a number stated in a current decision" if sentence is None else
                "a number stated in a current source"}

    def _score(self, question: Question, current: list[Sentence]) -> dict[str, Any]:
        low, high = question.low or 0.0, question.high if question.high is not None else 1.0
        stated = self._number(question, [], current)
        if stated.get("answer") is not None and low <= float(stated["answer"]) <= high:
            return {**stated, "range": [low, high], "basis": "a value stated in a current source"}
        model = self.nli
        if model is None:
            return {"answer": None, "abstain": "unknown", "confidence": 0.0, "range": [low, high],
                    "basis": "no stated value in range, and no decision model installed to estimate support",
                    "evidence": []}
        claim = statement(re.sub(r"\b(?:how (?:likely|strongly|much|confident)|to what extent)\b", "", question.text,
                                 flags=re.I).strip() or question.text)
        judged = self._judge([(s, claim, set()) for s in current])
        if not judged:
            return {"answer": None, "abstain": "unknown", "confidence": 0.0, "range": [low, high],
                    "basis": "nothing on record speaks to this", "evidence": []}
        best = max(range(len(judged)), key=lambda i: judged[i]["entail"] - judged[i]["contra"])
        p = max(0.0, min(1.0, 0.5 + 0.5 * (judged[best]["entail"] - judged[best]["contra"])))
        return {"answer": round(low + (high - low) * p, 3), "range": [low, high],
                "confidence": round(abs(p - 0.5) * 2, 3), "estimate": True,
                "basis": "estimated from how strongly the best current source entails the claim (not a stated value)",
                "evidence": [current[best].as_evidence("supports" if p >= 0.5 else "contradicts", p)]}


def support_only_from_items(entry: dict[str, Any]) -> bool:
    return entry["recorded"] > 0


class ReuseCache:
    """Opt-in: reuse an answer only while every piece of its evidence is unchanged."""

    def __init__(self, store: Store, *, embedder=None, similarity: float = 0.92):
        self.store = store
        self.embedder = embedder
        self.similarity = similarity

    @staticmethod
    def _norm(text: str) -> str:
        from lavett.util import sha256_hex
        return sha256_hex("decide/2:" + text)

    def _fingerprint(self, handles: list[str]) -> list[dict[str, Any]] | None:
        prints = []
        for handle in handles:
            row = self.store.resolve(handle)
            if row is None or row["state"] != "live" or self.store.retracted_ranges(row["id"]):
                return None
            line = None
            if "#L" in handle:
                line = int(handle.split("#L", 1)[1].split("-")[0])
            statuses = [r[0] for r in self.store.conn.execute(
                "SELECT status FROM items WHERE event=? AND (? IS NULL OR line=?)", (row["id"], line, line))]
            prints.append({"handle": handle, "blob": row["blob"], "statuses": statuses})
        return prints

    @staticmethod
    def _handles(result: dict[str, Any]) -> list[str]:
        out = []
        for entry in result.get("evidence") or []:
            handle = entry.get("handle") if isinstance(entry, dict) else entry
            if handle:
                out.append(str(handle))
        return list(dict.fromkeys(out))

    def put(self, question: str, result: dict[str, Any]) -> None:
        prints = self._fingerprint(self._handles(result))
        if prints is None or result.get("answer") in (None, []):
            return
        value = {"question": question, "result": result, "prints": prints, "ts": time.time()}
        with self.store.write():
            self.store.cache_put("answer:" + self._norm(question), value, scope="answer", rev=self.store.rev())

    def get(self, question: str) -> dict[str, Any] | None:
        if indexer.current_withheld(self.store):
            return None
        row = self.store.cache_get("answer:" + self._norm(question), rev=self.store.rev())
        if row is None or question != row["question"]:
            return None
        if self._fingerprint([p["handle"] for p in row["prints"]]) != row["prints"]:
            return None
        return {**row["result"], "reused": True, "reused_from": row["ts"]}
