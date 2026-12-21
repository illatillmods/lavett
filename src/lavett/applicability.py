"""Small, conservative applicability checks shared by extraction, serving and verification.

Unparsed language remains evidence. A scope word is a guard against merging
two decisions. It cannot confer authority or change an event's actor.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

from lavett.util import memo

_ENV = re.compile(r"\b(production|prod|produktion|demo|staging|local|locally|development|sandbox|"
                  r"public|internal|internally|testmiljön)\b", re.I)
_CANON = {"prod": "production", "produktion": "production", "locally": "local", "internally": "internal"}
_NUMBERED_SUBJECT = re.compile(
    r"(?:^|\b(?:for|of|on|in|from|to) (?:the )?)(service|project|tenant|account|cluster|host) #?(\d+)\b", re.I)
_BRANCH = re.compile(r"\b(?:on|for|in) (?:the )?branch [\x60'\"]?([\w./-]+)", re.I)
_ONLY = re.compile(r"\b(?:only (?:for|in|on) (?:the )?([\w./-]+)|(?:for|in|on) (?:the )?([\w./-]+) only)\b", re.I)
_CONDITION = re.compile(r"^(?:if |unless |provided |assuming |in case |should .+ fail|om |förutsatt )|"
                        r"\b(?:if|unless|provided that|in case of|contingent on)\b", re.I)
_EFFECTIVE = re.compile(r"\b(?:effective|starting|as of|from)\s+(next quarter|tomorrow|20\d\d-\d\d-\d\d)\b", re.I)
_DB = re.compile(r"\b(postgres(?:ql)?|sqlite|mysql|mariadb|mongodb|cockroachdb|sql server)\b", re.I)
_WITHDRAW = re.compile(r"\b(?:no longer (?:use|using)|stopped using|använder inte längre|slutat använda)\b", re.I)
_USE = re.compile(r"^(?:(?:actually|instead|now|we|vi|use|använd)\b[ ,]*)*(?:use|använd|har bytt till|bytt till|"
                  r"switch(?:ed)? to|are using|ska använda)\b", re.I)
_RESTATED = re.compile(r"^([\w'-]+)\s+(?:will|shall|is going to)\s+(.+?)\s+on\s+"
                       r"(?:mon|tues|wednes|thurs|fri|satur|sun)day[.!]?$", re.I)


@memo()
def scope(text: str) -> frozenset[str]:
    labels = {_CANON.get(k.casefold(), k.casefold()) for k in _ENV.findall(text)}
    labels.update(kind.casefold() + ":" + number for kind, number in _NUMBERED_SUBJECT.findall(text))
    labels.update("branch:" + b.rstrip(".") for b in _BRANCH.findall(text))
    for found in re.finditer(r"\b(?:for|för|in|on)\s+(?:the\s+)?([\w-]+)\s+(?:i\s+)?(?:production|produktion|staging|demo)\b", text, re.I):
        if found[1].casefold() not in ("the", "a", "all", "our", "this", "only"):
            labels.add("project:" + found[1].casefold())
    switch = re.match(r"(?:switch|move|change)\s+(?:the\s+)?([\w-]+)\s+(?:production|staging|demo)\b", text, re.I)
    if switch:
        labels.add("project:" + switch[1].casefold())
    if not labels:
        labels.update("only:" + (a or b).casefold() for a, b in _ONLY.findall(text))
    return frozenset(labels)


def applies(text: str, query: str) -> bool:
    target, given = scope(query), scope(text)
    return not target or not given or given <= target or target <= given


@memo()
def restriction(text: str) -> str:
    if _CONDITION.search(text.strip()):
        return "conditional"
    if _EFFECTIVE.search(text):
        return "scheduled"
    return ""


def effective(text: str, observed: float) -> float | None:
    match = _EFFECTIVE.search(text)
    if not match:
        return None
    date = match[1].lower()
    when = datetime.fromtimestamp(observed, timezone.utc)
    if date == "next quarter":
        month = ((when.month - 1) // 3 + 1) * 3 + 1
        return datetime(when.year + int(month > 12), 1 if month > 12 else month, 1, tzinfo=timezone.utc).timestamp()
    if date == "tomorrow":
        return when.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() + 86400
    try:
        return datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


@memo()
def database(text: str) -> tuple[str, str] | None:
    """Return a positive or explicitly withdrawn value only for a simple scoped assignment."""
    if not scope(text) or "?" in text or restriction(text):
        return None
    words = _DB.findall(text)
    if len(words) != 1 or re.search(r"\b(?:or|also|too|either|perhaps|might|could|if|except|docs|example)\b", text, re.I):
        return None
    value = words[0].lower().replace("postgresql", "postgres")
    if _WITHDRAW.search(text):
        return "withdraw", value
    if _USE.match(text.strip()):
        return "use", value
    return None


def schedule(text: str) -> tuple[str, str] | None:
    match = _RESTATED.fullmatch(text.strip())
    return (match[1].casefold(), match[2].casefold()) if match else None


def describe(row, *, observed: float | None = None) -> dict:
    text = row["text"]
    ts = observed if observed is not None else row["ts"]
    return {"scope": sorted(scope(text)), "authority": row["authority"], "condition": restriction(text),
            "effective_from": effective(text, ts), "observed": ts, "reason": row["reason"]}


_ASSIGNMENT = re.compile(
    r"^(?:(?:actually|now|instead)[, ]+)?(?P<verb>use|använd|stop using|we no longer use|no longer use)\s+"
    r"(?P<value>[\w.-]+)(?:\s+(?:instead of|i stället för)\s+(?P<old>[\w.-]+))?"
    r"\s+(?:for|för)\s+(?P<object>[^.;!?]+?)(?: instead)?[.!]?$", re.I)
# "Switch the cache backend in production from Redis to Memcached." / "Move X to B instead of A."
_SWITCH = re.compile(r"^(?:(?:actually|now|so)[, ]+)?(?:switch|move|change|migrate)\s+(?P<object>[^.;!?]+?)\s+"
                     r"(?:(?:back\s+)?from\s+(?P<old>[\w.-]+)\s+)?(?:back\s+)?to\s+(?P<value>[\w.-]+)"
                     r"(?:\s+instead of\s+(?P<old2>[\w.-]+))?(?:\s+instead)?[.!]?$", re.I)
# "From now on the production cache backend is Memcached." (a lasting cue is required: "X is V" alone is a fact)
_IS_NOW = re.compile(r"^(?:from now on|going forward|starting (?:now|today)|as of (?:now|today))[, ]+"
                     r"(?P<object>[^.;!?]+?)\s+(?:is|are|will be)\s+(?:now\s+)?(?P<value>[\w.-]+)[.!]?$", re.I)
_STORAGE = re.compile(r"\b(?:storage|database|databas|storage engine|lagringsmotor)\b", re.I)
_PROPERTY_SKIP = frozenset("the a an our my your their its this that these those of for in on at to i som av".split())
# Words that name one thing in either language (a synonym, never a subject of its own).
_SAME_WORD = {"database": "storage", "databas": "storage", "lagringsmotor": "storage", "engine": "",
              "motor": ""}


def _property(obj: str) -> str:
    """The thing an assignment is about, as an order-free key: its content words without scope words, articles
    and prepositions ("the Atlas cache backend in production" and "the Atlas production cache backend" are one
    property). Keys are compared whole: "Atlas" and "the Atlas cache backend" are different properties."""
    words = [w.casefold() for w in re.findall(r"[\w-]+", obj)]
    labels = {k.casefold() for k in _ENV.findall(obj)}
    out = set()
    for word in words:
        if word in _PROPERTY_SKIP or word in labels or _CANON.get(word, word) in labels:
            continue
        word = _SAME_WORD.get(word, word)
        if word:
            out.add(word)
    return " ".join(sorted(out))


def env_scope(text: str) -> frozenset[str]:
    """The scope labels of a text other than a project's name (which an assignment's property carries)."""
    return frozenset(label for label in scope(text) if not label.startswith("project:"))


@memo()
def assignment(text: str):
    """Recognize explicit assignments of a single value to a scoped property."""
    if not scope(text) or "?" in text or restriction(text):
        return None
    body = text.strip()
    if re.match(r"(?i)^(?:do not|don'?t|never|we won'?t|won'?t|should we|shall we|maybe|perhaps)\b", body):
        return None
    def value(v: str | None) -> str:
        return (v or "").rstrip(".")

    match = _ASSIGNMENT.fullmatch(body)
    if match:
        obj = match["object"]
        if re.search(r"\b(?:or|also|except|unless|when|pending|possibly|alongside|only)\b", obj, re.I):
            return None
        prop = _property(obj)
        if not prop:
            return None
        if match["verb"].casefold() in ("stop using", "we no longer use", "no longer use"):
            return prop, "", value(match["value"])
        return prop, value(match["value"]), value(match["old"])
    match = _SWITCH.fullmatch(body)
    if match:
        prop = _property(match["object"])
        return (prop, value(match["value"]), value(match["old"] or match["old2"])) if prop else None
    match = _IS_NOW.fullmatch(body) or re.fullmatch(
        r"The sole authorized (?P<object>(?:database|storage engine) for .+?) is now (?P<value>[\w-]+)[.!]?", body, re.I)
    if match:
        prop = _property(match["object"])
        return (prop, value(match["value"]), "") if prop else None
    return None


def conditional_assignment(text: str):
    """Recognize only explicit switch predicates. No free-text inference about premises."""
    match = re.fullmatch(r"If (?:the )?([\w -]{1,60}) is (on|off|enabled|disabled),\s*(.+)", text, re.I)
    if not match:
        return None
    slot = assignment(match[3])
    return (match[1].casefold(), match[2].casefold(), slot) if slot else None


def _asks_for(question_text: str, prop: str) -> bool:
    """Does a question name every word of an assignment's property ("Which storage engine is authorized for Fjord
    production?" names "fjord storage")? The same normalization as the property, so word order and the scope
    words do not matter."""
    asked = set(_property(question_text).split())
    return bool(prop) and set(prop.split()) <= asked


def exact_choice(question, items, store):
    """Use a unique, explicitly named value only in the requested region and relation."""
    if not env_scope(question.text):
        return None
    facts = []
    for item in items:
        slot = assignment(item["text"])
        if not slot or not _asks_for(question.text, slot[0]) or env_scope(item["text"]) != env_scope(question.text):
            continue
        facts.append((slot[1], item))
    from lavett.store import handle_for
    guarded = False
    for guard in store.conn.execute(
            "SELECT i.*, e.key FROM items i JOIN events e ON i.event=e.id WHERE i.status='conditional' "
            "AND i.authority IN ('user','user-reply') AND e.state='live' ORDER BY i.ts DESC,e.key DESC"):
        if env_scope(guard["text"]) != env_scope(question.text):
            continue
        spec = conditional_assignment(guard["text"])
        if not spec or not _asks_for(question.text, spec[2][0]):
            continue
        guarded = True
        name, value, slot = spec
        if facts and guard["ts"] < max(r["ts"] for _, r in facts):
            continue
        observations = []
        for row in store.conn.execute(
                "SELECT i.*,e.key FROM items i JOIN events e ON e.id=i.event WHERE i.authority IN ('user','user-reply') "
                "AND e.state='live' AND i.status='current' ORDER BY i.ts DESC,e.key DESC"):
            match = re.fullmatch(r"(?:the )?([\w -]+) is (on|off|enabled|disabled)[.!]?", row["text"], re.I)
            if match and match[1].casefold() == name:
                observations.append((match[2].casefold(), row))
        evidence = [{"handle": handle_for(r["key"], r["line"]), "quote": r["text"]} for r in
                    [guard, *(r for _,r in observations[:1])]]
        states = {"on": True, "enabled": True, "off": False, "disabled": False}
        if not observations:
            return {"answer": None, "confidence": 0.0, "abstain": "condition unknown", "evidence": evidence,
                    "judged_by": "explicit rule", "basis": "unresolved predicate"}
        if states[observations[0][0]] == states[value]:
            answer = next((o for o in question.options if o.casefold() == slot[1].casefold()), None)
            if answer is None:
                break
            return {"answer": answer, "evidence": evidence, "confidence": 1.0, "judged_by": "explicit rule",
                    "basis": "matched switch and scoped instruction"}
    if not facts and not guarded:
        return None  # (no explicit assignment of what the question asks about: the other rules decide)
    values = {v.casefold() for v, _ in facts if v}
    answers = [o for o in question.options if o.casefold() in values]
    evidence = [{"handle": handle_for(r["key"], r["line"]), "quote": r["text"]} for _, r in facts]
    out = {"evidence": evidence, "basis": "scoped assignment", "judged_by": "explicit rule"}
    if len(answers) == len(values) == 1:
        return {**out, "answer": answers[0], "confidence": 1.0}
    return {**out, "answer": None, "confidence": 0.0, "abstain": "contested" if facts else "unknown"}
