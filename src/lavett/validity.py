"""Typed decisions: a finite contract for what applies where, when and under which condition.

Free prose stays evidence. Where a person wants a decision to be applied mechanically they record it as a typed
decision (``lavett record``, ``Lavett.record``): a subject, a value (or none: a withdrawal), a finite scope (named
dimensions, each with the values it covers), a half-open effective interval, an optional switch condition, and the
earlier typed decisions it replaces, named by handle. Nothing here reads meaning into a sentence, so nothing here can
mistake a demo-only exception, a question or an assistant's suggestion for a change of the production default.

Evaluation rules

* only the person's live typed decisions observed by the knowledge cutoff count, in the order they were issued;
* a decision takes its whole extent (scope x interval x condition) away from each decision it names, and nothing
  from any other: an exception does not retire the default elsewhere, and a decision it does not name stays as it is;
* a replacement must lie inside what it replaces; a named predecessor that is missing, unseen at the cutoff, later
  than the replacement or about another subject refuses the evaluation of that subject (no partial answer);
* a switch whose state is unknown is evaluated in both worlds: one answer in both is the answer, different answers
  are unsettled, an empty world is unknown; two decisions that both cover the cell with different values are
  unsettled (the order they were issued in cannot settle a conflict nobody resolved).

The answer names its supporting decisions by handle, so every applied value can be reopened at its exact source.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

from lavett.store import Event, Store, handle_for
from lavett.util import identity, iso, sha256_hex

KIND = "decision_record"
VERSION = 1
STATES = ("off", "on")
# Meta key: set (with no subject or text) when an erasure's effect on typed decisions could not be checked exactly;
# from then on this store's typed answers are refused, as Current is for a store whose erasures cannot be vouched for.
UNPROVABLE = "typed_unprovable"
MAX_UNKNOWN = 6  # unknown switches evaluated by enumeration (2**6 = 64 worlds); more is refused, never truncated
_NAME = re.compile(r"^[\w][\w .:/@+-]{0,79}$")


class RecordError(ValueError):
    """A typed decision that cannot be recorded or evaluated as asked."""


def _name(value: str, what: str) -> str:
    text = " ".join(str(value).split()).casefold()
    if not text or not _NAME.match(text):
        raise RecordError(f"{what} must be a short name (letters, digits, spaces, . : / @ + -): {value!r}")
    return text


@dataclass(frozen=True)
class Typed:
    """One typed decision as stored (``meta.typed`` of a ``decision_record`` note)."""

    key: str
    subject: str
    value: str | None
    scope: tuple[tuple[str, tuple[str, ...]], ...]  # (dimension, covered values), sorted
    begin: float | None
    end: float | None
    switch: str | None
    state: str | None
    replaces: tuple[str, ...]  # event keys of the typed decisions it names
    issued: float  # when the person said it (event time)
    observed: float  # when it became known here (ingest time)
    authority: str = "user"

    @property
    def handle(self) -> str:
        return handle_for(self.key)

    def scope_map(self) -> dict[str, tuple[str, ...]]:
        return dict(self.scope)

    def covers(self, cell: dict[str, str], at: float, world: dict[str, str]) -> bool | None:
        """Does this decision's own extent cover the cell at that time in that world? None when the cell does not
        name a dimension this decision restricts (the question is underspecified for it)."""
        if self.begin is not None and at < self.begin or self.end is not None and at >= self.end:
            return False
        if self.switch is not None and world.get(self.switch) != self.state:
            return False
        for dimension, values in self.scope:
            if dimension not in cell:
                return None
            if cell[dimension] not in values:
                return False
        return True

    def inside(self, other: "Typed") -> bool:
        """Does this decision's extent lie wholly inside the other's (the contract for a replacement)?"""
        mine = self.scope_map()
        for dimension, values in other.scope:
            if dimension not in mine or not set(mine[dimension]) <= set(values):
                return False
        if other.begin is not None and (self.begin is None or self.begin < other.begin):
            return False
        if other.end is not None and (self.end is None or self.end > other.end):
            return False
        if other.switch is not None and (self.switch, self.state) != (other.switch, other.state):
            return False
        return True

    def describe(self) -> dict[str, Any]:
        return {"handle": self.handle, "subject": self.subject, "value": self.value,
                "scope": {d: list(v) for d, v in self.scope},
                "from": iso(self.begin) if self.begin is not None else None,
                "until": iso(self.end) if self.end is not None else None,
                "condition": {"switch": self.switch, "state": self.state} if self.switch else None,
                "replaces": [handle_for(k) for k in self.replaces], "issued": iso(self.issued),
                "observed": iso(self.observed),
                # (the record's exact stored text: every qualifier it was recorded with, for any surface to show)
                "text": render(self.subject, self.value, {d: v for d, v in self.scope}, self.begin, self.end,
                               self.switch, self.state, list(self.replaces))}


def render(subject: str, value: str | None, scope: dict[str, tuple[str, ...]], begin: float | None,
           end: float | None, switch: str | None, state: str | None, replaces: list[str]) -> str:
    """The exact human-readable text stored for a typed decision (its source text)."""
    parts = [f"{subject}: " + (f"use {value}" if value is not None else "no value (withdrawn)")]
    if scope:
        parts.append("for " + "; ".join(f"{d} {', '.join(v)}" for d, v in sorted(scope.items())))
    if begin is not None:
        parts.append(f"from {iso(begin)}")
    if end is not None:
        parts.append(f"until {iso(end)}")
    if switch:
        parts.append(f"if {switch} is {state}")
    if replaces:
        parts.append("replacing " + ", ".join(handle_for(k) for k in replaces) + " in that region")
    return "Typed decision · " + " · ".join(parts) + "."


def parse_scope(items: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """["environment=production,staging", "project=fjord"] -> {"environment": ("production", "staging"), ...}."""
    scope: dict[str, set[str]] = {}
    for item in items or ():
        dimension, sep, values = str(item).partition("=")
        if not sep:
            raise RecordError(f"scope is DIMENSION=VALUE[,VALUE]: {item!r}")
        names = [_name(v, "a scope value") for v in values.split(",") if v.strip()]
        if not names:
            raise RecordError(f"scope {item!r} names no value")
        scope.setdefault(_name(dimension, "a scope dimension"), set()).update(names)
    return {d: tuple(sorted(v)) for d, v in sorted(scope.items())}


def parse_condition(text: str | None) -> tuple[str | None, str | None]:
    """"switchover=on" -> ("switchover", "on")."""
    if not text:
        return None, None
    switch, sep, state = str(text).partition("=")
    state = state.strip().casefold()
    if not sep or state not in STATES:
        raise RecordError(f"condition is SWITCH=on or SWITCH=off: {text!r}")
    return _name(switch, "a switch"), state


def record(store: Store, subject: str, value: str | None, *, scope: dict[str, tuple[str, ...]] | None = None,
           begin: float | None = None, end: float | None = None, condition: str | None = None,
           replaces: Iterable[str] = (), origin: str = "cli", ts: float | None = None) -> Event:
    """Build (not store) the occurrence of a new typed decision of the person's, after checking what it names."""
    subject = _name(subject, "the subject")
    value = None if value is None else " ".join(str(value).split())
    if value is not None and not value:
        raise RecordError("an empty value; omit it to record a withdrawal")
    scope = {d: tuple(v) for d, v in (scope or {}).items()}
    if begin is not None and end is not None and end <= begin:
        raise RecordError("the effective interval is empty (until must be later than from)")
    switch, state = parse_condition(condition)
    keys: list[str] = []
    issued = time.time() if ts is None else ts
    for handle in replaces:
        row = store.resolve(handle)
        if row is None or row["kind"] != KIND or row["state"] != "live" or store.retracted_ranges(row["id"]):
            raise RecordError(f"{handle} is not a live typed decision")
        earlier = load(row, store.event_text(row))
        if earlier.subject != subject:
            raise RecordError(f"{handle} is about {earlier.subject!r}, not {subject!r}")
        keys.append(row["key"])
    text = render(subject, value, scope, begin, end, switch, state, keys)
    from lavett.capture import redact

    if redact(text)[1]:
        raise RecordError("a field looks like a credential: typed decisions are stored and shown as plain text, so "
                          "nothing was recorded")
    typed = {"version": VERSION, "subject": subject, "value": value, "scope": {d: list(v) for d, v in scope.items()},
             "begin": begin, "end": end, "switch": switch, "state": state, "replaces": keys}
    replacement = Typed(key="", subject=subject, value=value, scope=tuple(sorted(scope.items())), begin=begin,
                        end=end, switch=switch, state=state, replaces=tuple(keys), issued=issued, observed=issued)
    for key in keys:
        row = store.conn.execute("SELECT * FROM events WHERE key=?", (key,)).fetchone()
        if not replacement.inside(load(row, store.event_text(row))):
            raise RecordError(f"the replacement reaches outside {handle_for(key)}: name the region it changes "
                              "(scope, interval and condition within the replaced decision), or record an "
                              "independent decision without --replaces")
    return Event(key=identity("typed", subject, sha256_hex(text), time.time_ns()), ts=issued, host="cli", role="note",
                 kind=KIND, origin=origin, text=text, meta={"typed": typed})


def load(row, text: str | None = None) -> Typed:
    """The typed decision of a stored occurrence. Its fields must render to exactly the stored text (``text``,
    when given): the source the person can reopen and the fields the evaluation reads are one record."""
    meta = json.loads(row["meta"] or "{}")
    typed = meta.get("typed") or {}
    if typed.get("version") != VERSION:
        raise RecordError("not a typed decision of a version this Lavett reads")
    if text is not None:
        scope = {d: tuple(v) for d, v in (typed.get("scope") or {}).items()}
        expected = render(typed["subject"], typed.get("value"), scope, typed.get("begin"), typed.get("end"),
                          typed.get("switch"), typed.get("state"), list(typed.get("replaces") or ()))
        if expected != text:
            raise RecordError("the typed fields do not match the stored text of this decision")
    from lavett.state import authority_for

    return Typed(key=row["key"], subject=typed["subject"], value=typed.get("value"),
                 scope=tuple(sorted((d, tuple(v)) for d, v in (typed.get("scope") or {}).items())),
                 begin=typed.get("begin"), end=typed.get("end"), switch=typed.get("switch"),
                 state=typed.get("state"), replaces=tuple(typed.get("replaces") or ()), issued=float(row["ts"]),
                 observed=float(meta.get("ingested_at", row["ts"])),
                 authority=authority_for(row["role"], row["kind"], row["origin"]))


# Typed decisions read per store revision. Their fields are source text: ``util.forget_cached_text`` empties this
# after an erasure (it calls every ``cache_clear`` among the package's module values), and a read that was under
# way while something was erased stores nothing (``util.erasures_seen``).
_SEEN: dict[tuple, list] = {}


def _seen() -> dict[tuple, list]:
    return _SEEN


_seen.cache_clear = _SEEN.clear  # type: ignore[attr-defined]


def decisions(store: Store, subject: str | None = None) -> list[Typed]:
    """The live, unwithdrawn typed decisions (all subjects, or one), in issue order. Read once per store
    revision (a packet asks several times); any write moves the revision on."""
    from lavett.util import erasures_seen

    key = (store.meta("store_id"), str(getattr(store, "path", "")), id(store.conn), store.rev(),
           store.meta("erasures", "0"), store.conn.execute("SELECT max(id) FROM events").fetchone()[0],
           store.conn.execute("SELECT count(*) FROM retracted_spans").fetchone()[0])
    found = _SEEN.get(key)
    if found is None:
        began = erasures_seen()
        found = _decisions(store)
        if began == erasures_seen():
            if len(_SEEN) > 64:
                _SEEN.clear()
            _SEEN[key] = found
            if began != erasures_seen():
                _SEEN.pop(key, None)
    return [t for t in found if subject is None or t.subject == subject]


def _decisions(store: Store) -> list[Typed]:
    rows = store.conn.execute(
        "SELECT * FROM events WHERE kind=? AND state='live' AND NOT EXISTS (SELECT 1 FROM retracted_spans "
        "WHERE event=events.id) ORDER BY ts, key", (KIND,)).fetchall()
    out = []
    for row in rows:
        try:
            out.append(load(row, store.event_text(row)))
        except (RecordError, KeyError, ValueError, TypeError):
            continue  # (not a readable typed decision: its text stays an ordinary source)
    return out


@dataclass
class Evaluation:
    subject: str
    answer: str | None  # the value, when settled
    status: str  # applies | withdrawn | unknown | unsettled | underspecified | refused
    support: list[str] = field(default_factory=list)  # handles of the decisions that decide it
    worlds: list[dict[str, Any]] = field(default_factory=list)
    reason: str = ""
    needs: list[str] = field(default_factory=list)  # dimensions or switches the question must name

    def as_dict(self) -> dict[str, Any]:
        return {"subject": self.subject, "answer": self.answer, "status": self.status, "support": self.support,
                "worlds": self.worlds, "reason": self.reason, "needs": self.needs}


def compile_view(found: list[Typed], known_at: float) -> tuple[list[Typed], dict[str, list[Typed]], str]:
    """(accepted decisions, who names each, refusal reason or '') at a knowledge cutoff."""
    accepted = {t.key: t for t in found if t.authority == "user" and t.observed <= known_at}
    named_by: dict[str, list[Typed]] = {}
    for typed in sorted(accepted.values(), key=lambda t: (t.issued, t.key)):
        for target in typed.replaces:
            earlier = accepted.get(target)
            if earlier is None:
                return [], {}, f"{typed.handle} replaces {handle_for(target)}, which is not a live typed decision " \
                               "known at that time"
            if (earlier.issued, earlier.key) >= (typed.issued, typed.key):
                return [], {}, f"{typed.handle} names {earlier.handle}, which was issued after it"
            if earlier.subject != typed.subject:
                return [], {}, f"{typed.handle} names {earlier.handle}, which is about another subject"
            if not typed.inside(earlier):
                return [], {}, f"{typed.handle} reaches outside {earlier.handle}"
            named_by.setdefault(target, []).append(typed)
    return sorted(accepted.values(), key=lambda t: (t.issued, t.key)), named_by, ""


def support(view: list[Typed], named_by: dict[str, list[Typed]], cell: dict[str, str], at: float,
            world: dict[str, str]) -> tuple[list[Typed], set[str]]:
    """(decisions in force at the cell in that world, dimensions the cell leaves open that matter)."""
    open_dims: set[str] = set()
    out = []
    for typed in view:
        covered = typed.covers(cell, at, world)
        if covered is None:
            open_dims.update(d for d, _ in typed.scope if d not in cell)
            continue
        if not covered:
            continue
        taken = False
        for later in named_by.get(typed.key, ()):
            by = later.covers(cell, at, world)
            if by is None:
                open_dims.update(d for d, _ in later.scope if d not in cell)
            elif by:
                taken = True
        if not taken:
            out.append(typed)
    return out, open_dims


def evaluate(store: Store, subject: str, *, cell: dict[str, str] | None = None, at: float | None = None,
             known_at: float | None = None, switches: dict[str, str | None] | None = None) -> Evaluation:
    """What the person's typed decisions say for the subject in one cell (scope values), at a time, as known at a
    cutoff. A switch absent from ``switches`` (or None) is unknown and both of its worlds are evaluated."""
    subject = _name(subject, "the subject")
    cell = {_name(d, "a scope dimension"): _name(v, "a scope value") for d, v in (cell or {}).items()}
    now = time.time()
    at = now if at is None else at
    known_at = now if known_at is None else known_at
    found = decisions(store, subject)
    if store.meta(UNPROVABLE):
        return Evaluation(subject, None, "refused", reason="an erasure's effect on this store's typed decisions "
                          "could not be checked exactly; their exact text stays readable")
    if not found:
        return Evaluation(subject, None, "unknown", reason="no typed decision about this subject")
    view, named_by, refused = compile_view(found, known_at)
    if refused:
        return Evaluation(subject, None, "refused", reason=refused)
    known = {name: state for name, state in (switches or {}).items() if state is not None}
    for name, state in known.items():
        if state not in STATES:
            raise RecordError(f"a switch is on, off or unknown: {name}={state!r}")
    names = sorted({t.switch for t in view if t.switch} - set(known))
    if len(names) > MAX_UNKNOWN:
        return Evaluation(subject, None, "refused", needs=names,
                          reason=f"{len(names)} switches are unknown (at most {MAX_UNKNOWN} are evaluated by "
                                 "enumeration): name the states of some of them")
    worlds = [dict(known)]
    for name in names:
        worlds = [{**w, name: state} for w in worlds for state in STATES]
    results = []
    needs: set[str] = set()
    for world in worlds:
        held, open_dims = support(view, named_by, cell, at, world)
        needs |= open_dims
        values = {t.value for t in held}
        results.append({"world": world, "support": [t.handle for t in held],
                        "values": sorted(values, key=lambda v: (v is None, v or ""))})
    if needs:
        return Evaluation(subject, None, "underspecified", worlds=results, needs=sorted(needs),
                          reason="the question leaves open a scope these decisions depend on: " + ", ".join(sorted(needs)))
    if any(not r["support"] for r in results):
        bare = [r["world"] for r in results if not r["support"]]
        when = "" if len(bare) == len(results) else " when " + " or ".join(
            ", ".join(f"{k} is {v}" for k, v in sorted(w.items())) for w in bare[:4]) + (" …" if len(bare) > 4 else "")
        return Evaluation(subject, None, "unknown", worlds=results, needs=names,
                          reason=f"no typed decision in force covers this cell{when}")
    observed = {v for r in results for v in r["values"]}
    support_handles = sorted({h for r in results for h in r["support"]})
    if len(observed) > 1:
        conflict = any(len(r["values"]) > 1 for r in results)
        return Evaluation(subject, None, "unsettled", support=support_handles, worlds=results, needs=names,
                          reason="two decisions in force give different values" if conflict else
                          "the answer depends on " + ", ".join(names))
    (value,) = observed
    if value is None:
        return Evaluation(subject, None, "withdrawn", support=support_handles, worlds=results,
                          reason="withdrawn with no replacement")
    return Evaluation(subject, value, "applies", support=support_handles, worlds=results)


# Value sets of one scope dimension: ("in", values) or ("out", values), the latter every value but those.
_ALL = ("out", frozenset())


def _meet(a, b):
    (ka, va), (kb, vb) = a, b
    if ka == "in" and kb == "in":
        return "in", va & vb
    if ka == "in":
        return "in", va - vb
    if kb == "in":
        return "in", vb - va
    return "out", va | vb


def _minus(a, b):
    kb, vb = b
    return _meet(a, ("out", vb) if kb == "in" else ("in", vb))


def _empty(a) -> bool:
    return a[0] == "in" and not a[1]


def _within(a, b) -> bool:
    (ka, va), (kb, vb) = a, b
    if kb == "out":
        return va.isdisjoint(vb) if ka == "in" else vb <= va
    return ka == "in" and va <= vb


SPLIT_BUDGET = 20_000  # regions examined by one erasure check; past it the check is "unknown", never a proof


def _uncovered(gone: Typed, target: Typed, others: list[Typed]) -> tuple[str, dict[str, Any] | None]:
    """Is there a concrete point (scope cell, time, switch states) where ``gone`` takes ``target``'s place and no
    other surviving replacement of ``target`` does? ("revival", the point), ("safe", None), or ("unknown", why).
    Exact: the region is split only where another decision's scope or interval ends, and switches are decided by
    logic (each decision has at most one switch condition), never by enumerating every world."""
    inf = float("inf")
    fixed: dict[str, str] = {}
    for t in (gone, target):
        if t.switch:
            if fixed.get(t.switch, t.state) != t.state:
                return "safe", None  # (they never apply together)
            fixed[t.switch] = t.state
    dims = sorted({d for t in (gone, target, *others) for d, _ in t.scope})

    def box_of(t: Typed):
        scope = t.scope_map()
        return {d: ("in", frozenset(scope[d])) if d in scope else _ALL for d in dims}, \
            (t.begin if t.begin is not None else -inf, t.end if t.end is not None else inf)

    region, span = box_of(gone)
    tbox, tspan = box_of(target)
    region = {d: _meet(region[d], tbox[d]) for d in dims}
    span = (max(span[0], tspan[0]), min(span[1], tspan[1]))
    if any(_empty(v) for v in region.values()) or span[0] >= span[1]:
        return "safe", None
    candidates = [(o, *box_of(o)) for o in others]
    budget = [SPLIT_BUDGET]

    def point(box, interval, world):
        cell = {}
        for d in dims:
            kind, values = box[d]
            if kind == "in":
                cell[d] = sorted(values)[0]
            elif d in gone.scope_map() or d in target.scope_map():
                cell[d] = None
        at = interval[0] if interval[0] != -inf else (interval[1] - 1 if interval[1] != inf else 0.0)
        return {"cell": {d: v for d, v in cell.items() if v is not None}, "at": at, "world": world}

    def search(box, interval):
        budget[0] -= 1
        if budget[0] < 0:
            raise OverflowError
        relevant = []
        for o, obox, ospan in candidates:
            if any(_empty(_meet(box[d], obox[d])) for d in dims) or ospan[1] <= interval[0] or interval[1] <= ospan[0]:
                continue
            if o.switch and fixed.get(o.switch, o.state) != o.state:
                continue  # (its condition is false wherever gone and target apply)
            relevant.append((o, obox, ospan))
        if not relevant:
            return point(box, interval, dict(fixed))
        partial = next(((o, obox, ospan) for o, obox, ospan in relevant
                        if not (all(_within(box[d], obox[d]) for d in dims) and
                                ospan[0] <= interval[0] and interval[1] <= ospan[1])), None)
        if partial is None:
            # Every relevant decision covers the whole region; it is uncovered only in a world where each of
            # their conditions is false. A condition already fixed true covers it; two opposite conditions on
            # one free switch cover it in every world.
            literals = set()
            for o, _, _ in relevant:
                if not o.switch or fixed.get(o.switch) == o.state:
                    return None
                literals.add((o.switch, o.state))
            if any((s, "on") in literals and (s, "off") in literals for s, _ in literals):
                return None
            world = dict(fixed)
            for s, v in literals:
                world[s] = "off" if v == "on" else "on"
            return point(box, interval, world)
        o, obox, ospan = partial
        for d in dims:
            if not _within(box[d], obox[d]):
                inside, outside = _meet(box[d], obox[d]), _minus(box[d], obox[d])
                for part in (outside, inside):
                    if not _empty(part):
                        found = search({**box, d: part}, interval)
                        if found is not None:
                            return found
                return None
        cuts = sorted({x for x in ospan if interval[0] < x < interval[1]})
        edges = [interval[0], *cuts, interval[1]]
        for a, b in zip(edges, edges[1:]):
            found = search(box, (a, b))
            if found is not None:
                return found
        return None

    try:
        found = search(region, span)
    except (OverflowError, RecursionError):
        return "unknown", {"reason": "too many overlapping regions to check exactly"}
    return ("revival", found) if found is not None else ("safe", None)


def erasure_revivals(store: Store, event_ids: list[int], unprovable: set[str] | None = None) -> list[dict[str, Any]]:
    """Find typed decisions that would become applicable again after erasure.

    A replacement is necessary where no surviving replacement covers the same
    point. A missing predecessor makes evaluation of its subject unavailable.
    """
    unprovable = unprovable if unprovable is not None else set()
    if not event_ids:
        return []
    marks = ",".join("?" * len(event_ids))
    erased = {r["key"]: r for r in store.conn.execute(
        f"SELECT * FROM events WHERE id IN ({marks}) AND kind=?", (*event_ids, KIND)).fetchall()}
    if not erased:
        return []
    # (a withdrawn decision can be restored after the erasure, so it counts as surviving, as in the item pass)
    survivors: dict[str, Typed] = {}
    for row in store.conn.execute("SELECT * FROM events WHERE kind=? AND state IN ('live','retracted')", (KIND,)):
        if row["key"] in erased:
            continue
        try:
            survivors[row["key"]] = load(row, store.event_text(row))
        except (RecordError, KeyError, ValueError, TypeError):
            continue
    out = []
    for key, row in erased.items():
        try:
            gone = load(row, store.event_text(row))
        except (RecordError, KeyError, ValueError, TypeError):
            continue
        if gone.authority != "user":
            continue
        for target in gone.replaces:
            kept = survivors.get(target)
            if kept is None or kept.authority != "user":
                continue
            others = [t for t in survivors.values() if target in t.replaces and t.authority == "user"
                      and (cover := store.conn.execute("SELECT id,state FROM events WHERE key=?", (t.key,)).fetchone())
                      and cover['state'] == 'live' and not store.retracted_ranges(cover['id'])]
            verdict, point = _uncovered(gone, kept, others)
            if verdict == "safe":
                continue
            if verdict == "unknown":
                # Not a proof of revival, so no refusal: the erasure may go ahead, and this store's typed answers are
                # refused from then on (``UNPROVABLE``), since what applies can no longer be checked.
                unprovable.add(kept.key)
                continue
            target_row = store.conn.execute("SELECT * FROM events WHERE key=?", (target,)).fetchone()
            out.append({"handle": kept.handle, "text": store.event_text(target_row),
                        "date": iso(target_row['ts'], date_only=True), "kind": "typed decision",
                        "by": kept.authority, "stands_as": "replaced in part of its region",
                        "would_become": "in force there again", "replaced_by": handle_for(key), "where": point})
    return out


def _brief(t: "Typed") -> str:
    """A record's value with every qualifier, for a line that names it (its exact text is ``render``)."""
    parts = [t.value if t.value is not None else "withdrawn"]
    if t.scope:
        parts.append("for " + "; ".join(f"{d} {', '.join(v)}" for d, v in t.scope))
    if t.begin is not None:
        parts.append(f"from {iso(t.begin)}")
    if t.end is not None:
        parts.append(f"until {iso(t.end)}")
    if t.switch:
        parts.append(f"if {t.switch} is {t.state}")
    return " ".join(parts)


def summary(store: Store, subject: str, text: str = "", *, at: float | None = None,
            known_at: float | None = None) -> dict[str, Any]:
    """One line for a typed subject in the scope cell a text names (from the recorded vocabulary only), at a time:
    the value with its supporting decisions, why there is none, or, where the text leaves one dimension open, the
    answer per recorded value of it; then any decision recorded to start later in that cell ("scheduled", cited
    under ``related``). What the packet's Current line, ``lavett current`` and the inspector show."""
    when = time.time() if at is None else at
    cell = cell_from_text(store, subject, text)
    result = evaluate(store, subject, cell=cell, at=when, known_at=known_at)
    where = ", ".join(f"{d} {v}" for d, v in sorted(cell.items()))
    support: list[str] = list(result.support)
    if result.status == "underspecified" and len(result.needs) == 1:
        dimension = result.needs[0]
        values = sorted({v for t in decisions(store, subject) for d, vs in t.scope if d == dimension for v in vs})
        parts = []
        for value in values[:6]:
            each = evaluate(store, subject, cell={**cell, dimension: value}, at=when, known_at=known_at)
            parts.append(f"{value} → {each.answer if each.answer is not None else each.status}")
            support += each.support
        line = f"{subject}{' (' + where + ')' if where else ''} by {dimension}: {'; '.join(parts)}"
        status = "by " + dimension
    elif result.status == "applies":
        line, status = f"{subject}{' for ' + where if where else ''}: {result.answer}", result.status
    else:
        line, status = f"{subject}{' for ' + where if where else ''}: {result.status} ({result.reason})", result.status
    related: list[str] = []
    if result.status != "refused":
        ahead = [t for t in decisions(store, subject) if t.authority == "user" and t.begin is not None
                 and t.begin > when and (known_at is None or t.observed <= known_at)
                 and all(cell[d] in vs for d, vs in t.scope if d in cell)]
        if ahead:
            line += "; scheduled: " + "; ".join(_brief(t) for t in ahead[:2]) + (" …" if len(ahead) > 2 else "")
            related = [t.handle for t in ahead[:2]]
    return {"subject": subject, "line": line, "status": status, "support": sorted(dict.fromkeys(support)),
            "related": related, "cell": cell, "at": iso(when)}


def cell_from_text(store: Store, subject: str, text: str) -> dict[str, str]:
    """The scope values a question names, among the values this subject's typed decisions use (a finite
    vocabulary: nothing outside the recorded values is read from the question)."""
    from lavett.text import fold

    words = f" {fold(text)} "
    cell: dict[str, str] = {}
    for typed in decisions(store, subject):
        for dimension, values in typed.scope:
            for value in values:
                if re.search(r"(?<![\w])" + re.escape(fold(value)) + r"(?![\w])", words):
                    if cell.get(dimension, value) != value:
                        cell[dimension] = "\0ambiguous"
                    else:
                        cell[dimension] = value
    return {d: v for d, v in cell.items() if v != "\0ambiguous"}


def subjects_in(store: Store, text: str) -> list[str]:
    """Typed subjects a text names (whole words, case and accents folded)."""
    from lavett.text import fold

    words = f" {fold(text)} "
    found = {t.subject for t in decisions(store)}
    return sorted(s for s in found if re.search(r"(?<![\w])" + re.escape(fold(s)) + r"(?![\w])", words))


__all__ = ["KIND", "RecordError", "Typed", "Evaluation", "record", "load", "decisions", "evaluate", "erasure_revivals",
           "parse_scope", "parse_condition", "cell_from_text", "subjects_in", "render", "summary"]
