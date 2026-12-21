"""Model-free historical control. One temporary, disposable index per snapshot.

The candidate arms differ only in ranking. The packer never cuts a turn
or describes a past message as a decision that is still in force.
"""
from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from contextlib import closing

from lavett.packet import Packet
from lavett.state import USER_AUTHORITY, authority_for
from lavett.text import terms
from lavett.util import estimate_tokens, iso

OPEN = "Historical messages only. Check scope and later corrections before using."
END = "Other turns may be omitted. Open lv: handles for provenance."


def rank(db, name, docs, expression):
    if not expression:
        return []
    db.execute(f"CREATE VIRTUAL TABLE {name} USING fts5(body, tokenize='porter unicode61')")
    db.executemany(f"INSERT INTO {name}(rowid,body) VALUES(?,?)", enumerate(docs, 1))
    return [r[0] - 1 for r in db.execute(
        f"SELECT rowid FROM {name} WHERE {name} MATCH ? ORDER BY rank,rowid", (expression,))]


def candidates(query, rows):
    expression = " OR ".join('"' + t.replace('"', '""') + '"' for t in dict.fromkeys(terms(query)))
    groups = defaultdict(list)
    for n, row in enumerate(rows):
        groups[row["host"], row["session"] or row["key"]].append(n)
    members = list(groups.values())
    parents = {n: i for i, group in enumerate(members) for n in group}
    with closing(sqlite3.connect(":memory:")) as db:
        turns = rank(db, "turns", (row["text"] for row in rows), expression)
        sessions = rank(db, "sessions", ("\n".join(rows[j]["text"] for j in group) for group in members), expression)
    session_weight = {i: 1 / (10 + r) for r, i in enumerate(sessions, 1)}
    weights = {n: 1 / (10 + r) + session_weight.get(parents[n], 0) for r, n in enumerate(turns, 1)}
    return {"turn": turns, "parent": sorted(turns, key=lambda n: -weights[n]),
            "session": sorted(turns, key=lambda n: -session_weight.get(parents[n], 0))}, [members[i] for i in sessions]


def records(store):
    out = []
    for row in store.conn.execute(
            "SELECT * FROM events e WHERE e.state='live' AND e.role IN ('user','note') AND e.blob IS NOT NULL "
            "AND NOT EXISTS (SELECT 1 FROM retracted_spans WHERE event=e.id) ORDER BY ts,key"):
        if authority_for(row["role"], row["kind"], row["origin"]) not in USER_AUTHORITY:
            continue
        text = store.event_text(row)
        if row["kind"] == "user_reply":
            meta = json.loads(row["meta"])
            if not meta.get("question"):
                continue
            text = f'{meta["question"]}\nOptions {json.dumps(meta.get("options", []), ensure_ascii=False)}\nReply {text}'
        out.append({**dict(row), "text": text})
    return out


def render(rows, order, budget):
    chosen, omitted = [], []
    cost = estimate_tokens(OPEN) + estimate_tokens(END)
    for i in order:
        row = rows[i]
        handle = "lv:" + row["key"][:12]
        body = f"{iso(row['ts'], date_only=True)} {handle} {row['text']}"
        size = estimate_tokens(body)
        if cost + size > budget:
            omitted.append({"handle": handle, "reason": "budget", "section": "History"})
            continue
        cost += size
        chosen.append((row["ts"], row["key"], body, {"handle": handle, "section": "History", "role": row["role"],
                                                    "sha256": row["blob"], "key": row["key"]}))
    if not chosen:
        return Packet("", 0, omitted=omitted, bypass="budget" if omitted else "no-match")
    chosen.sort()
    body = "\n".join([OPEN, *(c[2] for c in chosen), END])
    if estimate_tokens(body) > budget:
        raise ValueError("rendered history exceeded its allowance")
    return Packet(body, estimate_tokens(body), delivered=[c[3]["handle"] for c in chosen],
                  lines=[c[3] for c in chosen], omitted=omitted)


def select(store, query, *, budget=900, method="turn"):
    rows = records(store)
    if len({r["key"][:12] for r in rows}) != len(rows):
        raise ValueError("ambiguous historical handle")
    rankings, _ = candidates(query, rows)
    return render(rows, rankings[method], budget)
