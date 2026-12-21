"""Incremental derived state for newly committed events.

Indexing is per new event and per new blob: a repeated text is chunked once,
a new prompt touches only the items it can affect. Nothing here scans the
whole store on the capture path.

Authority items are a deterministic replay of the history in event-time order
(ts, then immutable key). Live indexing keeps that order: an event that arrives after a
later one was indexed replays the items from its place on (``replay_items``),
so the live state always equals a full rebuild. The same replay serves
retraction, unretraction and purge: everything before the affected point is
kept, the changes later items made to it are undone from ``item_changes``, and
only the rest of the history is re-derived. Tool and file items never link
(``state.LINKING``), so removing one needs no replay at all. ``rebuild``
recomputes every derived table from blobs and events (import, migration and
``doctor --rebuild``).
"""

from __future__ import annotations

import json
import sqlite3

from lavett import state
from lavett.store import LINKING_ROLES, STATE_RULES, UNCHECKED, Store  # noqa: F401 (UNCHECKED: snapshot reads it here)
from lavett.text import alias_pairs, chunk_text, entity_candidates, norm_entity

INDEXED_ROLES = ("user", "assistant", "tool", "file", "note", "system")
MAX_ENTITY_TEXT = 200_000
ITEM_KINDS = ("prompt", "user_reply", "note", "answer", "tool_output", "file_version", "import")
# The version of the authority rules (store.STATE_RULES): a store derived under another version is replayed once.


def index_event(store: Store, event_id: int, *, new_blob: bool, in_order: bool = False, defer_links: bool = False, at: float | None = None) -> None:
    """Derive one committed event's chunks, entities and items. ``in_order`` (a rebuild, which goes through the
    history in order) skips the check for a later message already indexed."""
    conn = store.conn
    if not in_order:
        from lavett import legacy_actions

        if legacy_actions.present(store):
            rebuild(store)
            return
    row = conn.execute("SELECT * FROM events WHERE id=?", (event_id,)).fetchone()
    if row is None or row["state"] != "live" or not row["blob"]:
        conn.execute("UPDATE events SET indexed=1 WHERE id=?", (event_id,))
        return
    text = store.blob_text(row["blob"]) or ""
    has_chunks = conn.execute("SELECT 1 FROM chunks WHERE blob=? LIMIT 1", (row["blob"],)).fetchone() is not None
    if new_blob or not has_chunks:
        _chunk(conn, row["blob"], text)
        if row["kind"] != "tool_output" or len(text) < MAX_ENTITY_TEXT:
            _entities(conn, row, text)
    else:
        _touch_entities(conn, row)
    if row["kind"] in ITEM_KINDS and not (defer_links and row["role"] in LINKING_ROLES):
        if row["role"] in LINKING_ROLES and not in_order and _indexed_after(conn, row):
            # Arrived after a later message was indexed: replay from here, so the order is the history's.
            conn.execute("UPDATE events SET indexed=1 WHERE id=?", (event_id,))
            replay_items(store, row["ts"], row["id"])
            return
        _items(conn, row, text, at=at)
    conn.execute("UPDATE events SET indexed=1 WHERE id=?", (event_id,))


def index_batch(store: Store, events: list[int]) -> None:
    """Derive a complete backfill once from its earliest changed key, inside the writer transaction."""
    if not events:
        return
    from lavett import legacy_actions

    if legacy_actions.present(store):
        rebuild(store)
        return
    conn = store.conn
    rows = conn.execute(f"SELECT * FROM events WHERE id IN ({','.join('?' * len(events))}) AND indexed=0 "
                        "ORDER BY ts,key", events).fetchall()
    first = next((r for r in rows if r["role"] in LINKING_ROLES), None)
    replay = first is not None and _indexed_after(conn, first)
    for row in rows:
        index_event(store, row["id"], new_blob=False, in_order=True, defer_links=replay)
    if replay:
        replay_items(store, first["ts"], first["id"])


def _indexed_after(conn: sqlite3.Connection, row: sqlite3.Row) -> bool:
    found = conn.execute(
        "SELECT 1 FROM events WHERE ts >= ? AND indexed=1 AND state='live' AND role IN ('user','note','assistant') AND "
        "(ts > ? OR key > ?) AND id != ? LIMIT 1", (row["ts"], row["ts"], row["key"], row["id"])).fetchone()
    return found is not None


def _chunk(conn: sqlite3.Connection, blob: str, text: str) -> None:
    conn.execute("DELETE FROM chunks WHERE blob=?", (blob,))
    conn.executemany(
        "INSERT INTO chunks(blob,ord,start,end,line_start,line_end,text) VALUES(?,?,?,?,?,?,?)",
        [(blob, c.ord, c.start, c.end, c.line_start, c.line_end, c.text) for c in chunk_text(text)])


def _entities(conn: sqlite3.Connection, row: sqlite3.Row, text: str) -> None:
    chunks = conn.execute("SELECT id, text FROM chunks WHERE blob=? ORDER BY ord", (row["blob"],)).fetchall()
    ts = row["ts"]
    for chunk in chunks:
        for surface, kind in entity_candidates(chunk["text"])[:60]:
            norm = norm_entity(surface)
            if len(norm) < 2:
                continue
            entity = _entity(conn, norm, surface, kind, ts)
            conn.execute("INSERT OR IGNORE INTO mentions(entity, chunk) VALUES(?,?)", (entity, chunk["id"]))
            conn.execute("INSERT OR IGNORE INTO aliases(alias, entity, event) VALUES(?,?,?)", (norm, entity, row["id"]))
    for a, b in alias_pairs(text):
        if not a:
            continue
        na, nb = norm_entity(a), norm_entity(b)
        if len(na) < 2 or len(nb) < 2:
            continue
        entity = _entity(conn, na, a, "name", ts)
        conn.execute("INSERT OR IGNORE INTO aliases(alias, entity, event) VALUES(?,?,?)", (nb, entity, row["id"]))
        other = conn.execute("SELECT id FROM entities WHERE norm=?", (nb,)).fetchone()
        if other is not None and other[0] != entity:
            conn.execute("INSERT OR IGNORE INTO aliases(alias, entity, event) VALUES(?,?,?)", (na, other[0], row["id"]))


def _entity(conn: sqlite3.Connection, norm: str, surface: str, kind: str, ts: float) -> int:
    found = conn.execute("SELECT id FROM entities WHERE norm=?", (norm,)).fetchone()
    if found is not None:
        conn.execute("UPDATE entities SET count=count+1, last_ts=max(last_ts, ?), first_ts=min(first_ts, ?) "
                     "WHERE id=?", (ts, ts, found[0]))
        return int(found[0])
    cursor = conn.execute("INSERT INTO entities(norm,name,kind,first_ts,last_ts,count) VALUES(?,?,?,?,?,1)",
                          (norm, surface, kind, ts, ts))
    return int(cursor.lastrowid)


def _touch_entities(conn: sqlite3.Connection, row: sqlite3.Row) -> None:
    conn.execute("UPDATE entities SET count=count+1, last_ts=max(last_ts, ?), first_ts=min(first_ts, ?) WHERE id IN "
                 "(SELECT m.entity FROM mentions m JOIN chunks c ON c.id=m.chunk WHERE c.blob=?)",
                 (row["ts"], row["ts"], row["blob"]))


def mark_erased_places(conn: sqlite3.Connection, rows: list[sqlite3.Row]) -> None:
    """Before these events are erased: where each stood in its session is recorded on a message that remains.

    What a reply answers is fixed by where it was said (``state.previous_said``). An erased event loses its
    session, so a look back from a later message would pass over where it was and end at the message before it.
    A surviving event of the session therefore holds, for each kind of look, the places (time and number) at which
    a message was erased: that one was, and nothing else about it. A look back across such a place finds nothing,
    whenever the looking message and the one it would have found were stored. What an erased event held itself
    goes to the next holder; when nothing of the session remains, nothing is kept. Called inside the erasure's
    transaction, while the events still have their session; the trial pass needs no marks, because there the
    events are still in their session and only withdrawn."""
    erased = {row["id"] for row in rows}
    sessions: dict[tuple[str, str], dict[str, set[tuple]]] = {}
    for row in rows:
        if not row["session"]:
            continue
        places = sessions.setdefault((row["host"], row["session"]), {})
        for look, roles in state.LOOKS_BACK.items():
            if row["role"] in roles:
                places.setdefault(look, set()).add((row["ts"], row["key"]))
        for look, held in (json.loads(row["meta"] or "{}").get(state.ERASED_PLACES) or {}).items():
            places.setdefault(look, set()).update((place[0], place[1]) for place in held)
    for (host, session), places in sessions.items():
        if not places:
            continue
        holder = next((r for r in conn.execute("SELECT id, meta FROM events WHERE host=? AND session=? AND state != 'purged' "
                                               "ORDER BY ts,key", (host, session)) if r["id"] not in erased), None)
        if holder is None:
            continue
        meta = json.loads(holder["meta"] or "{}")
        kept = {look: {(place[0], place[1]) for place in held}
                for look, held in (meta.get(state.ERASED_PLACES) or {}).items()}
        for look, more in places.items():
            kept.setdefault(look, set()).update(more)
        meta[state.ERASED_PLACES] = {look: [list(place) for place in sorted(held, key=lambda x: (x[0], str(x[1])))] for look, held in kept.items()}
        conn.execute("UPDATE events SET meta=? WHERE id=?", (json.dumps(meta, sort_keys=True), holder["id"]))


def _previous_assistant(conn: sqlite3.Connection, row: sqlite3.Row) -> int | None:
    target = json.loads(row["meta"] or "{}").get("parent_key")
    if row["parent"] or target:
        prev = conn.execute("SELECT id,role FROM events WHERE (id=? OR key=?) AND session=? AND host=? "
                            "AND state='live' AND (ts,key)<(?,?) AND NOT EXISTS "
                            "(SELECT 1 FROM retracted_spans WHERE event=events.id)",
                            (row["parent"], target, row["session"], row["host"], row["ts"], row["key"])).fetchone()
    else:
        prev = state.previous_said(conn, row, "reply")
    return int(prev["id"]) if prev is not None and prev["role"] == "assistant" else None


def _previous_user(conn: sqlite3.Connection, row: sqlite3.Row) -> int | None:
    """The person's previous message in the same session (what "scratch that" refers to)."""
    prev = state.previous_said(conn, row, "said")
    return int(prev["id"]) if prev is not None else None


def _items(conn: sqlite3.Connection, row: sqlite3.Row, text: str, *, at: float | None = None) -> None:
    retracted = [(r[0], r[1]) for r in conn.execute("SELECT start,end FROM retracted_spans WHERE event=?", (row["id"],))]
    items = state.extract(text, role=row["role"], kind=row["kind"], origin=row["origin"])
    if at is not None:
        from lavett.applicability import effective
        for item in items:
            if item.status == "scheduled" and effective(item.text, row["ts"]) is not None:
                item.status, item.tentative, item.reason = "current", False, "effective"
    if retracted:
        items = [i for i in items if not any(i.start < end and start < i.end for start, end in retracted)]
    if row["kind"] == "user_reply":
        meta = json.loads(row["meta"] or "{}")
        question = meta.get("question")
        if not question or retracted:
            items = []  # never promote a detached answer
        else:
            for item in items:
                item.reason = "reply"
                if not item.subject:
                    item.subject = str(question)
    # Both lookups are made only when a rule needs them (an affirmation, a bare "scratch that").
    human = state.authority_for(row["role"], row["kind"], row["origin"]) == "user"
    previous = (lambda: _previous_assistant(conn, row)) if human and row["role"] == "user" and not retracted else None
    previous_user = (lambda: _previous_user(conn, row)) if row["role"] in ("user", "note") else None
    state.apply(conn, row["id"], row["ts"], items, previous_assistant=previous, previous_user=previous_user,
                text=text)


def rebuild(store: Store, *, chunks: bool = True) -> dict[str, int]:
    """Recompute derived tables from blobs and live events, in event-time order."""
    conn = store.conn
    with store.write():
        conn.execute("DELETE FROM item_terms")
        conn.execute("DELETE FROM link_terms")
        conn.execute("DELETE FROM open_terms")
        conn.execute("DELETE FROM term_df")
        conn.execute("DELETE FROM item_changes")
        conn.execute("DELETE FROM items")
        if chunks:
            conn.execute("DELETE FROM mentions")
            conn.execute("DELETE FROM aliases")
            conn.execute("DELETE FROM entities")
            conn.execute("DELETE FROM vectors")
            conn.execute("DELETE FROM keep")
            conn.execute("DELETE FROM chunks")
            conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
            conn.execute("INSERT INTO chunks_stem(chunks_stem) VALUES('rebuild')")
            conn.execute("INSERT INTO chunks_tri(chunks_tri) VALUES('rebuild')")
        conn.execute("UPDATE events SET indexed=0 WHERE state='live'")
        seen: set[str] = set()
        count = 0
        for row in conn.execute("SELECT id, blob FROM events WHERE state='live' ORDER BY ts, key").fetchall():
            new_blob = bool(row["blob"]) and row["blob"] not in seen and chunks
            if row["blob"]:
                seen.add(row["blob"])
            index_event(store, row["id"], new_blob=new_blob, in_order=True)
            count += 1
        from lavett import legacy_actions

        legacy_actions.apply(store)
        conn.execute("UPDATE events SET indexed=1 WHERE state != 'live'")
        drop_orphans(conn)
        store.settle_erasure_history()  # before the rules version says this store is up to date
        store.set_meta("state_rules", STATE_RULES)
        store.bump_rev()
    return {"events": count}


# --------------------------------------------------------------------------- replay from a point
def _first_linking_item(conn: sqlite3.Connection, ts: float, event_id: int) -> int | None:
    """The lowest linking item id at or after (ts, event_id) in replay order (ids follow that order)."""
    row = conn.execute(
        "SELECT min(i.id) FROM events e JOIN items i ON i.event=e.id WHERE e.ts >= ? AND (e.ts > ? OR e.key >= (SELECT key FROM events WHERE id=?)) AND "
        "e.role IN ('user','note','assistant')", (ts, ts, event_id)).fetchone()
    return int(row[0]) if row and row[0] is not None else None


def _rollback(conn: sqlite3.Connection, first: int) -> None:
    """Return the state to what it was just before linking item ``first`` was derived: undo the changes made by it
    and every later linking item (newest first), then delete those items and their terms."""
    for change in conn.execute("SELECT * FROM item_changes WHERE by >= ? ORDER BY id DESC", (first,)).fetchall():
        if change["item"] < first:
            conn.execute("UPDATE items SET status=?, superseded_by=?, reason=? WHERE id=?",
                         (change["status"], change["superseded_by"], change["reason"], change["item"]))
    conn.execute("DELETE FROM item_changes WHERE by >= ? OR item >= ?", (first, first))
    counts: dict[str, int] = {}
    pairs: list[tuple[str, int]] = []
    for row in conn.execute("SELECT id, terms FROM items WHERE id >= ? AND authority IN ('user','user-reply',"
                            "'assistant')", (first,)):
        for term in (row["terms"] or "").split():
            counts[term] = counts.get(term, 0) + 1
            pairs.append((term, row["id"]))
    conn.executemany("DELETE FROM item_terms WHERE term=? AND item=?", pairs)  # tool items after it stay
    for term, n in counts.items():
        conn.execute("DELETE FROM link_terms WHERE term=? AND item >= ?", (term, first))
        conn.execute("DELETE FROM open_terms WHERE term=? AND item >= ?", (term, first))
        conn.execute("UPDATE term_df SET n=n-? WHERE term=?", (n, term))
    conn.execute("DELETE FROM term_df WHERE n <= 0")
    conn.execute("DELETE FROM items WHERE id >= ? AND authority IN ('user','user-reply','assistant')", (first,))


def replay_items(store: Store, ts: float, event_id: int) -> int:
    """Re-derive the linking items of every live event at or after (ts, event_id), exactly as a full rebuild
    would; returns how many events were replayed. Tool and file items are left alone (they never link)."""
    conn = store.conn
    from lavett import legacy_actions

    if legacy_actions.present(store):
        return rebuild(store)['events']
    if store.meta("state_rules") != STATE_RULES:
        ensure_rules(store)  # derived under other rules (or without the change log): replay all of it once
        return -1
    with store.write():
        first = _first_linking_item(conn, ts, event_id)
        if first is not None:
            _rollback(conn, first)
        rows = conn.execute(
            "SELECT * FROM events WHERE ts >= ? AND (ts > ? OR key >= (SELECT key FROM events WHERE id=?)) AND state='live' AND blob IS NOT NULL AND "
            f"role IN ('user','note','assistant') AND kind IN ({','.join('?' * len(ITEM_KINDS))}) ORDER BY ts, key",
            (ts, ts, event_id, *ITEM_KINDS)).fetchall()
        for row in rows:
            _items(conn, row, store.blob_text(row["blob"]) or "")
    return len(rows)


def remove_items(store: Store, event_ids: list[int]) -> None:
    """Drop the items of events that no longer count: a replay for a person's or the assistant's message (from the
    earliest), a plain delete for tool and file events (their items never link)."""
    if not event_ids:
        return
    from lavett import legacy_actions

    if legacy_actions.present(store):
        rebuild(store)
        return
    conn = store.conn
    marks = ",".join("?" * len(event_ids))
    rows = conn.execute(f"SELECT id, ts, role FROM events WHERE id IN ({marks}) ORDER BY ts, key", event_ids).fetchall()
    linking = [(r["ts"], r["id"]) for r in rows if r["role"] in LINKING_ROLES]
    with store.write():
        for item in conn.execute(f"SELECT id, terms FROM items WHERE event IN ({marks}) AND authority NOT IN "
                                 "('user','user-reply','assistant')", event_ids).fetchall():
            for term in (item["terms"] or "").split():
                conn.execute("DELETE FROM item_terms WHERE term=? AND item=?", (term, item["id"]))
            conn.execute("DELETE FROM items WHERE id=?", (item["id"],))
    if linking:
        replay_items(store, *linking[0])


def _closed_by(conn: sqlite3.Connection, event_ids: list[int]) -> list[sqlite3.Row]:
    """The person's lines outside these events that a line among them replaced, rejected, closed or changed in
    part (a line changed in part stays in force, with the part it no longer says marked by the later line)."""
    marks = ",".join("?" * len(event_ids))
    whole = conn.execute(
        f"SELECT o.*, e.key, e.ts AS ets, n.event AS by_event, '' AS part_by FROM items o JOIN items n ON "
        f"n.id=o.superseded_by JOIN events e ON e.id=o.event WHERE n.event IN ({marks}) AND o.event NOT IN ({marks}) "
        "AND e.state='live' AND (o.status IN ('superseded','rejected') OR o.status IN ('done','resolved') AND o.kind "
        "IN ('todo','issue','goal')) AND o.authority IN ('user','user-reply')", [*event_ids, *event_ids]).fetchall()
    # A line can be changed in part by several later lines, and points only at the last of them: every one that
    # changed it is in the change log (what a change set is what the next change of that item found, or what the
    # item says now).
    parts = []
    for row in conn.execute(
            f"SELECT o.*, e.key, e.ts AS ets, n.event AS by_event, n.text AS part_by, c.id AS change FROM item_changes c "
            f"JOIN items n ON n.id=c.by JOIN items o ON o.id=c.item JOIN events e ON e.id=o.event WHERE n.event IN "
            f"({marks}) AND o.event NOT IN ({marks}) AND e.state='live' AND o.status IN ('current','accepted') AND "
            "o.authority IN ('user','user-reply')", [*event_ids, *event_ids]).fetchall():
        later = conn.execute("SELECT reason FROM item_changes WHERE item=? AND id>? ORDER BY id LIMIT 1",
                             (row["id"], row["change"])).fetchone()
        if (later["reason"] if later is not None else row["reason"]) == state.PARTLY:
            parts.append(row)
    return [*whole, *parts]


def _part_changed_by(conn: sqlite3.Connection, item_id: int, text: str, *, exact: bool = False) -> bool:
    """Is this item changed in part, as things stand in the database now, by a line with these words? Unless
    ``exact``, also: is the part that such a line changed (the kinds of value it gives: a day, a time) still
    changed by the lines that do change it in part, or by one that says the same again? "On Tuesdays now" is
    covered by a later "on Wednesdays now", not by "at 12:00 now"."""
    rows = conn.execute("SELECT c.id, n.text FROM item_changes c JOIN items n ON n.id=c.by WHERE c.item=? ORDER BY "
                        "c.id", (item_id,)).fetchall()
    changers = []
    for row in rows:
        later = conn.execute("SELECT reason FROM item_changes WHERE item=? AND id>? ORDER BY id LIMIT 1",
                             (item_id, row["id"])).fetchone()
        reason = later["reason"] if later is not None else conn.execute(
            "SELECT reason FROM items WHERE id=?", (item_id,)).fetchone()["reason"]
        if reason == state.PARTLY:
            changers.append(row["text"])
    if exact:
        return text in changers
    if any(state.said_again(other, text) for other in changers):
        return True

    earlier = conn.execute("SELECT text FROM items WHERE id=?", (item_id,)).fetchone()["text"]

    def parts(line: str) -> tuple[set[str], bool, set[frozenset[str]]]:
        # The kinds of value a line gives; whether it gives numbers; and which of the things the earlier line
        # counts those speak of, exactly as the rules read it ("a 20 second read timeout", "the staff count is 15").
        kinds = {kind for kind, _ in state.typed_values(line) if kind not in state._NUMERIC_KINDS}
        return kinds, bool(state._counted(line)), set(state.spoken_counts(line, earlier))

    kinds, numbers, things = parts(text)
    if not kinds and not numbers:
        return False
    others = [parts(other) for other in changers]
    covered = set().union(*(k for k, _, _ in others)) if others else set()
    counted = set().union(*(t for _, _, t in others)) if others else set()
    return kinds <= covered and (not numbers or bool(things) and things <= counted)


_STANDS = ("current", "accepted")
_CLOSED = ("superseded", "rejected", "done", "resolved")


def _standing_gained_or_lost(was: sqlite3.Row, now: sqlite3.Row) -> bool:
    """Would an erasure change how a surviving statement stands, in a way no surviving words account for?

    Gained: one that does not stand today would stand (a replaced line current again, a proposal accepted that
    the person did not accept, a closed task or a replaced proposal open again). Lost: one that stands or is open
    today would be replaced, rejected or closed. A question whose answer is erased is open again in fact, and a statement that
    merely stops meaning anything (a "yes" whose proposal is gone) changes nothing that is claimed."""
    a, b = was["status"], now["status"]
    if a == b:
        return False
    if b in _STANDS:
        return a not in _STANDS or b == "accepted"
    if b == "open":
        return a in _CLOSED  # a closed task or a replaced proposal open again
    return b in _CLOSED and a in (*_STANDS, "open")


def would_revive(store: Store, event_ids: list[int]) -> list[tuple[sqlite3.Row, str, int | None]]:
    """The exact pass before an erasure: which surviving lines of the person's, replaced, rejected, closed or
    changed in part today by a line among these events, would stand as current or open again, unqualified, once the
    events are gone? (A question whose answer is erased is open again in fact, and is not counted; nor is a line
    that a later one only possibly changed: it was never retired.)

    Erasing a line erases the proof that it replaced an earlier one, and nothing of an erased line may be kept to
    stand in for it. So the derivation a real erasure runs (the events leave the live set, authority is re-derived
    from the earliest of them) is run here and then undone, inside the caller's transaction or one of its own:
    nothing is erased, changed or retained. A withdrawn (retracted) line can be restored after the erasure, so the
    pass is made as if every withdrawn line already were; a line that is in force today, because the person
    withdrew what replaced it, is not counted. Every surviving statement is compared before and after, so one
    that owes its standing to an erased message only indirectly is found too, and so is one that would gain a
    standing it does not have. Returns, for each such survivor, the item as it is now (with its source ``key``),
    the standing it would have, and the erased event that closed or changed it where one points at it. Empty when
    the erasure changes nothing among what survives, which is the usual case; tool and file events never replace
    anything and need no pass."""
    conn = store.conn
    if not event_ids:
        return []
    # Under the rules in force: a store last derived under earlier rules is replayed first, so that a replacement
    # only the present rules read is known before its source can go.
    ensure_rules(store)
    marks = ",".join("?" * len(event_ids))
    roles = ",".join("?" * len(LINKING_ROLES))
    from lavett import legacy_actions

    if not legacy_actions.present(store) and not conn.execute(f"SELECT 1 FROM events WHERE id IN ({marks}) AND role IN ({roles}) LIMIT 1",
                        [*event_ids, *LINKING_ROLES]).fetchone():
        return []
    withdrawn = conn.execute("SELECT ts, id FROM events WHERE state='retracted' OR id IN (SELECT event FROM "
                             "retracted_spans) ORDER BY ts, key LIMIT 1").fetchone()
    revived = []
    with store.write():
        conn.execute("SAVEPOINT erasure_trial")
        try:
            if withdrawn is not None:
                conn.execute("UPDATE events SET state='live' WHERE state='retracted'")
                conn.execute("DELETE FROM retracted_spans")
                replay_items(store, withdrawn["ts"], withdrawn["id"])
            # Lines an erased line changed in part are found from the change log; and every surviving statement
            # of the person's or the assistant's is compared before and after, whatever it points at: a line can
            # owe its standing to an erased message indirectly (the proposal a later "yes, let's do that"
            # accepted), and must not gain one either (that "yes" read as accepting another proposal).
            parts = [row for row in _closed_by(conn, event_ids) if row["part_by"]]
            survivors = (f"SELECT o.*, e.key, e.ts AS ets, NULL AS by_event, '' AS part_by FROM items o JOIN events e "
                         f"ON e.id=o.event WHERE o.event NOT IN ({marks}) AND e.state='live' AND o.authority IN "
                         "('user','user-reply','assistant')")
            before = {(r["event"], r["start"], r["text"], r["authority"]): r
                      for r in conn.execute(survivors, event_ids)}
            closer = dict(conn.execute(  # which erased message closed a survivor, where one points at it
                f"SELECT o.id, n.event FROM items o JOIN items n ON n.id=o.superseded_by WHERE n.event IN ({marks}) "
                f"AND o.event NOT IN ({marks})", [*event_ids, *event_ids]).fetchall())
            conn.execute(f"UPDATE events SET state='retracted' WHERE id IN ({marks})", event_ids)
            remove_items(store, event_ids)
            for row in parts:  # a replayed item has a new id: the same statement of the same line
                now = conn.execute("SELECT id, status FROM items WHERE event=? AND start=? AND text=? AND "
                                   "authority=? ORDER BY id LIMIT 1", (row["event"], row["start"], row["text"],
                                                                       row["authority"])).fetchone()
                if now is not None and now["status"] in ("current", "accepted") and \
                        not _part_changed_by(conn, now["id"], row["part_by"]):
                    # no surviving line still makes that change
                    revived.append((row, "in force, the changed part with it", row["by_event"]))
            for now in conn.execute(survivors, event_ids):
                was = before.get((now["event"], now["start"], now["text"], now["authority"]))
                if was is not None and _standing_gained_or_lost(was, now):
                    revived.append((was, now["status"], closer.get(was["id"])))
        finally:
            conn.execute("ROLLBACK TO erasure_trial")
            conn.execute("RELEASE erasure_trial")

        def so_already(row: sqlite3.Row, becomes: str) -> bool:
            # As things really stand (the trial is undone): restoring what was withdrawn, the trial's first step,
            # is not the erasure. A line that already stands as it would, because the person withdrew what
            # replaced it or changed part of it, is not changed by erasing what they withdrew.
            real = conn.execute("SELECT id, status FROM items WHERE event=? AND start=? AND text=? AND authority=? "
                                "ORDER BY id LIMIT 1", (row["event"], row["start"], row["text"],
                                                        row["authority"])).fetchone()
            if real is None:
                return False
            if row["part_by"]:
                return real["status"] in _STANDS and not _part_changed_by(conn, real["id"], row["part_by"],
                                                                          exact=True)
            return real["status"] == becomes

        revived = [found for found in revived if not so_already(found[0], found[1])]
    return revived


def index_items(store: Store, event_id: int) -> None:
    """(Re)derive one event's items: a replay from it for a linking event, a direct pass for tool and file output."""
    from lavett import legacy_actions

    if legacy_actions.present(store):
        rebuild(store)
        return
    row = store.conn.execute("SELECT * FROM events WHERE id=?", (event_id,)).fetchone()
    if row is None or row["state"] != "live" or not row["blob"] or row["kind"] not in ITEM_KINDS:
        return
    if row["role"] in LINKING_ROLES:
        replay_items(store, row["ts"], row["id"])
        return
    with store.write():
        store.conn.execute("DELETE FROM item_terms WHERE item IN (SELECT id FROM items WHERE event=?)", (event_id,))
        store.conn.execute("DELETE FROM items WHERE event=?", (event_id,))
        _items(store.conn, row, store.blob_text(row["blob"]) or "")


def refresh_visibility(store: Store, event_id: int) -> None:
    """Keep the live chunk set, mention counts and aliases consistent with complete replay."""
    row = store.event(event_id)
    if row["state"] == "live" and row["blob"] and not store.conn.execute(
            "SELECT 1 FROM chunks WHERE blob=? LIMIT 1", (row["blob"],)).fetchone():
        _chunk(store.conn, row["blob"], store.event_text(row) or "")
    drop_orphans(store.conn)
    rebuild_entities(store)


def rebuild_entities(store: Store) -> None:
    """Recompute entities, aliases and mentions from the live events in replay order (what a full rebuild does
    for them), leaving chunks, the full-text index and items as they are: purge and retention use it so no name
    from erased text remains."""
    conn = store.conn
    with store.write():
        conn.execute("DELETE FROM mentions")
        conn.execute("DELETE FROM aliases")
        conn.execute("DELETE FROM entities")
        seen: set[str] = set()
        for row in conn.execute("SELECT * FROM events WHERE state='live' AND blob IS NOT NULL ORDER BY ts, key").fetchall():
            if row["blob"] in seen:
                _touch_entities(conn, row)
                continue
            seen.add(row["blob"])
            text = store.blob_text(row["blob"]) or ""
            if row["kind"] != "tool_output" or len(text) < MAX_ENTITY_TEXT:
                _entities(conn, row, text)


def current_withheld(store: Store) -> dict | None:
    """Why this store's current state is withheld, or None (``Store.withheld``: the same mark also refuses
    automatic capture for the store)."""
    reason = store.withheld()
    if reason:
        return reason
    ws = getattr(store, 'workspace', None)
    if ws is not None and store.path.resolve() == ws.db_path.resolve() and ws.legacy_db.exists() and \
            ws.settings().get('legacy_migration') != 'skip':
        from lavett.migrate_v1 import up_to_date

        if not up_to_date(ws, store):
            return {'reason': 'legacy-pending', 'message': 'Legacy authority needs migration before Current is available. '
                    'Run lavett migrate; exact retained sources remain readable.'}
    if store.behind or store.meta("state_rules") != STATE_RULES or store.conn.execute(
            "SELECT 1 FROM events WHERE indexed=0 AND state='live' LIMIT 1").fetchone():
        return {"reason": "behind", "message": "Pending sources or index update. Current is withheld until sync."}
    return None


def ensure_rules(store: Store) -> bool:
    """Replay a store derived under other authority rules (or before the linking tables existed); True if it ran."""
    conn = store.conn
    if store.meta("state_rules") == STATE_RULES:
        return False
    from lavett import legacy_actions

    if legacy_actions.present(store):
        rebuild(store, chunks=False)
        return True
    with store.write():
        store.settle_erasure_history()
    has_items = conn.execute("SELECT 1 FROM items LIMIT 1").fetchone() is not None
    if has_items or conn.execute("SELECT 1 FROM events WHERE state='live' LIMIT 1").fetchone() is not None:
        with store.write():
            conn.execute("DELETE FROM item_terms")
            conn.execute("DELETE FROM link_terms")
            conn.execute("DELETE FROM open_terms")
            conn.execute("DELETE FROM term_df")
            conn.execute("DELETE FROM item_changes")
            conn.execute("DELETE FROM items")
            rows = conn.execute("SELECT * FROM events WHERE state='live' AND blob IS NOT NULL AND kind IN "
                                f"({','.join('?' * len(ITEM_KINDS))}) ORDER BY ts, key", ITEM_KINDS).fetchall()
            for row in rows:
                _items(conn, row, store.blob_text(row["blob"]) or "")
            store.set_meta("state_rules", STATE_RULES)
            store.bump_rev()
        return True
    with store.write():
        store.set_meta("state_rules", STATE_RULES)
    return False


def drop_orphans(conn: sqlite3.Connection) -> None:
    """Derived rows whose content has no live occurrence left."""
    conn.execute("DELETE FROM chunks WHERE blob NOT IN (SELECT blob FROM events WHERE state='live' AND blob IS NOT NULL)")
    conn.execute("DELETE FROM mentions WHERE chunk NOT IN (SELECT id FROM chunks)")
    conn.execute("DELETE FROM vectors WHERE chunk NOT IN (SELECT id FROM chunks)")
    conn.execute("DELETE FROM keep WHERE chunk NOT IN (SELECT id FROM chunks)")
    conn.execute("DELETE FROM work WHERE event NOT IN (SELECT id FROM events WHERE state != 'purged')")
