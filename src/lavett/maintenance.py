"""Bounded background upkeep, run by the worker at most once an hour per store.

* Retention: events of a kind older than its configured age (default: shortened
  tool output after 30 days, compaction summaries after 30 days; your own
  messages, notes and files are kept until you remove them) are erased the same
  way as a purge: text, chunks, vectors and entity links go, a content-free
  identity stays so an import cannot bring them back.
* SQLite upkeep: ``PRAGMA optimize``, a small incremental FTS merge and a
  passive WAL checkpoint. Each step is bounded; nothing scans the whole store
  on the capture path.
"""

from __future__ import annotations

import json
import time
from typing import Any

from lavett.store import Store

DEFAULT_RETENTION_DAYS = {"tool_output": 30, "summary": 30}
INTERVAL_SECONDS = 3600
BATCH = 500


def due(store: Store) -> bool:
    last = float(store.meta("last_maintenance", "0") or 0)
    return time.time() - last >= INTERVAL_SECONDS


def expire(store: Store, retention: dict[str, Any], *, now: float | None = None, batch: int = BATCH,
           held: list[str] | None = None) -> int:
    """Erase events past their kind's retention age (bounded batch); returns how many.

    An event whose line replaced an earlier line of the person's that is not expiring with it is held back while
    that earlier line remains (its key is added to ``held``): erasing it would show the replaced line as current
    again, and nothing of an erased line may be kept to say otherwise (``indexer.would_revive``)."""
    from lavett import indexer

    now = now or time.time()
    conn = store.conn
    expired = 0
    erased = False
    indexer.ensure_rules(store)
    for kind, days in retention.items():
        if days in (None, 0, "keep"):
            continue
        cutoff = now - float(days) * 86400
        # One transaction from the selection to the erasure, so no writer can commit between the pass that proves
        # the expiry revives nothing and the expiry itself.
        with store.write():
            rows = conn.execute("SELECT id, key, blob, meta FROM events WHERE kind=? AND state IN ('live','retracted') "
                                "AND ts < ? AND id>? ORDER BY id LIMIT ?",
                                (kind, cutoff, int(store.meta("retention_cursor:" + kind, "0")), batch)).fetchall()
            store.set_meta("retention_cursor:" + kind, str(rows[-1]["id"] if len(rows) == batch else 0))
            for _ in range(4):  # holding one event back may leave another's replacement of it to be lost
                found = indexer.would_revive(store, [row["id"] for row in rows])
                if not found:
                    break
                reviving = {by_event for _, _, by_event in found if by_event is not None}
                if not reviving:  # an indirect dependency: which of these events it is cannot be told apart
                    reviving = {row["id"] for row in rows}
                if held is not None:
                    held.extend(row["key"] for row in rows if row["id"] in reviving)
                rows = [row for row in rows if row["id"] not in reviving]
            else:
                rows = []  # not settled in a few rounds: nothing of this kind expires this time
            if not rows:
                continue
            indexer.mark_erased_places(conn, conn.execute(
                f"SELECT * FROM events WHERE id IN ({','.join('?' * len(rows))})", [row["id"] for row in rows]).fetchall())
            for row in rows:
                store.add_tombstone("event", row["key"], f"retention {kind} {days}d")
                raw = json.loads(row["meta"] or "{}").get("raw_sha256")
                conn.execute("DELETE FROM retracted_spans WHERE event=?", (row["id"],))
                conn.execute("UPDATE events SET state='purged', blob=NULL, meta='{}', session='', turn='', path='', "
                             "size=0 WHERE id=?", (row["id"],))
                for blob in (row["blob"], raw):
                    if not blob:
                        continue
                    if conn.execute("SELECT 1 FROM events WHERE (blob=? OR instr(meta,?)>0) AND state != 'purged' LIMIT 1",
                                    (blob, blob)).fetchone():
                        continue
                    for (chunk_id,) in conn.execute("SELECT id FROM chunks WHERE blob=?", (blob,)).fetchall():
                        conn.execute("DELETE FROM vectors WHERE chunk=?", (chunk_id,))
                        conn.execute("DELETE FROM keep WHERE chunk=?", (chunk_id,))
                        conn.execute("DELETE FROM mentions WHERE chunk=?", (chunk_id,))
                    conn.execute("DELETE FROM chunks WHERE blob=?", (blob,))
                    conn.execute("DELETE FROM blobs WHERE sha256=?", (blob,))
                conn.execute("DELETE FROM work WHERE event=? OR answer_event=?", (row["id"], row["id"]))
                expired += 1
            # Their items go (re-deriving authority from the earliest expired message, if one was), and so does
            # every name or alias only their text introduced.
            indexer.remove_items(store, [row["id"] for row in rows])
            conn.execute("DELETE FROM cache WHERE scope='answer'")  # an answer may have cited what expired
            store.set_meta("erasures", str(int(store.meta("erasures", "0") or 0) + 1))
            indexer.rebuild_entities(store)
            store.bump_rev()
        erased = True
    if erased:
        from lavett.util import forget_cached_text

        forget_cached_text()  # nothing this process memoized from the expired text is kept
    return expired


def run(store: Store, config: dict[str, Any], *, force: bool = False) -> dict[str, Any]:
    if not force and not due(store):
        return {"skipped": "not due"}
    started = time.perf_counter()
    retention = {**DEFAULT_RETENTION_DAYS, **(config.get("retention") or {})}
    held: list[str] = []
    report: dict[str, Any] = {"expired": expire(store, retention, held=held)}
    if held:
        report["retention_held_back"] = len(set(held))  # their erasure would revive a replaced line as current
    conn = store.conn
    try:
        conn.execute("INSERT INTO chunks_fts(chunks_fts, rank) VALUES('merge', 200)")
        conn.execute("INSERT INTO chunks_stem(chunks_stem, rank) VALUES('merge', 200)")
        conn.execute("INSERT INTO chunks_tri(chunks_tri, rank) VALUES('merge', 200)")
    except Exception:  # an FTS build without incremental merge
        pass
    conn.execute("PRAGMA optimize")
    conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
    with store.write():
        store.set_meta("last_maintenance", str(time.time()))
        store.metric("maintenance.ms", round((time.perf_counter() - started) * 1000, 2), unit="ms", basis="measured",
                     meta={"expired": report["expired"]})
    report["seconds"] = round(time.perf_counter() - started, 3)
    return report
