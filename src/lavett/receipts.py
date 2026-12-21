"""Portable occurrence receipts. Verification uses the supplied store under a fresh read snapshot."""
from __future__ import annotations

from lavett.store import STATE_RULES
from lavett.util import canonical_json, sha256_hex


def issue(memory, handle):
    from lavett.indexer import current_withheld

    row = memory.store.resolve(handle)
    source = memory.source(handle, raw=True)
    if row is None or source.get("text") is None or memory.store.retracted_ranges(row["id"]):
        raise ValueError("unavailable, partial or withdrawn source")
    statuses = [] if current_withheld(memory.store) else [
        dict(r) for r in memory.store.conn.execute(
            "SELECT i.kind,i.status,i.reason,i.start,i.end,i.authority,e.key AS successor FROM items i "
            "LEFT JOIN items other ON other.id=i.superseded_by LEFT JOIN events e ON e.id=other.event "
            "WHERE i.event=? ORDER BY i.start,i.kind", (row["id"],))]
    payload = {"format": "lavett.source/1", "key": row["key"], "handle": handle, "host": row["host"],
               "role": row["role"], "origin": row["origin"], "kind": row["kind"], "ts": row["ts"],
               "path": row["path"], "lines": source["lines"], "locator": source["locator"],
               "source_sha256": row["blob"], "metadata_sha256": sha256_hex(row["meta"]),
               "span_sha256": sha256_hex(source["text"]), "standing": statuses, "rules": STATE_RULES,
               "withheld": bool(current_withheld(memory.store)), "representation": source["representation"]}
    return {**payload, "receipt_sha256": sha256_hex(canonical_json(payload))}


def verify(memory, supplied):
    try:
        actual = issue(memory, supplied["handle"])
    except (ValueError, KeyError, TypeError, RuntimeError) as exc:
        return {"valid": False, "reason": str(exc)}
    same = canonical_json(actual) == canonical_json(supplied)
    return {"valid": same, "reason": "exact replay" if same else "source, status or receipt differs"}
