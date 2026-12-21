"""Readable, verifiable export/import, snapshots with lineage, and diffs.

An export is a directory (or a ``.tar.gz`` of one) with:

* ``events.jsonl``      one occurrence per line, exact text inline (UTF-8),
                        original bytes in base64 when they differ, role, time,
                        session, state and retracted spans;
* ``tombstones.jsonl``  portable identities of purged content (no text);
* ``manifest.json``     counts, the SHA-256 of each file, the parent snapshot
                        and a snapshot id (SHA-256 of the canonical manifest).

Derived indexes are not exported; import rebuilds them. Purged content is never
exported and a tombstone in either the snapshot or the target refuses revival.
"""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import secrets
from collections import Counter
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

from lavett import __version__
from lavett.store import ERASURE_CHECKS, ERASURE_CHECKS_VERSION, Event, Store
from lavett.util import canonical_json, private_dir, sha256_hex

FORMAT = "lavett-export/2"


def _event_records(store: Store) -> Iterator[dict[str, Any]]:
    for row in store.conn.execute("SELECT * FROM events WHERE state != 'purged' ORDER BY ts, key"):
        text = store.event_text(row)
        meta = json.loads(row["meta"] or "{}")
        record: dict[str, Any] = {
            "key": row["key"], "ts": row["ts"], "ts_basis": row["ts_basis"], "host": row["host"],
            "session": row["session"], "turn": row["turn"], "role": row["role"], "kind": row["kind"],
            "origin": row["origin"], "path": row["path"], "meta": meta, "state": row["state"], "text": text,
            "sha256": row["blob"]}
        raw_sha = meta.get("raw_sha256")
        if raw_sha:
            raw = store.blob_bytes(raw_sha)
            if raw is not None:
                record["raw_b64"] = base64.b64encode(raw).decode("ascii")
        spans = store.conn.execute("SELECT start, end, ts, reason FROM retracted_spans WHERE event=?",
                                   (row["id"],)).fetchall()
        if spans:
            record["retracted_spans"] = [dict(s) for s in spans]
        if row["parent"]:
            parent = store.conn.execute("SELECT key FROM events WHERE id=?", (row["parent"],)).fetchone()
            if parent:
                record["parent_key"] = parent[0]
        yield record


def export(store: Store, target: Path, *, parent: str = "", label: str = "") -> dict[str, Any]:
    """Write an export to ``target`` (a new directory, or a path ending in .tar.gz)."""
    with store.write():
        return _export(store, target, parent, label, time.time())


def _export(store, target, parent, label, timestamp):
    archive = str(target).endswith((".tar.gz", ".tgz"))
    work = Path(tempfile.mkdtemp(prefix="lavett-export-")) if archive else target
    if not archive:
        if target.exists() and any(target.iterdir()):
            raise FileExistsError(f"{target} exists and is not empty")
        private_dir(target)
    try:
        counts: dict[str, int] = {}
        with (work / "events.jsonl").open("w", encoding="utf-8") as out:
            for record in _event_records(store):
                out.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                counts[record["state"]] = counts.get(record["state"], 0) + 1
        with (work / "tombstones.jsonl").open("w", encoding="utf-8") as out:
            for row in store.conn.execute("SELECT digest, kind, ts FROM tombstones ORDER BY digest"):
                out.write(json.dumps(dict(row), sort_keys=True) + "\n")
        (work / "README.txt").write_text(
            "Lavett export. events.jsonl holds every remembered occurrence with its exact text (one JSON object per "
            "line); tombstones.jsonl holds identities of permanently erased content (no text). Verify with "
            "`lavett snapshot verify <this>`; import with `lavett import <this>`.\n", encoding="utf-8")
        files = {name: sha256_hex((work / name).read_bytes()) for name in ("events.jsonl", "tombstones.jsonl")}
        # Whether this store's current state is withheld goes with its evidence (None: it is not).
        withheld = store.withheld()
        manifest = {"format": FORMAT, "lavett": __version__, "created": timestamp, "nonce": secrets.token_hex(16), "store_id": store.meta("store_id"),
                    "workspace": label, "counts": counts, "files": files, "parent": parent,
                    "tombstones": int(store.conn.execute("SELECT count(*) FROM tombstones").fetchone()[0]),
                    "current_withheld": withheld,
                    ERASURE_CHECKS: store.meta(ERASURE_CHECKS),
                    "typed_unprovable": json.loads(store.meta("typed_unprovable") or "null")}
        manifest["snapshot_id"] = sha256_hex(canonical_json(manifest))
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for name in ("events.jsonl", "tombstones.jsonl", "manifest.json", "README.txt"):
            os.chmod(work / name, 0o600)
        if archive:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + "." + manifest["nonce"] + ".partial")
            with tarfile.open(tmp, "w:gz") as tar:
                for name in ("manifest.json", "events.jsonl", "tombstones.jsonl", "README.txt"):
                    tar.add(work / name, arcname=name)
            os.chmod(tmp, 0o600)
            os.replace(tmp, target)
        return manifest
    finally:
        if archive:
            shutil.rmtree(work, ignore_errors=True)
            if "tmp" in locals():
                tmp.unlink(missing_ok=True)


def _open(source: Path) -> tuple[Path, bool]:
    if source.is_dir():
        return source, False
    work = Path(tempfile.mkdtemp(prefix="lavett-import-"))
    try:
        with tarfile.open(source, "r:*") as tar:
            seen = set()
            for member in tar:
                if member.name not in ("manifest.json", "events.jsonl", "tombstones.jsonl", "README.txt") or \
                        not member.isfile() or member.name in seen:
                    raise ValueError(f"unexpected member in export: {member.name!r}")
                seen.add(member.name)
                with tar.extractfile(member) as stream, (work / member.name).open("xb") as target:
                    shutil.copyfileobj(stream, target)
        return work, True
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise


def _validated(source: Path):
    """Read the exact bytes that we verify once, including when merging into another store."""
    work, temp = _open(source)
    try:
        manifest = json.loads((work / "manifest.json").read_bytes())
        claimed = dict(manifest)
        digest = claimed.pop("snapshot_id", "")
        if manifest.get("format") != FORMAT or sha256_hex(canonical_json(claimed)) != digest:
            raise ValueError("unrecognized format or manifest digest mismatch")
        if set(manifest["files"]) != {"events.jsonl", "tombstones.jsonl"}:
            raise ValueError("incomplete export manifest")

        def records(name):
            body = (work / name).read_bytes()
            if sha256_hex(body) != manifest["files"][name]:
                raise ValueError(f"{name} does not match the manifest")
            return [json.loads(line) for line in body.split(b"\n") if line]

        events, tombs = records("events.jsonl"), records("tombstones.jsonl")
        if len(tombs) != manifest["tombstones"] or Counter(r["state"] for r in events) != Counter(manifest["counts"]):
            raise ValueError("export counts do not match")
        seen = set()
        denied = {r['digest'] for r in tombs}
        for number, row in enumerate(events, 1):
            if row["key"] in seen or row["state"] not in ("live", "retracted"):
                raise ValueError(f"duplicate key or invalid state at event {number}")
            seen.add(row["key"])
            text = row["text"]
            if (None if text is None else sha256_hex(text.encode())) != row["sha256"]:
                raise ValueError(f"event {number} text digest mismatch")
            if Store.tomb_digest('event:' + row['key']) in denied or any(
                    blob and Store.tomb_digest('blob:' + blob) in denied
                    for blob in (row['sha256'], row['meta'].get('raw_sha256'))):
                raise ValueError(f'event {number} conflicts with an erased identity')
            raw = row["meta"].get("raw_sha256")
            if raw or "raw_b64" in row:
                if sha256_hex(base64.b64decode(row["raw_b64"], validate=True)) != raw:
                    raise ValueError(f"event {number} attachment digest mismatch")
            for span in row.get("retracted_spans", ()):
                if not 0 <= span["start"] < span["end"] <= len(text):
                    raise ValueError(f"event {number} invalid retracted span")
        return manifest, events, tombs
    finally:
        if temp:
            shutil.rmtree(work, ignore_errors=True)


def verify(source: Path) -> dict[str, Any]:
    try:
        manifest, events, _ = _validated(source)
        return {"ok": True, "problems": [], "events": len(events), "snapshot_id": manifest["snapshot_id"],
                "parent": manifest.get("parent", ""), "created": manifest.get("created"), "store_id": manifest["store_id"]}
    except (OSError, EOFError, ValueError, TypeError, KeyError, AttributeError, tarfile.TarError) as exc:
        return {"ok": False, "problems": [str(exc)]}


def read_events(source: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    return _validated(source)


class ImportRefused(ValueError):
    """An import that would mark a workspace with memory of its own (``import_into``); nothing was imported."""


def import_into(store: Store, source: Path, *, accept_unprovable: bool = False) -> dict[str, Any]:
    """Transactionally merge an export into ``store``; refuses tombstoned content; rebuilds derived state.

    An export from a store whose erasures cannot be vouched for brings that mark with it (``Store.withheld``): the
    importing store then shows no current state and takes no automatic captures either, for good. A workspace that
    already has memory of its own is not marked that way in passing: the import is refused and nothing is imported
    unless ``accept_unprovable`` says the person takes that on."""
    from lavett.indexer import rebuild

    manifest, events, tombs = read_events(source)
    added = duplicates = refused = 0
    with store.write():
        own = store.conn.execute("SELECT 1 FROM events LIMIT 1").fetchone() is not None and store.withheld() is None
        incoming = {item["digest"] for item in tombs}
        if incoming and own:
            for live in store.conn.execute("SELECT key,blob,meta FROM events WHERE state!='purged'"):
                if store.tomb_digest("event:" + live["key"]) in incoming or any(
                        b and store.tomb_digest("blob:" + b) in incoming
                        for b in (live["blob"], json.loads(live["meta"]).get("raw_sha256"))):
                    raise ImportRefused("erased identities overlap local evidence, import into an empty workspace")
        for tomb in tombs:
            store.conn.execute("INSERT OR IGNORE INTO tombstones(digest,kind,ts,note) VALUES(?,?,?,?)",
                               (tomb["digest"], tomb.get("kind", "event"), tomb.get("ts", time.time()), "imported"))
        for record in events:
            event = Event.from_record(record)
            event.state = record.get("state", "live")
            if store.is_tombstoned(key=event.key, blob=record.get("sha256")):
                refused += 1
                continue
            existing = store.conn.execute("SELECT * FROM events WHERE key=?", (event.key,)).fetchone()
            if existing is not None:
                if existing["blob"] != record["sha256"] or any(
                        existing[k] != getattr(event, k) for k in ("host", "session", "role", "kind", "origin", "ts", "path")):
                    raise ImportRefused("occurrence identity collides with different source or provenance")
                if event.state == "retracted" and existing["state"] == "live":
                    raise ImportRefused("withdrawal conflicts with a live local occurrence")
                local = set(store.retracted_ranges(existing["id"]))
                if any((span["start"], span["end"]) not in local for span in record.get("retracted_spans", [])):
                    raise ImportRefused("line withdrawal conflicts with an existing occurrence")
                duplicates += 1
                continue
            event_id, _ = store.insert_event(event)
            if event_id is None:
                refused += 1
                continue
            for span in record.get("retracted_spans") or []:
                store.conn.execute("INSERT OR IGNORE INTO retracted_spans(event,start,end,ts,reason) VALUES(?,?,?,?,?)",
                                   (event_id, span["start"], span["end"], span.get("ts", time.time()),
                                    span.get("reason", "")))
            added += 1
        store.set_meta("last_import", json.dumps({"snapshot_id": manifest.get("snapshot_id"), "ts": time.time()}))
        # Older exports may omit both erased rows and the withholding flag.
        # Missing metadata cannot establish that the imported state is current.
        from lavett.indexer import UNCHECKED

        carried = manifest.get("current_withheld")
        if carried and not store.meta("current_withheld"):
            store.set_meta("current_withheld", json.dumps(carried))
        if manifest.get("typed_unprovable") and not store.meta("typed_unprovable"):
            # (typed answers that could not be checked after an erasure stay refused wherever the evidence goes)
            store.set_meta("typed_unprovable", json.dumps(manifest["typed_unprovable"]))
        if ("current_withheld" not in manifest or manifest.get(ERASURE_CHECKS) != ERASURE_CHECKS_VERSION) and \
                (added or tombs) and not store.meta("current_withheld"):
            store.set_meta("current_withheld", json.dumps({
                "reason": "imported-unchecked", "purged": len(tombs),
                "message": "This workspace imported an export without the corrected capture, typed-erasure "
                           "and legacy-action qualification. Its retained authority cannot be proved. " + UNCHECKED}))
        # Authority is derived before consent is decided: a malformed or
        # unbound legacy action can introduce a refusal during this replay.
        rebuild(store)
        mark = store.withheld()
        if own and mark is not None and not accept_unprovable:
            # (raised inside the transaction: everything above is undone)
            raise ImportRefused(
                "This export comes from a workspace whose earlier erasures cannot be vouched for"
                + ("" if carried else " (or from a build that did not record whether they can)") + ". Importing it "
                "here would withhold current state and stop automatic capture for this workspace too, for good. "
                "Nothing was imported. Import it into a workspace of its own, or repeat with --accept-unprovable "
                "(accept_unprovable=True) to take that on here.")
    return {"added": added, "duplicates": duplicates, "refused": refused, "snapshot_id": manifest.get("snapshot_id"),
            "withheld": mark}


def diff(a: Path, b: Path) -> dict[str, Any]:
    ma, left, _ = read_events(a)
    mb, right, _ = read_events(b)
    lmap = {e["key"]: e for e in left}
    rmap = {e["key"]: e for e in right}
    added = [k for k in rmap if k not in lmap]
    removed = [k for k in lmap if k not in rmap]
    changed = [k for k in rmap if k in lmap and (lmap[k]["state"], lmap[k].get("sha256")) !=
               (rmap[k]["state"], rmap[k].get("sha256"))]
    withheld = any(m.get("current_withheld", True) for m in (ma, mb))
    state_left, state_right = (set(), set()) if withheld else (_current_from(left), _current_from(right))
    return {"added": len(added), "removed": len(removed), "state_changed": len(changed), "current_withheld": bool(withheld),
            "added_examples": [_brief(rmap[k]) for k in added[:10]],
            "removed_examples": [_brief(lmap[k]) for k in removed[:10]],
            "current_added": sorted(state_right - state_left)[:30], "current_removed": sorted(state_left - state_right)[:30]}


def _brief(record: dict[str, Any]) -> dict[str, Any]:
    text = record.get("text") or "" if record["state"] == "live" and not record.get("retracted_spans") else ""
    return {"role": record["role"], "kind": record["kind"], "ts": record["ts"], "text": text[:120]}


def _current_from(records: list[dict[str, Any]]) -> set[str]:
    from lavett.indexer import index_event

    store = Store(":memory:")
    try:
        with store.write():
            for record in sorted(records, key=lambda r: (r["ts"], r["key"])):
                event = Event.from_record(record)
                event.state = record["state"]
                event_id, new_blob = store.insert_event(event)
                if event_id:
                    for span in record.get("retracted_spans", ()):
                        store.conn.execute("INSERT INTO retracted_spans(event,start,end,ts) VALUES(?,?,?,?)",
                                           (event_id, span["start"], span["end"], span["ts"]))
                    index_event(store, event_id, new_blob=new_blob)
        return {r[0] for r in store.conn.execute(
            "SELECT text FROM items WHERE authority IN ('user','user-reply') AND status IN ('current','accepted') AND "
            "kind IN ('correction','decision','constraint','rejection','preference','accepted','instruction')")}
    finally:
        store.close()


def snapshot(store: Store, directory: Path, *, label: str = "") -> dict[str, Any]:
    """A dated, verified export in ``directory`` that links to the previous one (lineage)."""
    private_dir(directory)
    # The same writer reservation covers parent selection, source snapshot and atomic file publication.
    with store.write():
        chain = lineage(directory, store_id=store.meta('store_id'))
        if any(not entry["parent_ok"] or entry["store_id"] != store.meta("store_id") for entry in chain):
            raise ValueError("snapshot lineage incomplete, forked or belongs to another store")
        parent = chain[-1]["snapshot_id"] if chain else ""
        timestamp = time.time()
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(timestamp))
        target = directory / f"{stamp}-{secrets.token_hex(12)}.tar.gz"
        manifest = _export(store, target, parent, label, timestamp)
        result = verify(target)
        if not result["ok"]:
            raise ValueError("new snapshot failed verification")
        return {"path": str(target), "snapshot_id": manifest["snapshot_id"], "parent": parent,
                "verified": True, "counts": manifest["counts"]}


def lineage(directory: Path, *, store_id: str | None = None) -> list[dict[str, Any]]:
    """Follow digest edges. No ordering property of wall clocks or file names is assumed."""
    pending = [{"path": str(p), **verify(p)} for p in sorted(directory.glob("*.tar.gz"))]
    if store_id is not None:
        # Old releases could put a standalone file's snapshots in a managed
        # directory. Keep those archives intact without merging their lineage.
        pending = [r for r in pending if not r['ok'] or r.get('store_id') == store_id]
    chain = []
    parent = ""
    while pending:
        children = [r for r in pending if r["ok"] and r["parent"] == parent]
        if len(children) != 1:
            for row in pending:
                row["parent_ok"] = False
                row["problems"].append("fork" if len(children) > 1 else "missing or invalid parent")
            chain.extend(pending)
            break
        row = children[0]
        pending.remove(row)
        row["parent_ok"] = True
        chain.append(row)
        parent = row["snapshot_id"]
    return chain


__all__ = ["export", "import_into", "ImportRefused", "verify", "diff", "snapshot", "lineage", "read_events", "io"]
