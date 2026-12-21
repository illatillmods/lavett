"""Import a Lavett 0.1 store (``memory.sqlite``) without changing it.

The old database is opened read-only and stays as it was, so rolling back to a
0.1 build keeps working. What is imported:

* every stored source: captured prompts (client, hashed session and capture
  time preserved), ingested files (chunked parts re-joined in order) and native
  dialog replies, each with a deterministic identity, so re-running the
  migration adds nothing twice;
* retractions: a retracted source arrives retracted (its bytes kept, exactly as
  before); a purged source is not imported and only its identity is kept as a
  tombstone;
* prompts still waiting in the 0.1 spool (``capture-spool.jsonl``);
* the pause marker (``capture.paused``).

A prior permanent erasure can leave an earlier decision without its
replacement or a queued copy without a matching source. Check retractions,
the audit log and any retained refusal of Current. For affected workspaces,
withhold Current and automatic capture and leave the legacy spool untouched.
The remaining exact sources stay searchable. A prior check under 0.1 rules
cannot establish that the erasure is safe under the current rules.

The import runs again when the 0.1 store has changed since (a period spent back
on 0.1): what 0.1 captured meanwhile is imported, what it retracted meanwhile is
retracted, and a source it erased meanwhile is erased here too.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from lavett.store import Event, Store
from lavett.util import identity, parse_iso, sha256_hex

PROMPT = re.compile(r"^user-(?P<client>[a-z0-9-]+?)-(?P<session>[0-9a-f]{16})-(?P<digest>[0-9a-f]{64})\.txt$")
DIALOG = re.compile(r"^user-dialog-(?P<client>[a-z0-9-]+?)-(?P<occ>[0-9a-f]+)\.txt$")
FILE = re.compile(r"^file-(?P<name>.+)-(?P<digest>[0-9a-f]{64})\.txt$")
PART = re.compile(r"^(?P<base>.+)@part(?P<n>\d{4})of(?P<total>\d{4})(?P<suffix>\.[^/@]+)?$")
AGENT = re.compile(r"^agent_memory/[0-9a-f]{64}/(?P<seq>\d{20})-(?P<rest>.+)$")
IMPORT_VERSION = 2


def _part_base(match) -> str:
    return match['base'] + (match['suffix'] or '')


HARD_ERASURES = ("purge_source", "forget_source", "purge_alias")  # 0.1 audit actions that erase for good
REFUSAL_KEY = "current_erasure_refusal"  # 0.1's own retained refusal of Current (``lifecycle_settings``)


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _open_legacy(path: Path, *, timeout: float = 5) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=timeout)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=1")
    return conn


def _erasures(conn: sqlite3.Connection, tables: set[str]) -> dict[str, int]:
    """What a 0.1 store records about permanent erasure, as counts: purged retractions (``forget`` and ``purge``
    both leave one), audited hard erasures (read as well, in case one left no retraction: an erased alias, a reset
    that kept an unknown custody) and 0.1's own refusal of Current for the store."""
    found = {"purged": 0, "erased": 0, "refused": 0}
    if "retractions" in tables:
        found["purged"] = int(conn.execute("SELECT count(*) FROM retractions WHERE state='purged'").fetchone()[0])
    if "store_audit_log" in tables:
        marks = ",".join("?" * len(HARD_ERASURES))
        found["erased"] = int(conn.execute(
            f"SELECT count(*) FROM store_audit_log WHERE action IN ({marks}) OR (action='reset' AND detail_json LIKE "
            "'%current_withheld%')", HARD_ERASURES).fetchone()[0])
    if "lifecycle_settings" in tables:
        found["refused"] = int(conn.execute("SELECT count(*) FROM lifecycle_settings WHERE key=?",
                                            (REFUSAL_KEY,)).fetchone()[0])
    return found


def _mark(found: dict[str, int]) -> dict[str, Any] | None:
    """The mark for a store migrated from a 0.1 store with such erasures, or None when it records none."""
    if not any(found.values()):
        return None
    count = max(found["purged"], found["erased"])
    what = (f"{count} item(s) were permanently erased in Lavett 0.1 before this upgrade." if count else
            "Lavett 0.1 was already withholding current state for this workspace: its record of what had been "
            "erased was incomplete.")
    return {"reason": "legacy-purge", "purged": count,
            "message": what + " Earlier decisions they may have replaced cannot be checked, so current-state views "
                              "are withheld for this workspace. Exact sources remain searchable."}


def unprovable(legacy: Path) -> dict[str, Any] | None:
    """The mark a migration of this 0.1 store would set, or None: asked by the hooks while the import is still to
    come (``capture.refusal``). Read-only and brief; an unreadable store is left for the import to report."""
    try:
        conn = _open_legacy(legacy, timeout=0.25)
    except (sqlite3.Error, OSError):
        return {"reason": "unreadable"}
    try:
        return _mark(_erasures(conn, _tables(conn)))
    except sqlite3.Error:
        return {"reason": "unreadable"}
    finally:
        conn.close()


def _audited(conn: sqlite3.Connection, tables: set[str], since: float | None) -> tuple[set[str], bool]:
    """What 0.1's audit log says it erased for good: the path hashes of forgotten or purged sources (it keeps
    hashes only), and whether the whole store was reset after ``since`` (the last import into this store)."""
    forgotten: set[str] = set()
    reset = False
    if "store_audit_log" not in tables:
        return forgotten, reset
    marks = ",".join("?" * len(HARD_ERASURES))
    for row in conn.execute(f"SELECT action, detail_json, created_at FROM store_audit_log WHERE action IN ({marks}) "
                            "OR action='reset'", HARD_ERASURES):
        if row["action"] == "reset":
            # (its timestamp is whole seconds: a reset in the second of the import counts as after it)
            reset = reset or bool(since and (parse_iso(str(row["created_at"])) or 0.0) + 1.0 > since)
            continue
        try:
            detail = json.loads(row["detail_json"] or "{}")
        except ValueError:
            continue
        for source in (detail.get("sources") or []) if isinstance(detail, dict) else []:
            if isinstance(source, dict) and isinstance(source.get("path_sha256"), str):
                forgotten.add(source["path_sha256"])
    return forgotten, reset


def stamp(legacy: Path) -> list[Any]:
    """Size and modification time of the 0.1 store's files: whether it has changed since it was imported."""
    out: list[Any] = []
    for suffix in ("", "-wal"):
        try:
            info = Path(str(legacy) + suffix).stat()
            # SQLite can create an empty WAL while opening a copied WAL-mode
            # database read-only. It has no frames and changes no source.
            out.append(None if suffix == '-wal' and info.st_size == 0 else [info.st_size, info.st_mtime_ns])
        except OSError:
            out.append(None)
    return out


def up_to_date(ws, store: Store) -> bool:
    """Has this store imported the workspace's 0.1 store as it is now? (False before the first import and after
    the 0.1 store has changed: a period spent back on 0.1.)"""
    done = json.loads(store.meta("legacy_migrated") or "null")
    if done is None:
        return False
    now = stamp(ws.legacy_db)
    if "legacy_stamp" not in done:  # imported by a build that did not record it: recorded from now on
        return False
    return done.get('import_version') == IMPORT_VERSION and done["legacy_stamp"] == now


def plan(legacy: Path) -> dict[str, Any]:
    """What a migration would import (content-free counts)."""
    conn = _open_legacy(legacy)
    try:
        tables = _tables(conn)
        if "sources" not in tables:
            return {"importable": False, "reason": "no sources table"}
        sources = conn.execute("SELECT count(*) FROM sources").fetchone()[0]
        retracted = 0
        if "retractions" in tables:
            retracted = int(conn.execute("SELECT count(*) FROM retractions WHERE state='retracted'").fetchone()[0])
        found = _erasures(conn, tables)
        # ``unprovable``: this workspace would get no current-state views and no automatic capture.
        return {"importable": True, "sources": int(sources), "retracted": retracted, "purged": found["purged"],
                "erased": found["erased"], "unprovable": _mark(found) is not None}
    finally:
        conn.close()


def migrate(ws, store: Store, *, legacy: Path | None = None) -> dict[str, Any]:
    from lavett.indexer import rebuild

    legacy = legacy or ws.legacy_db
    previous = json.loads(store.meta("legacy_migrated") or "null") or {}
    since = previous.get("at")  # when this store last imported it (absent for an import by an earlier build)
    conn = _open_legacy(legacy)
    report: dict[str, Any] = {"source": legacy.name, "prompts": 0, "files": 0, "replies": 0, "other": 0,
                              "retracted": 0, "tombstoned": 0, "skipped": 0, "spooled": 0, "duplicates": 0,
                              "erased": 0, "started": time.time(), "legacy_stamp": stamp(legacy),
                              "import_version": IMPORT_VERSION, "actions": 0, "retired_fragments": 0}
    try:
        conn.execute("BEGIN")
        tables = _tables(conn)
        if "sources" not in tables:
            report["skipped_reason"] = "no sources table"
            return report
        captured: dict[str, sqlite3.Row] = {}
        if "native_capture_events" in tables:
            for row in conn.execute("SELECT * FROM native_capture_events"):
                captured[row["source"]] = row
        retractions: dict[Any, str] = {}
        retracted_at: dict[Any, float] = {}
        line_retractions: dict[Any, list[tuple[int, int]]] = {}
        purged_paths: set[str] = set()
        if "retractions" in tables:
            columns = {r[1] for r in conn.execute("PRAGMA table_info(retractions)")}
            for row in conn.execute("SELECT * FROM retractions"):
                state = row["state"]
                kind = row["target_kind"]
                keys = [k for k in (row["source_id"] if "source_id" in columns else None,
                                    row["source_path"] if "source_path" in columns else None) if k not in (None, "")]
                if kind == "source" and state in ("retracted", "purged"):
                    for key in keys:
                        if retractions.get(key) != "purged":
                            retractions[key] = state
                        if state == "retracted" and "created_at" in columns:
                            retracted_at[key] = max(retracted_at.get(key, 0.0), parse_iso(str(row["created_at"])) or 0.0)
                    if state == "purged" and "source_path" in columns and row["source_path"]:
                        purged_paths.add(row["source_path"])  # 0.1 keeps a purged source's path and removes its row
                elif state == "retracted" and "line_start" in columns and row["line_start"]:
                    for key in keys:
                        line_retractions.setdefault(key, []).append((int(row["line_start"]),
                                                                     int(row["line_end"] or row["line_start"])))
        mark = _mark(_erasures(conn, tables))
        rows = conn.execute("SELECT * FROM sources ORDER BY id").fetchall()
        parts: dict[str, list[tuple[int, sqlite3.Row]]] = {}
        singles: list[sqlite3.Row] = []
        for row in rows:
            path = row["path"]
            match = PART.match(path)
            if match:
                parts.setdefault(_part_base(match), []).append((int(match.group("n")), row))
            else:
                singles.append(row)
        events: list[tuple[Event, sqlite3.Row, list[tuple[int, int]]]] = []
        locations: dict[str, tuple[Event, int, str]] = {}
        for row in singles:
            event = _event(ws, row, row["path"], row["content"], captured)
            spans = [_line_offsets(event.text, a, b) for a, b in
                     line_retractions.get(row["id"], []) + line_retractions.get(row["path"], [])]
            events.append((event, row, spans))
            locations[row['path']] = event, 0, row['content']
        for base, group in parts.items():
            group.sort()
            part_count = int(PART.match(group[0][1]["path"]).group("total"))
            if ([x[0] for x in group] != list(range(1, part_count + 1)) or
                    any(int(PART.match(r['path'])['total']) != part_count for _, r in group)):
                raise ValueError("incomplete legacy multipart source")
            text = "".join(r["content"] for _, r in group)
            first = group[0][1]
            whole = _event(ws, first, base, text, captured)
            whole.meta["legacy_parts"] = len(group)
            whole.meta['legacy_source_paths'] = [r['path'] for _, r in group]
            spans, offset = [], 0
            for _, row in group:
                locations[row['path']] = whole, offset, row['content']
                local = line_retractions.get(row['id'], []) + line_retractions.get(row['path'], [])
                spans.extend((offset + a, offset + b) for a, b in
                             (_line_offsets(row['content'], a, b) for a, b in local))
                state = retractions.get(row['id']) or retractions.get(row['path'])
                if state == 'retracted':
                    spans.append((offset, offset + len(row['content'])))
                elif state == 'purged':
                    retractions[first['id']] = 'purged'
                offset += len(row['content'])
            locations[base] = whole, 0, text
            events.append((whole, first, spans))
        from lavett.legacy_actions import bind

        for event, row, _ in events:
            if row['path'].startswith('lavett_user_actions/'):
                event.kind, event.role, event.path = 'legacy_action', 'system', ''
                event.meta.update(bind(conn, tables, row, locations))
        forgotten, reset = _audited(conn, tables, since)
        with store.write():
            # A source 0.1 erased: its identity is refused from now on, and if it was imported here before 0.1
            # erased it (a period spent back on 0.1), it is erased here too. Nothing of it is kept.
            for path in sorted(purged_paths):
                match = PART.match(path)
                key = identity("lavett-0.1", ws.key, _part_base(match) if match else path)
                store.add_tombstone("event", key, "legacy purge")
                report["tombstoned"] += 1
                held = store.conn.execute("SELECT * FROM events WHERE key=? AND state != 'purged'", (key,)).fetchone()
                if held is not None:
                    _erase_imported(store, held)
                    report["erased"] += 1
            if forgotten or reset:
                # The same for a source 0.1's audit log says it erased (the log keeps the hash of the path) and
                # no longer has, and, after an audited reset of the whole 0.1 store, for everything imported from
                # it that it no longer has. What 0.1 holds (again) is never erased here on the log's word.
                present = {event.key for event, _, _ in events}
                for held in store.conn.execute("SELECT * FROM events WHERE state != 'purged' AND "
                                               "instr(meta, '\"legacy_path\"') > 0").fetchall():
                    meta = json.loads(held["meta"] or "{}")
                    path, count = meta.get("legacy_path"), meta.get("legacy_parts")
                    if not isinstance(path, str):
                        continue
                    names = meta.get('legacy_source_paths') or [path] + ([f"{path}@part{n:04d}of{count:04d}" for n in range(1, count + 1)]
                                      if isinstance(count, int) and 0 < count < 10_000 else [])
                    if held["key"] not in present and (reset or any(sha256_hex(name) in forgotten for name in names)):
                        store.add_tombstone("event", held["key"], "legacy purge")
                        _erase_imported(store, held)
                        report["erased"] += 1
            for event, row, spans in sorted(events, key=lambda e: (e[0].ts, e[1]["id"])):
                # Earlier rewrite builds imported real 0.1 parts as separate host observations. Keep those
                # immutable bytes as withdrawn history; the reconstructed source supplies the file identity.
                for part in event.meta.get('legacy_source_paths', []):
                    old_key = identity('lavett-0.1', ws.key, part)
                    if old_key != event.key:
                        report['retired_fragments'] += store.conn.execute(
                            "UPDATE events SET state='retracted' WHERE key=? AND state='live'", (old_key,)).rowcount
                state = retractions.get(row["id"]) or retractions.get(row["path"])
                if event.meta.get('legacy_parts') and state == 'retracted':
                    state = None  # part retractions are the exact offset ranges assembled above
                if state == "purged":
                    old = store.conn.execute("SELECT * FROM events WHERE key=? AND state!='purged'", (event.key,)).fetchone()
                    if old:
                        _erase_imported(store, old)
                        report["erased"] += 1
                    store.add_tombstone("event", event.key, "legacy purge")
                    report["tombstoned"] += 1
                    continue
                held = store.conn.execute("SELECT id, state FROM events WHERE key=?", (event.key,)).fetchone()
                if held is not None:
                    report["duplicates"] += 1
                    if event.meta.get('legacy_path'):
                        # Refresh exact locators and old source order from the read-only source. An action's
                        # binding may now be provable after a period back on 0.1; raw bytes stay immutable.
                        old_meta = json.loads(store.conn.execute('SELECT meta FROM events WHERE id=?', (held['id'],)).fetchone()[0])
                        old_meta.update(event.meta)
                        store.conn.execute('UPDATE events SET meta=? WHERE id=?', (json.dumps(old_meta), held['id']))
                    for start, end in spans:
                        store.conn.execute("INSERT OR IGNORE INTO retracted_spans VALUES(?,?,?,?,?)",
                                           (held["id"], start, end, time.time(), "legacy line retraction"))
                    # Imported before; 0.1 has retracted it since (never: something this store's owner restored).
                    when = max(retracted_at.get(row["id"], 0.0), retracted_at.get(row["path"], 0.0))
                    if state == "retracted" and held["state"] == "live" and since and when > since:
                        store.conn.execute("UPDATE events SET state='retracted' WHERE id=?", (held["id"],))
                        report["retracted"] += 1
                    continue
                if state == "retracted":
                    event.state = "retracted"
                    report["retracted"] += 1
                event_id, _ = store.insert_event(event)
                if event_id is None:
                    report["tombstoned"] += 1
                    continue
                for start, end in spans:
                    store.conn.execute("INSERT OR IGNORE INTO retracted_spans(event,start,end,ts,reason) VALUES(?,?,?,?,?)",
                                       (event_id, start, end, time.time(), "legacy line retraction"))
                report[{"prompt": "prompts", "file_version": "files", "user_reply": "replies", 'legacy_action': 'actions'}.get(event.kind, "other")] += 1
            if mark is None and store.withheld() is None:
                report["spooled"] = _spool(ws, store)
            else:
                # No automatic capture enters a store whose erasures cannot be vouched for, and a prompt still
                # waiting in the 0.1 spool is one: it stays where 0.1 left it and is not imported.
                report["spool_refused"] = _spool_size(ws)
            if mark is not None:
                held_mark = json.loads(store.meta("current_withheld") or "null")
                if held_mark is None or held_mark.get("reason") == "legacy-purge":
                    store.set_meta("current_withheld", json.dumps(mark))
                report["unprovable"] = True
            if report["erased"]:
                store.set_meta("erasures", str(int(store.meta("erasures", "0") or 0) + 1))
            rebuild(store)
        if (ws.dir / "capture.paused").exists():
            ws.update_settings(paused=True)
            report["paused"] = True
    finally:
        conn.close()
    if report["erased"]:
        # As after any erasure: nothing memoized from the text outlives it, and the file is rewritten without it.
        from lavett.api import _checkpoint
        from lavett.util import forget_cached_text

        forget_cached_text()
        store.conn.execute("VACUUM")
        _checkpoint(store.conn, seconds=30)
    report["at"] = time.time()
    report["seconds"] = round(report["at"] - report.pop("started"), 3)
    with store.write():
        store.set_meta('legacy_migrated', json.dumps(report, sort_keys=True))
    return report


def _erase_imported(store: Store, row: sqlite3.Row) -> None:
    """Erase one imported source that 0.1 has since erased: its text and everything about it, inside the caller's
    transaction. Only that occurrence, as in 0.1; derived rows go with the rebuild that ends every import."""
    from lavett import indexer

    conn = store.conn
    indexer.mark_erased_places(conn, [row])
    blobs = {b for b in (row["blob"], json.loads(row["meta"] or "{}").get("raw_sha256")) if b}
    conn.execute("DELETE FROM retracted_spans WHERE event=?", (row["id"],))
    conn.execute("DELETE FROM work WHERE event=? OR answer_event=?", (row["id"], row["id"]))
    conn.execute("UPDATE events SET state='purged', blob=NULL, meta='{}', session='', turn='', path='', size=0 "
                 "WHERE id=?", (row["id"],))
    for blob in blobs:
        used = conn.execute("SELECT 1 FROM events WHERE (blob=? OR instr(meta, ?) > 0) AND state != 'purged' LIMIT 1",
                            (blob, blob)).fetchone()
        if used is None:
            conn.execute("DELETE FROM chunks WHERE blob=?", (blob,))
            conn.execute("DELETE FROM blobs WHERE sha256=?", (blob,))
    conn.execute("DELETE FROM cache")


def _event(ws, row: sqlite3.Row, path: str, text: str, captured: dict[str, sqlite3.Row]) -> Event:
    created = parse_iso(str(row["created_at"])) if "created_at" in row.keys() else None
    key = identity("lavett-0.1", ws.key, path)
    meta: dict[str, Any] = {"legacy_path": path, 'legacy_source_id': row['id'], 'legacy_workspace': ws.key}
    match = AGENT.match(path)
    host, role, kind, origin, session, file_path = "lavett-0.1", "note", "import", "import", "", ""
    ts = created or time.time()
    ts_basis = "legacy-created"
    capture = captured.get(path)
    if capture is not None:
        ts = float(capture["captured_at"])
        ts_basis = "legacy-capture"
        meta["legacy_event_key"] = capture["event_key"]
    if match:
        rest = match.group("rest")
        meta["legacy_sequence"] = int(match.group("seq"))
        prompt = PROMPT.match(rest)
        dialog = DIALOG.match(rest)
        file_match = FILE.match(rest)
        if prompt and not dialog:
            host, role, kind, origin = prompt.group("client"), "user", "prompt", "host-user"
            session = "legacy:" + prompt.group("session")
        elif dialog:
            host, role, kind, origin = dialog.group("client"), "user", "user_reply", "host-user"
        elif file_match:
            role, kind, origin = "file", "file_version", "import"
            file_path = unquote(file_match.group("name"))
    elif path.endswith((".md", ".txt", ".rst")) or "/" in path:
        role, kind, origin, file_path = "file", "file_version", "import", path
    return Event(key=key, ts=ts, ts_basis=ts_basis, host=host, role=role, kind=kind, origin=origin, text=text,
                 session=session, path=file_path, meta=meta)


def _line_offsets(text: str, first: int, last: int) -> tuple[int, int]:
    starts = [0] + [i + 1 for i, c in enumerate(text) if c == "\n"]
    first = max(1, min(first, len(starts)))
    last = max(first, min(last, len(starts)))
    start = starts[first - 1]
    end = starts[last] if last < len(starts) else len(text)
    return start, end


def _spool_size(ws) -> int:
    """How many prompts wait in the 0.1 spool (a count; nothing is read into this store)."""
    path = ws.dir / "capture-spool.jsonl"
    try:
        return sum(1 for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip())
    except OSError:
        return 0


def _spool(ws, store: Store) -> int:
    path = ws.dir / "capture-spool.jsonl"
    if not path.exists():
        return 0
    count = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        prompt = entry.get("prompt")
        if not isinstance(prompt, str) or sha256_hex(prompt) != entry.get("sha256"):
            continue
        event = Event(key=identity("lavett-0.1-spool", entry.get("client"), entry.get("session"), entry.get("turn"),
                                   entry.get("sha256")),
                      ts=float(entry.get("captured_at") or time.time()), ts_basis="legacy-spool",
                      host=str(entry.get("client") or "lavett-0.1"), role="user", kind="prompt", origin="host-user",
                      text=prompt, session="legacy:" + sha256_hex(str(entry.get("session")))[:16],
                      meta={"legacy": "spool"})
        if store.conn.execute("SELECT 1 FROM events WHERE key=?", (event.key,)).fetchone():
            continue
        if store.insert_event(event)[0] is not None:
            count += 1
    return count
