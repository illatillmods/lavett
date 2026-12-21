"""The local store: one SQLite database (WAL) per workspace.

Layout
------
* ``blobs`` hold exact content once (deduplicated by SHA-256, zlib-compressed
  when that helps). Nothing ever rewrites a blob's bytes.
* ``events`` are occurrences: who said or produced which blob, when, in which
  session, with which role. Repeating a text creates a new occurrence that
  points at the same blob, so occurrence identity is never lost.
* ``chunks`` (+ three FTS5 indexes over the same rows: ``chunks_fts`` keeps exact word forms, ``chunks_stem`` ranks
  whole messages with the Porter stemmer, ``chunks_tri`` matches character trigrams of any language) and ``items``/``entities``/``vectors``/``keep`` are derived
  and rebuildable from blobs and events (``lavett doctor --rebuild``). ``link_terms``
  and ``term_df`` index the items that can replace one another (a person's and the
  assistant's), with exact term counts, and ``open_terms`` the open kinds among them
  (questions, todos, issues, goals, proposals); ``item_changes`` records each change
  of an item's standing so a replay can start from any point of the history.
* ``tombstones`` keep salted identities of purged content so an import or a
  queued replay cannot revive it; they never keep erased text.

Readers never block writers (WAL). The capture worker is the normal writer;
CLI writes use short ``BEGIN IMMEDIATE`` transactions.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import sqlite3
import tempfile
import threading
import zlib
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

from lavett.util import fsync_dir, now, sha256_hex

SCHEMA_VERSION = 2
# The version of the authority rules the derived items follow; a store derived under another one is replayed once
# (``indexer.ensure_rules``). Derived data only: the schema and the sources do not change.
STATE_RULES = "2026-12-13.2"
HANDLE_PREFIX = "lv:"
STEM_INDEX = "stem_index"  # meta key: ``chunks_stem`` holds every chunk (a reader falls back to ``chunks_fts`` before)
TRIGRAM_INDEX = "trigram_index"  # meta key: ``chunks_tri`` (character trigrams) holds every chunk
HANDLE_LEN = 10

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS blobs(
  sha256 TEXT PRIMARY KEY, size INTEGER NOT NULL, codec TEXT NOT NULL, data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY,
  key TEXT NOT NULL UNIQUE,
  ts REAL NOT NULL,
  ts_basis TEXT NOT NULL DEFAULT 'capture',
  host TEXT NOT NULL,
  session TEXT NOT NULL DEFAULT '',
  turn TEXT NOT NULL DEFAULT '',
  role TEXT NOT NULL,
  kind TEXT NOT NULL,
  origin TEXT NOT NULL,
  blob TEXT,
  size INTEGER NOT NULL DEFAULT 0,
  parent INTEGER,
  path TEXT NOT NULL DEFAULT '',
  meta TEXT NOT NULL DEFAULT '{}',
  state TEXT NOT NULL DEFAULT 'live',
  indexed INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS events_ts ON events(ts, id);
CREATE INDEX IF NOT EXISTS events_chronology ON events(ts, key);
CREATE INDEX IF NOT EXISTS events_conversation ON events(host,session,ts,key);
CREATE INDEX IF NOT EXISTS events_blob ON events(blob);
CREATE INDEX IF NOT EXISTS events_session ON events(session, id);
CREATE INDEX IF NOT EXISTS events_erased_places ON events(session) WHERE instr(meta, '"erased_places"') > 0;
CREATE INDEX IF NOT EXISTS events_path ON events(path, id);
CREATE INDEX IF NOT EXISTS events_pending ON events(indexed) WHERE indexed = 0;
CREATE INDEX IF NOT EXISTS events_legacy_actions ON events(id) WHERE kind = 'legacy_action';
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY, blob TEXT NOT NULL, ord INTEGER NOT NULL,
  start INTEGER NOT NULL, end INTEGER NOT NULL, line_start INTEGER NOT NULL, line_end INTEGER NOT NULL,
  text TEXT NOT NULL, UNIQUE(blob, ord));
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  text, content='chunks', content_rowid='id', tokenize='unicode61 remove_diacritics 2');
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text); END;
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_stem USING fts5(
  text, content='chunks', content_rowid='id', tokenize='porter unicode61 remove_diacritics 2');
CREATE TRIGGER IF NOT EXISTS chunks_stem_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_stem(rowid, text) VALUES (new.id, new.text); END;
CREATE TRIGGER IF NOT EXISTS chunks_stem_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_stem(chunks_stem, rowid, text) VALUES ('delete', old.id, old.text); END;
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_tri USING fts5(
  text, content='chunks', content_rowid='id', tokenize='trigram remove_diacritics 1');
CREATE TRIGGER IF NOT EXISTS chunks_tri_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_tri(rowid, text) VALUES (new.id, new.text); END;
CREATE TRIGGER IF NOT EXISTS chunks_tri_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_tri(chunks_tri, rowid, text) VALUES ('delete', old.id, old.text); END;
CREATE TABLE IF NOT EXISTS items(
  id INTEGER PRIMARY KEY, event INTEGER NOT NULL, kind TEXT NOT NULL, authority TEXT NOT NULL,
  subject TEXT NOT NULL DEFAULT '', value TEXT NOT NULL DEFAULT '', rejected TEXT NOT NULL DEFAULT '',
  text TEXT NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL, line INTEGER NOT NULL,
  status TEXT NOT NULL DEFAULT 'current', superseded_by INTEGER, reason TEXT NOT NULL DEFAULT '',
  ts REAL NOT NULL, terms TEXT NOT NULL DEFAULT '');
CREATE INDEX IF NOT EXISTS items_event ON items(event);
CREATE INDEX IF NOT EXISTS items_subject ON items(subject);
CREATE INDEX IF NOT EXISTS items_status ON items(status, kind);
CREATE INDEX IF NOT EXISTS items_superseded ON items(superseded_by) WHERE superseded_by IS NOT NULL;
CREATE TABLE IF NOT EXISTS item_terms(term TEXT NOT NULL, item INTEGER NOT NULL, PRIMARY KEY(term, item)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS items_kind_status_ts ON items(kind, status, ts);
CREATE TABLE IF NOT EXISTS link_terms(term TEXT NOT NULL, item INTEGER NOT NULL, PRIMARY KEY(term, item)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS open_terms(term TEXT NOT NULL, item INTEGER NOT NULL, PRIMARY KEY(term, item)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS term_df(term TEXT PRIMARY KEY, n INTEGER NOT NULL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS item_changes(id INTEGER PRIMARY KEY, item INTEGER NOT NULL, by INTEGER NOT NULL,
  status TEXT NOT NULL, superseded_by INTEGER, reason TEXT NOT NULL DEFAULT '');
CREATE INDEX IF NOT EXISTS item_changes_by ON item_changes(by);
CREATE TABLE IF NOT EXISTS entities(
  id INTEGER PRIMARY KEY, norm TEXT NOT NULL UNIQUE, name TEXT NOT NULL, kind TEXT NOT NULL,
  first_ts REAL NOT NULL, last_ts REAL NOT NULL, count INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS aliases(
  alias TEXT NOT NULL, entity INTEGER NOT NULL, event INTEGER, PRIMARY KEY(alias, entity)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS mentions(entity INTEGER NOT NULL, chunk INTEGER NOT NULL,
  PRIMARY KEY(entity, chunk)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS mentions_chunk ON mentions(chunk);
CREATE TABLE IF NOT EXISTS vectors(chunk INTEGER PRIMARY KEY, model TEXT NOT NULL, dim INTEGER NOT NULL,
  data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS keep(chunk INTEGER PRIMARY KEY, model TEXT NOT NULL, data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS retracted_spans(event INTEGER NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL,
  ts REAL NOT NULL, reason TEXT NOT NULL DEFAULT '', PRIMARY KEY(event, start, end)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS tombstones(digest TEXT PRIMARY KEY, kind TEXT NOT NULL, ts REAL NOT NULL,
  note TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS cache(key TEXT PRIMARY KEY, scope TEXT NOT NULL, rev INTEGER NOT NULL,
  value TEXT NOT NULL, ts REAL NOT NULL);
CREATE TABLE IF NOT EXISTS work(
  id INTEGER PRIMARY KEY, kind TEXT NOT NULL DEFAULT 'task', event INTEGER NOT NULL, session TEXT NOT NULL,
  terms TEXT NOT NULL,
  answer_event INTEGER, files TEXT NOT NULL DEFAULT '[]', checks TEXT NOT NULL DEFAULT '[]',
  status TEXT NOT NULL, ts REAL NOT NULL);
CREATE TABLE IF NOT EXISTS work_sources(
  work INTEGER NOT NULL, event INTEGER NOT NULL, PRIMARY KEY(work,event)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS work_sources_event ON work_sources(event);
CREATE TRIGGER IF NOT EXISTS work_clear AFTER DELETE ON work BEGIN
  DELETE FROM work_sources WHERE work=old.id; END;
CREATE TRIGGER IF NOT EXISTS work_retire AFTER UPDATE OF state ON events WHEN new.state != 'live' BEGIN
  DELETE FROM work WHERE id IN (SELECT work FROM work_sources WHERE event=new.id)
    OR event=new.id OR answer_event=new.id;
  DELETE FROM cache WHERE scope='answer'; END;
CREATE TRIGGER IF NOT EXISTS work_hide AFTER INSERT ON retracted_spans BEGIN
  DELETE FROM work WHERE id IN (SELECT work FROM work_sources WHERE event=new.event)
    OR event=new.event OR answer_event=new.event;
  DELETE FROM cache WHERE scope='answer'; END;
CREATE TRIGGER IF NOT EXISTS vector_insert AFTER INSERT ON vectors BEGIN
  INSERT INTO meta VALUES('vector_generation','1') ON CONFLICT(key) DO UPDATE SET value=value+1; END;
CREATE TRIGGER IF NOT EXISTS vector_delete AFTER DELETE ON vectors BEGIN
  INSERT INTO meta VALUES('vector_generation','1') ON CONFLICT(key) DO UPDATE SET value=value+1; END;
CREATE TRIGGER IF NOT EXISTS vector_update AFTER UPDATE ON vectors BEGIN
  INSERT INTO meta VALUES('vector_generation','1') ON CONFLICT(key) DO UPDATE SET value=value+1; END;
CREATE TABLE IF NOT EXISTS metrics(
  id INTEGER PRIMARY KEY, ts REAL NOT NULL, session TEXT NOT NULL DEFAULT '', name TEXT NOT NULL,
  value REAL NOT NULL, unit TEXT NOT NULL, basis TEXT NOT NULL, meta TEXT NOT NULL DEFAULT '{}');
CREATE INDEX IF NOT EXISTS metrics_name ON metrics(name, ts);
CREATE TABLE IF NOT EXISTS transcripts(path TEXT PRIMARY KEY, offset INTEGER NOT NULL, session TEXT NOT NULL,
  host TEXT NOT NULL, ts REAL NOT NULL);
"""

LIVE = "live"
RETRACTED = "retracted"
PURGED = "purged"
ROLES = ("user", "assistant", "tool", "system", "file", "note")
LINKING_ROLES = ("user", "note", "assistant")  # roles whose statements can replace or be replaced (state.LINKING)

# An earlier erasure can hide the evidence that replaced a surviving claim.
# Withhold Current and automatic capture in that store. Exact reads and manual
# writes remain available. No other workspace inherits the restriction.
UNCHECKED = ("Earlier decisions they may have replaced cannot be known, so current-state views are withheld for this "
             "workspace. Exact sources remain searchable.")
EARLIER_BUILD = ("message(s) were permanently erased from this workspace by an earlier build, before erasures were "
                 "checked.")
EARLIER_IMPORT = ("This workspace imported an export under an earlier build, which did not carry over whether the "
                  "exported store's erasures had been checked.")
# Meta key: every erasure in this store has gone through the pass before an erasure, since the store was created
# or since an upgrade assessed what earlier builds had done to it (``Store.settle_erasure_history``). The first
# build that assessed stores had no such key and is known by its rules version.
ERASURES_CHECKED = "erasures_checked"
ERASURE_CHECKS = 'erasure_checks'
ERASURE_CHECKS_VERSION = '2026-12-19'
_ASSESSED_BY_RULES = "2026-11-26.3"
CAPTURE_REFUSED = ("Nothing is captured automatically for this workspace either: a capture could be a copy of "
                   "something erased, and nothing kept here could recognise it. What you add yourself "
                   "(`lavett add`, `lavett ingest`) is stored.")


# The tables of this schema: a database that holds others and no schema version of ours is someone else's.
_OWN_TABLES = frozenset(re.findall(r"CREATE (?:VIRTUAL )?TABLE IF NOT EXISTS (\w+)", SCHEMA))


class StoreError(RuntimeError):
    pass


class SchemaTooNew(StoreError):
    pass


@dataclass
class Event:
    """One occurrence, as committed or as queued."""

    key: str
    ts: float
    host: str
    role: str
    kind: str
    origin: str
    text: str | None = None
    raw: bytes | None = None  # original bytes when they differ from the UTF-8 text (files)
    session: str = ""
    turn: str = ""
    path: str = ""
    parent_key: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    ts_basis: str = "capture"
    id: int | None = None
    blob: str | None = None
    state: str = LIVE

    @property
    def handle(self) -> str:
        return HANDLE_PREFIX + self.key[:HANDLE_LEN]

    def to_record(self) -> dict[str, Any]:
        record = {"key": self.key, "ts": self.ts, "ts_basis": self.ts_basis, "host": self.host, "role": self.role,
                  "kind": self.kind, "origin": self.origin, "session": self.session, "turn": self.turn,
                  "path": self.path, "parent_key": self.parent_key, "meta": self.meta, "text": self.text}
        if self.raw is not None:
            import base64

            record["raw_b64"] = base64.b64encode(self.raw).decode("ascii")
        return record

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "Event":
        raw = None
        if record.get("raw_b64"):
            import base64

            raw = base64.b64decode(record["raw_b64"])
        return cls(key=str(record["key"]), ts=float(record["ts"]), host=str(record.get("host") or "unknown"),
                   role=str(record["role"]), kind=str(record["kind"]), origin=str(record.get("origin") or "unknown"),
                   text=record.get("text"), raw=raw, session=str(record.get("session") or ""),
                   turn=str(record.get("turn") or ""), path=str(record.get("path") or ""),
                   parent_key=str(record.get("parent_key") or ""), meta=dict(record.get("meta") or {}),
                   ts_basis=str(record.get("ts_basis") or "capture"))


def encode_blob(data: bytes) -> tuple[str, bytes]:
    if len(data) < 256:
        return "raw", data
    packed = zlib.compress(data, 6)
    return ("zlib", packed) if len(packed) < len(data) * 0.95 else ("raw", data)


def decode_blob(codec: str, data: bytes) -> bytes:
    if codec == "raw":
        return bytes(data)
    if codec == "zlib":
        return zlib.decompress(data)
    raise StoreError(f"unknown blob codec {codec!r}")


class Store:
    """A connection to one workspace store."""

    def __init__(self, path: str | os.PathLike[str], *, readonly: bool = False, create: bool = True):
        self.path = Path(path)
        self.lock = threading.RLock()
        self.behind = False
        self.readonly = readonly
        if readonly:
            if not self.path.exists():
                raise FileNotFoundError(str(self.path))
            self.conn = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True, timeout=5,
                                        check_same_thread=False)
            self.conn.execute("PRAGMA query_only=1")
        else:
            if not create and not self.path.exists():
                raise FileNotFoundError(str(self.path))
            if str(self.path) != ":memory:":
                self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                if not self.path.exists():
                    self._publish_empty()
            selected = str(self.path) if str(self.path) == ":memory:" else self.path.resolve().as_uri() + "?mode=rw"
            self.conn = sqlite3.connect(selected, uri=str(self.path) != ":memory:", timeout=10,
                                        isolation_level=None, check_same_thread=False)
            try:
                self._refuse_foreign()  # before anything is written, the journal mode included
            except BaseException:
                self.conn.close()
                raise
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.execute("PRAGMA secure_delete=ON")
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.conn.execute("PRAGMA foreign_keys=OFF")
        try:
            if not readonly:
                self._migrate()
            else:
                version = self.meta("schema_version")
                if version is None:
                    raise StoreError("not a Lavett store (no schema version)")
                if int(version) > SCHEMA_VERSION:
                    raise SchemaTooNew(f"store schema {version} is newer than this Lavett ({SCHEMA_VERSION}); "
                                       "update Lavett")
        except BaseException:
            self.conn.close()
            raise

    # ------------------------------------------------------------------ lifecycle
    def _publish_empty(self) -> None:
        """Expose a new database only once its complete empty schema can be read.

        Hook policy must never mistake a partly initialized file for an
        unreadable old store and refuse the next capture. An existing winner
        is never replaced, including a foreign or legacy database.
        """
        fd, name = tempfile.mkstemp(prefix=".lavett-init-", dir=self.path.parent)
        os.close(fd)
        temporary = Path(name)
        try:
            with Store(":memory:") as seed:
                target = sqlite3.connect(temporary)
                try:
                    seed.conn.backup(target)
                finally:
                    target.close()
            with temporary.open("r+b") as stream:
                os.fsync(stream.fileno())
            try:
                if os.name == "nt":
                    os.rename(temporary, self.path)  # Windows rename refuses an existing destination
                else:
                    os.link(temporary, self.path)  # atomic no-replace publication on POSIX
            except FileExistsError:
                pass  # another creator won; the normal foreign/schema checks still apply
            fsync_dir(self.path.parent)
        finally:
            temporary.unlink(missing_ok=True)

    def close(self) -> None:
        try:
            self.conn.close()
        except sqlite3.Error:
            pass

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _refuse_foreign(self) -> None:
        """Another program's database (a Lavett 0.1 `memory.sqlite`, for one) is not made into a store: it holds
        tables that are not this schema's and no schema version of ours. Nothing is written into it."""
        existing = {r[0] for r in self.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        version = self.conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone() \
            if "meta" in existing else None
        foreign = sorted(name for name in existing - _OWN_TABLES if not name.startswith(("sqlite_", "chunks_fts", "chunks_stem", "chunks_tri")))
        if version is None and foreign:
            raise StoreError(f"{self.path} is not a store of this Lavett (it has tables such as "
                             f"{', '.join(foreign[:3])}); it was left unchanged. A Lavett 0.1 database is "
                             "imported with `lavett migrate`, never opened in place.")

    def _migrate(self) -> None:
        existing = {r[0] for r in self.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        version = self.meta("schema_version") if "meta" in existing else None
        if version is not None and int(version) > SCHEMA_VERSION:
            raise SchemaTooNew(f"store schema {version} is newer than this Lavett ({SCHEMA_VERSION}); update Lavett")
        # executescript commits first; the DDL is idempotent, so it runs on its own.
        self.conn.executescript("BEGIN IMMEDIATE;" + SCHEMA + "COMMIT;")
        with self.write():
            if not self.meta("work_bindings"):
                # Legacy rows copied tool commands without retaining the source identity.
                self.conn.execute("DELETE FROM work WHERE kind='task'")
                self.conn.execute("UPDATE work SET status='unverified' WHERE kind='contract' AND status='accepted'")
                self.conn.execute("DELETE FROM cache WHERE scope='answer'")
                self.set_meta("work_bindings", "1")
            if self.meta(STEM_INDEX) is None:
                # (a store from before the stemmed message index: built once from the chunks it already has)
                self.conn.execute("INSERT INTO chunks_stem(chunks_stem) VALUES('rebuild')")
                self.set_meta(STEM_INDEX, "1")
            if self.meta(TRIGRAM_INDEX) is None:
                # (likewise the character index: words of any language, compounds and inflections, by their parts)
                self.conn.execute("INSERT INTO chunks_tri(chunks_tri) VALUES('rebuild')")
                self.set_meta(TRIGRAM_INDEX, "1")
            if self.meta("schema_version") is None:
                self.set_meta("schema_version", str(SCHEMA_VERSION))
                self.set_meta("store_id", secrets.token_hex(16))
                self.set_meta("salt", secrets.token_hex(16))
                self.set_meta("created", str(now()))
                self.set_meta("rev", "0")
                self.set_meta("state_rules", STATE_RULES)
                self.set_meta(ERASURES_CHECKED, "1")
                self.set_meta(ERASURE_CHECKS, ERASURE_CHECKS_VERSION)
            # Schema 2 separates the corrected capture/typed-erasure guards from
            # the earlier preview. Assess before stamping it, so its reader can
            # never silently bless an erasure done under the incomplete guards.
            self.settle_erasure_history()
            self.set_meta('schema_version', str(SCHEMA_VERSION))

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        """One IMMEDIATE transaction (re-entrant: nested calls join the outer one)."""
        with self.lock:
            with self._transaction() as conn:
                yield conn

    @contextmanager
    def _transaction(self):
        if self.readonly:
            raise StoreError("store opened read-only")
        if self.conn.in_transaction:
            yield self.conn
            return
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
            self.conn.execute("COMMIT")
        except BaseException:
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
            raise

    # ------------------------------------------------------------------ meta/settings
    def meta(self, key: str, default: str | None = None) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute("INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                          (key, value))

    def rev(self) -> int:
        return int(self.meta("rev", "0") or 0)

    def bump_rev(self) -> int:
        value = self.rev() + 1
        self.set_meta("rev", str(value))
        return value

    def withheld(self) -> dict | None:
        """Why this store's earlier erasures cannot be vouched for, or None (see the note above ``UNCHECKED``).

        The mark is written when a store is migrated, imported into or upgraded; a read that comes before the
        upgrade (a hook's policy or packet, ``lavett current``) is told the same, so nothing the upgrade will
        withhold is shown as current, or captured, in between."""
        value = self.meta("current_withheld")
        if value:
            return json.loads(value)
        return self.unchecked_history()

    def unchecked_history(self) -> dict | None:
        """Why a store last derived by an earlier build cannot vouch for its current state, or None.

        Older versions could erase a replacement without checking for a revived
        claim. Their exports could also omit both erased rows and the marker
        that withheld Current in the originating store.
        """
        assessed = self.meta(ERASURES_CHECKED) or self.meta('state_rules') == _ASSESSED_BY_RULES
        if assessed and self.meta(ERASURE_CHECKS) == ERASURE_CHECKS_VERSION:
            return None
        roles = ",".join("?" * len(LINKING_ROLES))
        erased = self.conn.execute(f"SELECT count(*) FROM events WHERE state='purged' AND role IN ({roles})",
                                   LINKING_ROLES).fetchone()[0]
        if not assessed:
            if erased:
                return {"reason": "earlier-erasure", "purged": erased, "message": f"{erased} {EARLIER_BUILD} {UNCHECKED}"}
            if self.meta("last_import"):
                return {"reason": "earlier-import", "purged": 0, "message": f"{EARLIER_IMPORT} {UNCHECKED}"}
        if self.meta(ERASURE_CHECKS) != ERASURE_CHECKS_VERSION and (erased or self.meta('last_import') or
                int(self.meta('erasures', '0') or 0) or self.conn.execute('SELECT 1 FROM tombstones LIMIT 1').fetchone()):
            return {'reason': 'earlier-erasure-checks', 'purged': erased,
                    'message': 'This preview store has erasures or imported history from before the corrected '
                               'capture, typed-erasure and legacy-action checks. Their authority cannot be proved. ' + UNCHECKED}
        return None

    def settle_erasure_history(self) -> None:
        """At an upgrade or a rebuild, inside its write transaction: write the mark if an earlier build left this
        store with erasures it cannot vouch for, and record that the question has been settled. From then on every
        erasure here is checked, so a later change of the authority rules does not raise it again."""
        unchecked = self.unchecked_history()
        if unchecked and not self.meta("current_withheld"):
            self.set_meta("current_withheld", json.dumps(unchecked))
        self.set_meta(ERASURES_CHECKED, "1")
        self.set_meta(ERASURE_CHECKS, ERASURE_CHECKS_VERSION)

    @property
    def salt(self) -> str:
        return self.meta("salt") or ""

    # ------------------------------------------------------------------ blobs
    def put_blob(self, data: bytes) -> tuple[str, bool]:
        digest = sha256_hex(data)
        if self.conn.execute("SELECT 1 FROM blobs WHERE sha256=?", (digest,)).fetchone():
            return digest, False
        codec, packed = encode_blob(data)
        self.conn.execute("INSERT INTO blobs(sha256,size,codec,data) VALUES(?,?,?,?)",
                          (digest, len(data), codec, packed))
        return digest, True

    def blob_bytes(self, digest: str) -> bytes | None:
        row = self.conn.execute("SELECT codec, data FROM blobs WHERE sha256=?", (digest,)).fetchone()
        if row is None:
            return None
        data = decode_blob(row["codec"], row["data"])
        if sha256_hex(data) != digest:
            raise StoreError(f"blob {digest[:12]} failed its SHA-256 check")
        return data

    def blob_text(self, digest: str) -> str | None:
        data = self.blob_bytes(digest)
        return None if data is None else data.decode("utf-8", errors="strict")

    # ------------------------------------------------------------------ tombstones
    @staticmethod
    def tomb_digest(value: str) -> str:
        """A portable identity of purged content (never the content): survives export and import."""
        return sha256_hex("lavett-tombstone/1\0" + value)

    def is_tombstoned(self, *, key: str | None = None, blob: str | None = None) -> bool:
        digests = [self.tomb_digest("event:" + key)] if key else []
        if blob:
            digests.append(self.tomb_digest("blob:" + blob))
        if not digests:
            return False
        marks = ",".join("?" * len(digests))
        return self.conn.execute(f"SELECT 1 FROM tombstones WHERE digest IN ({marks})", digests).fetchone() is not None

    def add_tombstone(self, kind: str, value: str, note: str = "") -> None:
        self.conn.execute("INSERT OR IGNORE INTO tombstones(digest,kind,ts,note) VALUES(?,?,?,?)",
                          (self.tomb_digest(f"{kind}:{value}"), kind, now(), note))

    # ------------------------------------------------------------------ events
    def insert_event(self, event: Event) -> tuple[int | None, bool]:
        """Insert one occurrence; returns (id, inserted). Refuses tombstoned identities."""
        row = self.conn.execute("SELECT id, state FROM events WHERE key=?", (event.key,)).fetchone()
        if row is not None:
            return (None, False) if row["state"] == PURGED else (int(row[0]), False)
        data: bytes | None = None
        if event.text is not None:
            data = event.text.encode("utf-8")
        blob = sha256_hex(data) if data is not None else None
        if self.is_tombstoned(key=event.key, blob=blob) or (
                event.raw is not None and self.is_tombstoned(blob=sha256_hex(event.raw))):
            return None, False
        new_blob = False
        if data is not None:
            blob, new_blob = self.put_blob(data)
        meta = dict(event.meta)
        meta.setdefault("ingested_at", now())
        if event.raw is not None and (data is None or event.raw != data):
            raw_digest, _ = self.put_blob(event.raw)
            meta["raw_sha256"] = raw_digest
            meta["raw_size"] = len(event.raw)
        parent = None
        if event.parent_key:
            found = self.conn.execute("SELECT id FROM events WHERE key=?", (event.parent_key,)).fetchone()
            parent = int(found[0]) if found else None
            if parent is None:
                meta["parent_key"] = event.parent_key
        cursor = self.conn.execute(
            "INSERT INTO events(key,ts,ts_basis,host,session,turn,role,kind,origin,blob,size,parent,path,meta,state)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (event.key, event.ts, event.ts_basis, event.host, event.session, event.turn, event.role, event.kind,
             event.origin, blob, len(data) if data is not None else 0, parent, event.path,
             json.dumps(meta, ensure_ascii=False, sort_keys=True), event.state))
        event.id = int(cursor.lastrowid)
        event.blob = blob
        return event.id, new_blob

    def event(self, ref: int | str) -> sqlite3.Row | None:
        if isinstance(ref, int):
            return self.conn.execute("SELECT * FROM events WHERE id=?", (ref,)).fetchone()
        return self.resolve(ref)

    def resolve(self, handle: str) -> sqlite3.Row | None:
        """An event by handle (``lv:<key prefix>[#L..]``), full key, or numeric id."""
        value = handle.strip()
        if "#" in value:
            parse_lines(value)
        is_handle = value.startswith(HANDLE_PREFIX)
        if is_handle:
            value = value[len(HANDLE_PREFIX):]
        value = value.split("#", 1)[0]
        # A bare number (or e123) is an event id. After "lv:" it is the start of a key, also when that start
        # happens to be all digits (about one handle in seventeen): it used to be looked up as an id and not found.
        if not is_handle:
            if value.startswith("e") and value[1:].isdigit():
                value = value[1:]
            if value.isdigit() and len(value) < 10:
                return self.conn.execute("SELECT * FROM events WHERE id=?", (int(value),)).fetchone()
        value = value.lower()
        if is_handle and len(value) < 6:
            return None
        if not value or any(c not in "0123456789abcdef" for c in value):
            return None
        rows = self.conn.execute("SELECT * FROM events WHERE key >= ? AND key < ? LIMIT 2",
                                 (value, value + "g")).fetchall()
        if len(rows) > 1:
            raise StoreError(f"handle {handle!r} is ambiguous; use more characters")
        return rows[0] if rows else None

    def event_text(self, row: sqlite3.Row) -> str | None:
        if row is None or not row["blob"]:
            return None
        return self.blob_text(row["blob"])

    def live_events_for_blob(self, blob: str) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM events WHERE blob=? AND state='live' ORDER BY ts, id",
                                 (blob,)).fetchall()

    def retracted_ranges(self, event_id: int) -> list[tuple[int, int]]:
        return [(r[0], r[1]) for r in self.conn.execute(
            "SELECT start, end FROM retracted_spans WHERE event=? ORDER BY start", (event_id,))]

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for name, sql in (("events", "SELECT count(*) FROM events"),
                          ("live", "SELECT count(*) FROM events WHERE state='live'"),
                          ("retracted", "SELECT count(*) FROM events WHERE state='retracted'"),
                          ("purged", "SELECT count(*) FROM events WHERE state='purged'"),
                          ("blobs", "SELECT count(*) FROM blobs"),
                          ("chunks", "SELECT count(*) FROM chunks"),
                          ("items", "SELECT count(*) FROM items"),
                          ("current_items", "SELECT count(*) FROM items WHERE status IN ('current','open')"),
                          ("entities", "SELECT count(*) FROM entities"),
                          ("vectors", "SELECT count(*) FROM vectors"),
                          ("tombstones", "SELECT count(*) FROM tombstones"),
                          ("pending_index", "SELECT count(*) FROM events WHERE indexed=0 AND state='live'")):
            out[name] = int(self.conn.execute(sql).fetchone()[0])
        row = self.conn.execute("SELECT coalesce(sum(size),0), coalesce(sum(length(data)),0) FROM blobs").fetchone()
        out["content_bytes"] = int(row[0])
        out["stored_bytes"] = int(row[1])
        return out

    def by_role(self) -> dict[str, int]:
        return {r[0]: int(r[1]) for r in self.conn.execute(
            "SELECT role || ':' || kind, count(*) FROM events WHERE state='live' GROUP BY 1 ORDER BY 1")}

    # ------------------------------------------------------------------ cache
    def cache_get(self, key: str, *, rev: int | None = None) -> Any:
        row = self.conn.execute("SELECT rev, value FROM cache WHERE key=?", (key,)).fetchone()
        if row is None or (rev is not None and int(row["rev"]) != rev):
            return None
        return json.loads(row["value"])

    def cache_put(self, key: str, value: Any, *, scope: str, rev: int) -> None:
        self.conn.execute("INSERT INTO cache(key,scope,rev,value,ts) VALUES(?,?,?,?,?) ON CONFLICT(key) DO UPDATE SET "
                          "scope=excluded.scope, rev=excluded.rev, value=excluded.value, ts=excluded.ts",
                          (key, scope, rev, json.dumps(value, ensure_ascii=False), now()))

    # ------------------------------------------------------------------ metrics
    def metric(self, name: str, value: float, *, unit: str, basis: str, session: str = "",
               meta: dict[str, Any] | None = None, ts: float | None = None) -> None:
        self.conn.execute("INSERT INTO metrics(ts,session,name,value,unit,basis,meta) VALUES(?,?,?,?,?,?,?)",
                          (ts if ts is not None else now(), session, name, float(value), unit, basis,
                           json.dumps(meta or {}, sort_keys=True)))


def handle_for(key: str, line_start: int | None = None, line_end: int | None = None) -> str:
    base = HANDLE_PREFIX + key[:HANDLE_LEN]
    if line_start:
        return f"{base}#L{line_start}" + (f"-{line_end}" if line_end and line_end != line_start else "")
    return base


def parse_lines(handle: str) -> tuple[int | None, int | None]:
    if "#" not in handle:
        return None, None
    match = re.fullmatch(r"[^#]+#L([1-9]\d*)(?:-L?([1-9]\d*))?", handle)
    if not match:
        raise StoreError("invalid line address")
    first = int(match[1])
    last = int(match[2] or first)
    if last < first:
        raise StoreError("reversed line range")
    return first, last


def iter_rows(conn: sqlite3.Connection, sql: str, params: Iterable[Any] = ()) -> Iterator[sqlite3.Row]:
    cursor = conn.execute(sql, tuple(params))
    while True:
        rows = cursor.fetchmany(500)
        if not rows:
            return
        yield from rows
