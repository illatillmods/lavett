"""The Python API. The CLI, MCP server and inspector are thin layers over this class.

    from lavett import Lavett
    memory = Lavett("~/code/project")          # that project's workspace memory
    memory.add("We deploy on Fridays only.")   # an explicit note (yours)
    print(memory.packet("when do we deploy?").text)
    print(memory.source("lv:1a2b3c4d5e#L1")["text"])
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
from contextlib import contextmanager
from copy import copy
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable

from lavett import capture, files, indexer, snapshot
from lavett.capture import Workspace
from lavett.packet import PacketBuilder
from lavett.retrieval import Retriever
from lavett.store import Event, Store, StoreError, handle_for, parse_lines
from lavett.state import conflicts as _conflicts
from lavett.util import IDENTITY_FILE, data_home, human_bytes, identity, iso, sha256_hex


class Lavett:
    def __init__(self, workspace: str | os.PathLike[str] | None = None, *, home: str | os.PathLike[str] | None = None,
                 db: str | os.PathLike[str] | None = None, semantic: bool | None = None):
        self.home = Path(home).expanduser() if home else data_home()
        if workspace is not None and Path(workspace).is_file():
            # (0.1's ``LavettMemory(db_path)`` took a database file here: said plainly, never guessed at)
            raise ValueError(f"{workspace} is a file: Lavett opens a workspace directory (Lavett.open(db) binds one "
                             "database file; a Lavett 0.1 database is imported with `lavett migrate`)")
        self.ws = Workspace.at(workspace or os.getcwd(), home=self.home)
        self._db = Path(db) if db else None
        self._store: Store | None = None
        self._writer = threading.RLock()
        self._reading = False
        self._semantic = semantic
        self._models = None

    # ------------------------------------------------------------------ lifecycle
    @classmethod
    def open(cls, db: str | os.PathLike[str], **kwargs) -> "Lavett":
        """A Lavett bound to one database file (tests, tools)."""
        return cls(kwargs.pop("workspace", None), db=db, **kwargs)

    for_workspace = classmethod(lambda cls, path, **kw: cls(path, **kw))

    @property
    def db_path(self) -> Path:
        return self._db or self.ws.db_path

    def _manages_workspace(self) -> bool:
        if self._db is None:
            return True
        return (self._db.parent.resolve() / self._db.name) == (self.ws.dir.resolve() / self.ws.db_path.name)

    def _is_managed_alias(self) -> bool:
        if self._manages_workspace():
            return False
        coordinate = self.db_path.parent.resolve() / self.db_path.name
        path = coordinate.resolve()
        workspaces_dir = self.ws.dir.parent.resolve()
        if path == self.ws.db_path.resolve() or any(
                candidate.name == self.ws.db_path.name and
                (candidate.parent.parent == workspaces_dir or (candidate.parent / IDENTITY_FILE).is_file())
                for candidate in (coordinate, path)):
            return True
        try:
            return path.stat().st_nlink > 1
        except FileNotFoundError:
            return False

    @property
    def store(self) -> Store:
        if self._store is None:
            if self._manages_workspace():
                self.ws.ensure()
            self._store = Store(self.db_path)
            self._store.workspace = self.ws
        return self._store

    def close(self) -> None:
        if self._store is not None:
            self._store.close()
            self._store = None
            self._models = None

    def __enter__(self) -> "Lavett":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def config(self) -> dict[str, Any]:
        config = self.ws.config()
        if self._semantic is False:  # Lavett(..., semantic=False): no optional model at all
            config = {**config, "semantic": "off", "rerank": "off", "decide_model": "off"}
        return config

    @property
    def models(self):
        """The optional local models this configuration allows (each loads on first use, or never)."""
        if self._models is None:
            from lavett.models import Models

            self._models = Models(self.config(), self.home)
        return self._models

    def retriever(self, *, full: bool = False) -> Retriever:
        """The same retriever the hooks use: lexical first, the configured models only when a search needs them."""
        self._heed_erasures()
        retriever = Retriever(self.store, models=self.models)
        retriever.trigram = bool(self.config()["recall"].get("trigram", True))
        return retriever

    def _heed_erasures(self) -> None:
        """Something was erased from this store since this process last looked (here or by another Lavett
        process): nothing memoized from its text may be kept."""
        seen = self.store.meta("erasures", "0")
        if seen != getattr(self, "_erasures_seen", None):
            if getattr(self, "_erasures_seen", None) is not None:
                from lavett.util import forget_cached_text

                forget_cached_text()
            self._erasures_seen = seen

    @contextmanager
    def _read(self):
        """One generation per request. Never share cursors, query state or a writer transaction."""
        if self._reading:
            yield self
            return
        if not self.db_path.exists():
            with self._writer:
                if str(self.db_path) == ":memory:":
                    view = copy(self)
                    view._store, view._reading = self.store, True
                    yield view
                    return
                self.store  # initialize the workspace once
        managed = self._manages_workspace()
        waiting = managed and capture.backlog(self.ws)
        with Store(self.db_path, readonly=True) as snapshot:
            snapshot.workspace = self.ws
            snapshot.conn.execute("BEGIN")
            snapshot.rev()
            snapshot.behind = waiting or managed and (
                capture.backlog(self.ws) or bool(capture.refusal(self.ws)))
            view = copy(self)
            view._reading, view._store, view._models = True, snapshot, None
            view._heed_erasures()
            self._erasures_seen = view._erasures_seen
            yield view

    def acknowledge(self, host, session, received):
        """For a client that observed the exact text. Native hook generation alone does not confirm delivery."""
        from lavett.hook import acknowledge
        ws = Workspace(self.ws.root, self.home, host)
        return acknowledge(ws, session, received)

    def receipt(self, handle):
        from lavett.receipts import issue
        return issue(self, handle)

    def verify_receipt(self, receipt):
        from lavett.receipts import verify
        return verify(self, receipt)

    def recover(self, handle: str, **kwargs):
        from lavett.recover import query
        return query(self, handle, **kwargs)

    def turns(self, query: str, *, method: str = "turn", budget: int = 900):
        """Whole, dated messages. Explicit historical lookup only."""
        from lavett.turns import select
        return select(self.store, query, method=method, budget=budget)

    def lookup(self, query: str, *, limit: int = 10, budget: int | None = None):
        """Search and simulate a new prompt over one committed revision."""
        policy = capture.policy(self.ws)
        cfg = self.config()["recall"]
        allowed = policy.recall and cfg.get("inject", True)
        result = self.search(query, limit=limit).as_dict()
        preview = self.packet(query, mode="prompt", budget=budget).as_dict() if allowed else {
            "text": "", "bypass": policy.reason or "injection off"}
        return {"search": result, "preview": preview, "revision": self.store.rev(),
                "withheld": indexer.current_withheld(self.store), "simulation": "new prompt without session, delivery or brief state"}

    def sync(self) -> dict[str, Any]:
        """Commit queued captures now (normally the background worker does this)."""
        if not self._manages_workspace():
            return capture.DrainReport().as_dict()
        indexer.ensure_rules(self.store)
        report = capture.drain(self.ws, store=self.store)
        return report.as_dict()

    # ------------------------------------------------------------------ writing
    def _insert(self, event: Event) -> tuple[int | None, str]:
        indexer.ensure_rules(self.store)
        with self.store.write():
            event_id, new_blob = self.store.insert_event(event)
            if event_id is not None and new_blob is not None:
                row = self.store.conn.execute("SELECT indexed FROM events WHERE id=?", (event_id,)).fetchone()
                if row is not None and not row[0]:
                    indexer.index_event(self.store, event_id, new_blob=new_blob)
                self.store.bump_rev()
        return event_id, handle_for(event.key)

    def add(self, text: str, *, title: str = "", origin: str = "api") -> dict[str, Any]:
        """Store an explicit note as the user's own words (indexed immediately)."""
        if not text or not text.strip():
            raise ValueError("nothing to add")
        text, notes = capture.redact(text) if self.config()["capture"].get("redact_secrets", True) else (text, [])
        title = capture.redact(title)[0]
        meta = {"title": title} if title else {}
        if notes:
            meta["redactions"] = notes
        event = Event(key=identity("note", sha256_hex(text), time.time_ns()), ts=time.time(), host="cli",
                      role="note", kind="note", origin=origin, text=text, path=title, meta=meta)
        event_id, handle = self._insert(event)
        return {"handle": handle, "stored": event_id is not None, "redactions": len(notes)}

    def record(self, subject: str, value: str | None = None, *, scope: Iterable[str] = (),
               effective_from: float | None = None, effective_until: float | None = None,
               condition: str | None = None, replaces: Iterable[str] = (), origin: str = "api") -> dict[str, Any]:
        """Record a typed decision of the person's (``lavett.validity``): ``scope`` as DIMENSION=VALUE[,VALUE],
        ``condition`` as SWITCH=on|off, ``replaces`` the handles of the typed decisions it changes (inside their
        region only). Without ``value`` it withdraws them there. Indexed and applicable immediately."""
        from lavett import validity

        indexer.ensure_rules(self.store)
        with self.store.write():
            event = validity.record(self.store, subject, value, scope=validity.parse_scope(scope),
                                    begin=effective_from, end=effective_until, condition=condition,
                                    replaces=list(replaces), origin=origin)
            event_id, handle = self._insert(event)
        return {"handle": handle, "stored": event_id is not None, "text": event.text}

    def applicable(self, subject: str, *, scope: Iterable[str] = (), at: float | None = None,
                   known_at: float | None = None, switches: dict[str, str | None] | None = None) -> dict[str, Any]:
        """What the person's typed decisions say for ``subject`` in one cell of their scope (DIMENSION=VALUE each),
        at ``at`` as known at ``known_at`` (both now by default). A switch left out of ``switches`` is unknown."""
        from lavett import validity

        withheld = indexer.current_withheld(self.store)
        if withheld:
            # (the per-store boundary: no derived judgment of what applies where earlier erasures or pending
            # captures cannot be vouched for; the typed decisions' exact text stays readable)
            return {"subject": subject, "answer": None, "status": "withheld", "support": [], "worlds": [],
                    "reason": withheld["message"], "needs": []}
        cell = {}
        for dimension, values in validity.parse_scope(scope).items():
            if len(values) != 1:
                raise validity.RecordError(f"ask about one value of {dimension} at a time")
            cell[dimension] = values[0]
        return validity.evaluate(self.store, subject, cell=cell, at=at, known_at=known_at,
                                 switches=switches).as_dict()

    def ingest(self, paths: Iterable[str | os.PathLike[str]], *, include_hidden: bool = False,
               limit: int = 5000, cursor: str | None = None) -> dict[str, Any]:
        """Store files as exact, versioned sources (unchanged files are not stored twice)."""
        receipt: dict[str, Any] = {"read": [], "unchanged": [], "skipped": [], "failed": []}
        if limit < 1:
            raise ValueError("limit must be positive")
        visited = 0
        resume = bool(cursor)
        previous = None
        receipt.update(truncated=False, next_cursor=None)
        for raw in paths:
            root = Path(raw).expanduser()
            if not root.is_absolute():
                root = (Path.cwd() / root)
            if not root.exists():
                receipt["failed"].append({"path": str(raw), "reason": "not found"})
                continue
            for path in files.iter_files(root, include_hidden=include_hidden, limit=2**63):
                if resume:
                    if identity(str(path)) == cursor:
                        resume = False
                    continue
                if visited == limit:
                    receipt.update(truncated=True, next_cursor=previous)
                    return receipt
                visited += 1
                previous = identity(str(path))
                try:
                    rel = path.resolve().relative_to(self.ws.root).as_posix()
                except ValueError:
                    rel = str(path.resolve())
                if capture.ignored_path(self.ws, rel):
                    receipt["skipped"].append({"path": rel, "reason": "ignored (credentials or .lavettignore)"})
                    continue
                try:
                    extraction = files.extract_file(path)
                except files.Unsupported as exc:
                    receipt["skipped"].append({"path": rel, "reason": str(exc)})
                    continue
                except (OSError, ValueError) as exc:
                    receipt["failed"].append({"path": rel, "reason": type(exc).__name__})
                    continue
                stat = path.stat()
                raw_sha = sha256_hex(extraction.raw)
                if not extraction.text.strip():
                    receipt["failed"].append({"path": rel, "reason": "no extractable text, possible scan"})
                    continue
                text, notes = capture.redact(extraction.text) if self.config()["capture"].get("redact_secrets", True) else (extraction.text, [])
                keep_raw = self.config()["capture"].get("raw_attachments", False)
                rel = capture.redact(rel)[0]
                event = Event(key=identity("file", rel, raw_sha, time.time_ns()), ts=time.time(), host="cli", role="file",
                              kind="file_version", origin="import", text=text,
                              raw=None if extraction.exact or notes or not keep_raw else extraction.raw, path=rel,
                              meta={"format": extraction.format, "locators": capture.clean_fields(extraction.locators),
                                    "extractor": "lavett/2", "redactions": notes, "locators_complete": True,
                                    "kept_original": bool(not notes and (extraction.exact or keep_raw)),
                                    "representation": "redacted" if notes else "original" if extraction.exact else "extracted",
                                    "mtime": stat.st_mtime, "size": stat.st_size, "disk_sha256": raw_sha,
                                    "notes": extraction.notes})
                with self.store.write():
                    latest = self.store.conn.execute("SELECT meta FROM events WHERE path=? AND kind='file_version' "
                                                     "AND state='live' ORDER BY ts DESC,key DESC LIMIT 1", (rel,)).fetchone()
                    if latest and json.loads(latest[0]).get("disk_sha256") == raw_sha:
                        receipt["unchanged"].append(rel)
                        continue
                    saved, handle = self._insert(event)
                    if saved is None:
                        receipt["skipped"].append({"path": rel, "reason": "previously erased"})
                        continue
                receipt["read"].append({"path": rel, "handle": handle, "format": extraction.format,
                                        "bytes": len(extraction.raw)})
        if resume:
            raise ValueError("resume position no longer exists, restart ingestion")
        return receipt

    # ------------------------------------------------------------------ reading
    def search(self, query: str, *, limit: int = 8, effort: str = "full", **kwargs):
        """Explicit search: ``effort="full"`` also asks the optional models (when installed) from the start."""
        return self.retriever().search(query, limit=limit, effort=effort, **kwargs)

    def packet(self, query: str, *, budget: int | None = None, mode: str = "explicit", effort: str | None = None,
               **kwargs):
        """The packet the hooks would build for ``query`` (same retrieval, models, rules and experiments)."""
        from lavett.packet import builder_for

        cfg = self.config()["recall"]
        builder = builder_for(self.store, self.config(), root=self.ws.root, home=self.home, models=self.models,
                              retriever=self.retriever())
        return builder.build(query, budget=budget if budget is not None else int(cfg.get("max_tokens", 900)), mode=mode,
                             effort=effort or str(cfg.get("effort", "auto")), **kwargs)

    def brief(self, *, budget: int | None = None):
        cfg = self.config()["recall"]
        return PacketBuilder(self.store, self.retriever()).brief(budget=budget if budget is not None else int(cfg.get("brief_tokens", 700)))

    def withheld(self) -> dict[str, Any] | None:
        """Return the reason Current is unavailable, or None.

        A store with unverifiable erasure history still supports exact reads and
        manual additions. An acknowledgement cannot restore its missing evidence.
        Automatic capture stays off for that store.
        """
        return self.store.withheld()

    def current(self, *, limit: int = 20, scope: str = "", as_of: float | None = None,
                known_at: float | None = None) -> dict[str, Any]:
        """Where things stand, from the person's own words: in force, open, done, replaced, proposals."""
        withheld = indexer.current_withheld(self.store)
        if withheld:
            return {"withheld": withheld}
        from lavett import applicability
        if as_of is not None or known_at is not None:
            return self._as_of(as_of, known_at, scope, limit)
        conn = self.store.conn
        from lavett.state import PARTLY, STATE_KINDS, UNSURE, newest

        threads = PacketBuilder(self.store, self.retriever())  # the same later-line lookup packets and briefs use

        def rows(kinds, statuses, where: str = "", n: int = limit, *, later: bool = False) -> list[dict[str, Any]]:
            out = []
            for row in newest(conn, sorted(kinds), statuses, where=where, limit=int(n) if not scope else 2**31):
                if not applicability.applies(row["text"], scope):
                    continue
                if len(out) >= n:
                    break
                item = {"handle": handle_for(row["key"], row["line"]), "kind": row["kind"], "text": threads._display(row),
                        **applicability.describe(row), "date": iso(row["ts"], date_only=True), "status": row["status"], "by": row["authority"]}
                if row["superseded_by"]:
                    successor = conn.execute("SELECT i.text, i.line, e.key FROM items i JOIN events e ON "
                                             "e.id=i.event WHERE i.id=?", (row["superseded_by"],)).fetchone()
                    if successor:
                        # In force and changed in part ("partly changed") or possibly changed by a later line,
                        # accepted, or replaced: the reason says.
                        key = {PARTLY: "changed_in_part_by", UNSURE: "possibly_changed_by",
                               'legacy user confirm': 'confirmed_by', 'legacy user pin': 'pinned_by'}.get(
                                   row["reason"], "replaced_by")
                        item[key] = {"handle": handle_for(successor["key"], successor["line"]),
                                     "text": successor["text"], "reason": row["reason"]}
                elif later:
                    # Nothing replaced it, but the person said something later about the same thing: named, as in
                    # a packet or a brief, and left to the reader.
                    after = threads._later(row)
                    if after is not None:
                        # A go-ahead ("Yes, do that.") says nothing by itself: what is named, here as in a packet
                        # or a brief, is the proposal it accepted, as the assistant's words.
                        accepted = threads._accepted_proposal(after["id"]) if after["kind"] == "accepted" else None
                        said = accepted if accepted is not None else after
                        item["later"] = {"handle": handle_for(said["key"], said["line"]), "text": said["text"],
                                         "date": iso(after["ts"], date_only=True)}
                        if accepted is not None:
                            item["later"].update(by=accepted["authority"], accepted_by={
                                "handle": handle_for(after["key"], after["line"]), "text": after["text"]})
                if row["kind"] == "accepted":
                    # A go-ahead ("Yes, do that.") says nothing by itself: what it accepted, as the assistant's words.
                    accepted = threads._accepted_proposal(row["id"])
                    if accepted is not None:
                        item["accepts"] = {"handle": handle_for(accepted["key"], accepted["line"]),
                                           "text": accepted["text"], "by": accepted["authority"]}
                out.append(item)
            return out

        user = " AND i.authority IN ('user','user-reply')"
        return {
            **self._typed_view(scope),
            "in_force": rows(("correction", "decision", "constraint", "preference", "instruction", "accepted"),
                             ("current", "accepted"), user, later=True),
            "qualified": rows(sorted(STATE_KINDS), ("conditional", "scheduled"), user),
            "ruled_out": rows(("rejection",), ("current",), user),
            "goals": rows(("goal",), ("open",), user, 8),
            "open": rows(("question", "issue", "todo"), ("open",), user),
            "done": rows(("done",), ("current",), user, 10),
            "replaced": rows(sorted(STATE_KINDS), ("superseded", "rejected"), user, 10),
            "proposals": rows(("proposal",), ("open",), " AND i.authority='assistant'", 8),
            "contested": [[{"handle": handle_for(r["key"], r["line"]), "subject": r["subject"], "value": r["value"],
                            "text": r["text"], "date": iso(r["ts"], date_only=True)} for r in group]
                          for group in _conflicts(conn)[:limit] if all(applicability.applies(x["text"], scope) for x in group)],
            "note": "Items are exact sentences from stored sources. A person's messages decide; assistant text is "
                    "a proposal; tool output is an observation. `later` names a later line of the person's on the "
                    "same thing: read it, it may change the item. `typed` lists decisions recorded with their "
                    "scope, interval and condition (`lavett record`); `lavett applicable` evaluates them exactly.",
        }

    def _typed_view(self, scope: str = "", at: float | None = None, known_at: float | None = None) -> dict[str, Any]:
        """The person's typed decisions for Current: each record with its exact text and fields (recorded
        evidence), and what they say for the asked scope at a time (``validity.summary``: derived answers), or why
        those answers are withheld."""
        from lavett import validity

        found = validity.decisions(self.store)
        unchecked = bool(self.store.meta(validity.UNPROVABLE))
        asked = {w.casefold() for w in scope.replace(",", " ").split()} if scope else set()
        typed = []
        for record in found:
            if record.authority != "user" or (known_at is not None and record.observed > known_at):
                continue
            if asked and record.scope and not any(v in asked for _, values in record.scope for v in values):
                continue  # (scoped to something the asked scope does not name)
            item = record.describe()
            if not unchecked:  # (which decision replaces which is a derived judgment, withheld with the answers)
                item["changed_in_region_by"] = [t.handle for t in found if record.key in t.replaces and
                                                t.authority == "user"]
            typed.append(item)
        subjects = sorted({item["subject"] for item in typed})
        when = time.time() if at is None else at
        out: dict[str, Any] = {"typed": typed, "typed_at": iso(when), "typed_answers": [] if unchecked else [
            validity.summary(self.store, subject, scope, at=when, known_at=known_at) for subject in subjects]}
        if unchecked:
            out["typed_withheld"] = "an erasure's effect on typed decisions could not be checked; exact text only"
        return out

    def _as_of(self, at, known, scope, limit):
        """Replay the eligible history at two explicit cutoffs, using UTC for date-only instructions."""
        from lavett import applicability as app
        at = time.time() if at is None else at
        events = []
        for record in snapshot._event_records(self.store):
            if record["state"] != "live" or record.get("retracted_spans"):
                continue
            if known is not None and record["meta"].get("ingested_at", record["ts"]) > known:
                continue
            effective = app.effective(record.get("text") or "", record["ts"])
            if (effective or record["ts"]) <= at:
                events.append((effective or record["ts"], record))
        with Store(":memory:") as history:
            view = copy(self)
            view._store, view._reading = history, True
            with history.write():
                for when, record in sorted(events, key=lambda x: (x[0], x[1]["key"])):
                    event = Event.from_record(record)
                    event.meta["observed_at"] = event.ts
                    event.ts = when
                    event_id, _ = history.insert_event(event)
                    indexer.index_event(history, event_id, new_blob=False, in_order=True, at=at)
                from lavett import legacy_actions

                legacy_actions.apply(history)
            # (typed decisions carry their own times: evaluated here from the store at the two cutoffs)
            return {**view.current(limit=limit, scope=scope), **self._typed_view(scope, at, known), "as_of": at,
                    "known_at": known,
                    "basis": "surviving live events only, UTC, partial withdrawals excluded"}

    def source(self, handle: str, *, lines: tuple[int, int] | None = None, context: int = 0,
               include_retracted: bool = False, max_bytes: int = 64_000, raw: bool = False) -> dict[str, Any]:
        """Exact stored text (line-numbered, capped at ``max_bytes``) with its SHA-256, locator and provenance;
        ``raw=True`` gives the selected lines exactly as stored (no numbers, no cap)."""
        store = self.store
        try:
            row = store.resolve(handle)
            if row is not None:
                return self._source_row(store, row, handle, lines, context, include_retracted, max_bytes, raw)
            if self._manages_workspace():
                pending = capture.queued_record(self.ws, handle.replace("lv:", "").split("#", 1)[0])
                # The worker may commit and unlink a queued record after our first snapshot.
                with Store(self.db_path, readonly=True) as latest:
                    latest.conn.execute("BEGIN")
                    row = latest.resolve(handle)
                    if row is not None:
                        return self._source_row(latest, row, handle, lines, context, include_retracted, max_bytes, raw)
                    if pending is not None and not latest.withheld():
                        text = pending.get("text") or ""
                        digest = sha256_hex(text)
                        if not latest.is_tombstoned(key=pending["key"], blob=digest):
                            return self._render({**pending, "state": "queued"}, text, handle, lines, context,
                                                max_bytes, digest, raw=raw)
        except StoreError as exc:
            return {"found": False, "handle": handle, "reason": str(exc)}
        except FileNotFoundError:
            pass  # the workspace was erased while recovery was opening the current snapshot
        return {"found": False, "handle": handle, "reason": "unknown handle"}

    def _source_row(self, store, row, handle, lines, context, include_retracted, max_bytes, raw):
        if row["state"] == "purged":
            return {"found": True, "handle": handle, "state": "purged", "text": None,
                    "reason": "permanently erased; only the fact that something was erased is kept"}
        if row["state"] == "retracted" and not include_retracted:
            return {"found": True, "handle": handle, "state": "retracted", "text": None,
                    "reason": "retracted (withdrawn from recall); use include_retracted to view, or unretract it"}
        text = store.event_text(row) or ""
        meta = json.loads(row["meta"] or "{}")
        spans = store.retracted_ranges(row["id"])
        if spans and not include_retracted:
            text = _mask(text, spans)
            meta = {**meta, "representation": "withdrawn spans masked"}
            for key in ("question", "options", "choices", "command", "selected"):
                meta.pop(key, None)
        occurrences = store.conn.execute("SELECT count(*) FROM events WHERE blob=? AND state='live'",
                                         (row["blob"],)).fetchone()[0]
        record = {"key": row["key"], "origin": row["origin"], "role": row["role"], "kind": row["kind"], "ts": row["ts"], "path": row["path"],
                  "host": row["host"], "meta": meta, "state": row["state"], "occurrences": occurrences}
        return self._render(record, text, handle, lines, context, max_bytes, row["blob"], raw=raw)

    def _render(self, record, text, handle, lines, context, max_bytes, digest, *, raw: bool = False) -> dict[str, Any]:
        all_lines = text.splitlines()
        start, end = lines or parse_lines(handle)
        whole = start is None
        if start is not None and not 1 <= start <= (end or start) <= len(all_lines):
            return {"found": False, "reason": "invalid line address", "handle": handle}
        if context < 0:
            raise ValueError("negative context")
        if start is None:
            start, end = 1, len(all_lines)
        start = max(1, start - context)
        end = min(len(all_lines), (end or start) + context)
        body: list[str] = []
        size = 0
        if raw:
            # Exactly as stored: the whole text, or the selected lines with their own line endings.
            chosen = text if whole and not context else "".join(text.splitlines(keepends=True)[start - 1:end])
            body = [chosen]
        for number in range(start, end + 1) if not raw else ():
            line = all_lines[number - 1] if number - 1 < len(all_lines) else ""
            size += len(line.encode("utf-8")) + 8
            if size > max_bytes:
                body.append(f"[… truncated at {max_bytes} bytes; ask for lines {number}-{end} …]")
                break
            body.append(f"{number:>5}  {line}")
        meta = record.get("meta") or {}
        locator = files.locate(meta.get("locators") or [], start) if meta.get("locators") else ""
        return {"found": True, "handle": handle_for(record["key"]), "role": record["role"], "kind": record["kind"],
                "date": iso(record["ts"]), "path": record.get("path", ""), "host": record.get("host"),
                "state": record["state"], "sha256": digest, "lines": [start, end], "total_lines": len(all_lines),
                "locator": locator, "text": "\n".join(body),
                "representation": meta.get("representation", "redacted" if meta.get("redactions") else "stored-text"),
                "origin": record.get("origin"), "extractor": meta.get("extractor"), "kept_original": meta.get("kept_original"),
                "completeness": "partial" if meta.get("host_truncated") else "as received",
                "question": meta.get("question") if record["kind"] == "user_reply" else None,
                "options": meta.get("options") if record["kind"] == "user_reply" else None,
                "provenance": _provenance(record), "occurrences": record.get("occurrences", 1)}

    def output(self, handle: str, *, lines: tuple[int, int] | None = None, grep: str = "",
               max_bytes: int = 64_000, raw: bool = False) -> dict[str, Any]:
        """Recover an externalized tool output exactly (whole, by line range, or filtered by a regex)."""
        result = self.source(handle, lines=lines, max_bytes=max_bytes if not grep else 10_000_000,
                             raw=raw and not grep)
        if not result.get("found") or not grep or not result.get("text"):
            return result
        import re

        pattern = re.compile(grep)
        kept = [line for line in result["text"].splitlines() if pattern.search(line.split("  ", 1)[-1])]
        result["text"] = "\n".join(kept)[:max_bytes]
        result["grep"] = {"pattern": grep, "matches": len(kept)}
        return result

    def verify_quote(self, handle: str, quote: str) -> dict[str, Any]:
        from lavett.verify import verify_quote

        return verify_quote(self.store, handle, quote)

    def check(self, answer: str) -> dict[str, Any]:
        from lavett.verify import check_answer

        return check_answer(self.store, answer)

    def decide(self, questions: list[dict[str, Any]], *, reuse: bool | None = None) -> list[dict[str, Any]]:
        """A batch of typed questions answered from stored evidence (see :mod:`lavett.decide`)."""
        from lavett.decide import Decider, ReuseCache

        retriever = self.retriever()
        decider = Decider(self.store, retriever, models=self.models)
        use_cache = reuse if reuse is not None else bool(self.config()["experiments"].get("answer_reuse"))
        cache = ReuseCache(self.store) if use_cache and not self.models.available("nli") else None
        out = []
        with self.store.write():
            self.store.behind = self._manages_workspace() and (capture.backlog(self.ws) or bool(capture.refusal(self.ws)))
            for index, question in enumerate(questions):
                qid = f"q{index + 1}"
                try:
                    if not isinstance(question, dict):
                        raise ValueError("expected an object")
                    qid = str(question.get("id") or qid)
                    key = json.dumps([{k: v for k, v in question.items() if k != "id"}, identity(self.config())],
                                     sort_keys=True, allow_nan=False)
                    hit = cache.get(key) if cache else None
                    if hit is not None:
                        out.append({**hit, "id": qid})
                        continue
                    result = decider.decide([{**question, "id": qid}])[0]
                    if cache and not self.withheld() and not self.store.behind:
                        cache.put(key, result)
                    out.append(result)
                except (TypeError, ValueError, OverflowError) as exc:
                    out.append({"id": qid, "answer": None, "abstain": "invalid", "basis": str(exc),
                                "confidence": 0.0, "evidence": []})
        return out

    def work(self, query: str, *, kind: str | None = None) -> list[dict[str, Any]]:
        from lavett import hms, work

        return work.relevant(self.store, query, self.ws.root, kind=kind,
                             include_gui=hms.enabled(self.home, self.config()))

    def procedures(self, goal: str) -> dict[str, Any]:
        """Earlier verified hms procedures for a similar goal, only while hms is connected (the user's choice)."""
        from lavett import hms
        from lavett import work

        if not hms.enabled(self.home, self.config()):
            return {"enabled": False, "procedures": [],
                    "note": "hms interoperability is off; `lavett connect hms` turns it on (nothing is offered "
                            "or captured until then)."}
        return {"enabled": True, "note": hms.procedure_note(),
                "procedures": work.relevant(self.store, goal, self.ws.root, kind="gui")}

    # ------------------------------------------------------------------ privacy
    def retract(self, handle: str, *, reason: str = "") -> dict[str, Any]:
        """Withdraw a source (or some of its lines) from recall; reversible. Authority is re-derived from that point
        of the history on (the same result as a full rebuild, without redoing what came before)."""
        row = self.store.resolve(handle)
        if row is None or row["state"] == "purged":
            raise ValueError("unknown or purged handle")
        indexer.ensure_rules(self.store)
        start, end = parse_lines(handle)
        with self.store.write():
            if start:
                text = self.store.event_text(row) or ""
                if (end or start) > len(text.splitlines()):
                    raise ValueError("invalid line address")
                lo, hi = _line_span(text, start, end or start)
                self.store.conn.execute("INSERT OR IGNORE INTO retracted_spans(event,start,end,ts,reason) VALUES(?,?,?,?,?)",
                                        (row["id"], lo, hi, time.time(), reason))
                scope = f"lines {start}-{end or start}"
            else:
                self.store.conn.execute("UPDATE events SET state='retracted' WHERE id=?", (row["id"],))
                scope = "whole source"
            self.store.conn.execute("DELETE FROM cache WHERE scope='answer'")
            if start:
                indexer.index_items(self.store, row["id"])
            else:
                indexer.remove_items(self.store, [row["id"]])
                indexer.refresh_visibility(self.store, row["id"])
            self.store.bump_rev()
        return {"retracted": handle, "scope": scope, "reversible": True}

    def unretract(self, handle: str) -> dict[str, Any]:
        row = self.store.resolve(handle)
        if row is None or row["state"] == "purged":
            raise ValueError("unknown or purged handle")
        indexer.ensure_rules(self.store)
        with self.store.write() as conn:
            start, end = parse_lines(handle)
            if start:
                if row["state"] != "live":
                    raise ValueError("the whole source is withdrawn")
                text = self.store.event_text(row) or ""
                if (end or start) > len(text.splitlines()):
                    raise ValueError("invalid line address")
                lo, hi = _line_span(text, start, end or start)
                found = conn.execute("DELETE FROM retracted_spans WHERE event=? AND start=? AND end=?",
                                     (row["id"], lo, hi))
                if not found.rowcount:
                    raise ValueError("no matching withdrawn range")
            else:
                conn.execute("UPDATE events SET state='live' WHERE id=? AND state='retracted'", (row["id"],))
                conn.execute("DELETE FROM retracted_spans WHERE event=?", (row["id"],))
            conn.execute("DELETE FROM cache WHERE scope='answer'")
            indexer.index_items(self.store, row["id"])
            if row["state"] == "retracted":
                indexer.refresh_visibility(self.store, row["id"])
            self.store.bump_rev()
        return {"restored": handle}

    def retracted(self) -> list[dict[str, Any]]:
        out = []
        for row in self.store.conn.execute("SELECT * FROM events WHERE state='retracted' ORDER BY ts DESC LIMIT 500"):
            out.append({"handle": handle_for(row["key"]), "role": row["role"], "kind": row["kind"],
                        "date": iso(row["ts"]), "scope": "whole source"})
        for row in self.store.conn.execute("SELECT r.*, e.key FROM retracted_spans r JOIN events e ON e.id=r.event "
                                           "ORDER BY r.ts DESC LIMIT 500"):
            out.append({"handle": handle_for(row["key"]), "scope": f"characters {row['start']}-{row['end']}",
                        "date": iso(row["ts"]), "reason": row["reason"]})
        return out

    def purge_plan(self, handle: str | None = None, *, session: str | None = None,
                   everything: bool = False, integration: str | None = None) -> dict[str, Any]:
        if self._is_managed_alias():
            raise StoreError("Erasure of a managed or linked database requires its owning workspace and database path")
        managed = self._manages_workspace()
        conn = self.store.conn
        if everything:
            rows = conn.execute("SELECT * FROM events WHERE state != 'purged'").fetchall()
        elif integration:
            rows = [r for r in conn.execute("SELECT * FROM events WHERE state != 'purged' AND meta LIKE ?",
                                            (f'%"integration": "{integration}"%',))
                    if json.loads(r["meta"] or "{}").get("integration") == integration]
        elif session:
            rows = conn.execute("SELECT * FROM events WHERE session=? AND state != 'purged'", (session,)).fetchall()
        else:
            row = self.store.resolve(handle or "")
            if row is None:
                raise ValueError("unknown handle")
            rows = conn.execute("SELECT * FROM events WHERE (blob=? AND blob IS NOT NULL) OR id=?",
                                (row["blob"], row["id"])).fetchall()
        blobs = {r["blob"] for r in rows if r["blob"]}
        for r in rows:
            raw = json.loads(r["meta"] or "{}").get("raw_sha256")
            if raw:
                blobs.add(raw)
        snapshots = []
        unknown_snapshots = []
        snap_dir = self.home / "snapshots" / self.ws.key
        if managed and snap_dir.is_dir():
            for path in sorted(snap_dir.glob('*.tar.gz')):
                owner = snapshot.verify(path)
                if not owner.get('ok'):
                    unknown_snapshots.append(str(path))
                elif owner.get('store_id') == self.store.meta('store_id'):
                    snapshots.append(str(path))
        # What was asked for, so captures still waiting in the queue (not yet in the database) are selected too.
        scope = {"everything": bool(everything), "session": None if everything or integration else session,
                 "integration": None if everything else integration}
        sidelined = self.ws.dir / 'quarantine'
        quarantined = []
        if managed and sidelined.exists():
            quarantined = ([str(p) for p in sorted(sidelined.iterdir())] if sidelined.is_dir() and not sidelined.is_symlink()
                           else [str(sidelined)])
        return {"events": len(rows), "contents": len(blobs), "keys": [r["key"] for r in rows], "scope": scope,
                "examples": [{"handle": handle_for(r["key"]), "role": r["role"], "kind": r["kind"],
                              "date": iso(r["ts"])} for r in rows[:10]],
                "queued_matches": (sum(1 for p in capture.pending(self.ws) if _queued_match(p, rows, blobs, scope))
                                   if managed else 0),
                "snapshots_may_contain": snapshots,
                "snapshot_ownership_unknown": unknown_snapshots,
                "quarantined_captures": quarantined,
                "legacy_store": str(self.ws.legacy_db) if managed and self.ws.legacy_db.exists() else None,
                "irreversible": True}

    def purge(self, handle: str | None = None, *, session: str | None = None, everything: bool = False,
              confirm: bool = False, snapshots: bool = False, legacy: bool = False,
              integration: str | None = None) -> dict[str, Any]:
        """Permanently erase content and everything derived from it. Without ``confirm`` this is a preview.

        ``integration="hms"`` selects everything captured from hms (results, programs and the procedures
        derived from them)."""
        managed = self._manages_workspace()
        if self._is_managed_alias():
            return {"refused": True, "purged": 0,
                    "reason": "Erasure of a managed or linked database requires its owning workspace and database path"}
        if not managed and (snapshots or legacy):
            return {"refused": True, "purged": 0, "reason": "Workspace snapshots and legacy stores require a workspace binding"}
        if not confirm:
            plan = self.purge_plan(handle, session=session, everything=everything, integration=integration)
            if not self.store.readonly:
                plan["would_return_to_current"] = self._would_revive(plan)
            # Captures of that session not stored yet are stored before the erasure is decided: they may change
            # what it would revive.
            plan["queued_unstored"] = 0 if everything else self._unstored(session, integration)
            return {"preview": True, **plan}
        from contextlib import ExitStack

        from lavett.util import LockBusy, file_lock

        # No capture worker may run meanwhile: it could commit a queued copy, and its open read snapshot would keep
        # the erased pages in the database file (the final checkpoint cannot complete while a snapshot is open).
        try:
            with ExitStack() as locks:
                if managed:
                    locks.enter_context(file_lock(self.ws.dir / "worker.lock", timeout=60))
                    locks.enter_context(file_lock(self.ws.dir / "sequence.lock", timeout=60))
                    # No publisher can still own a staging file once its
                    # sequence reservation is ours. Complete crash leftovers
                    # must participate in source selection and tombstoning.
                    capture._recover_temps(self.ws, older_than=0)
                # Captures of the session (or integration) to erase that are not stored yet are stored first:
                # whether erasing them would revive something must not depend on when the background worker last
                # ran. (Erasing everything leaves nothing to revive; a queued copy of what a handle names is
                # erased where it is.)
                for _ in range(8):
                    if everything or not self._unstored(session, integration) or not self.sync().get("committed"):
                        break
                # One write transaction from the selection to the erasure: what to erase is selected again now that
                # no worker can commit (a copy committed while this call waited for the lock goes with the rest),
                # and no other writer can commit between the pass that proves the erasure safe and the erasure.
                with self.store.write():
                    plan = self.purge_plan(handle, session=session, everything=everything, integration=integration)
                    if snapshots and plan.get('snapshot_ownership_unknown'):
                        raise StoreError('snapshot ownership cannot be verified; no source was erased')
                    revived = self._would_revive(plan)
                    unstored = 0 if everything or revived else self._unstored(session, integration)
                    erased = None if revived or unstored else self._erase(plan)
                    # Captures still in the queue that the erasure selects get their tombstones in this same
                    # transaction, before their files go: no writer can store the same capture in between.
                    waiting = [] if erased is None else self._tombstone_queued(plan, *erased)
                if revived:
                    return {"refused": True, "purged": 0, "would_return_to_current": revived,
                            "reason": "erasing this would change how the listed surviving lines stand (bring back "
                                      "what a line among it replaced or closed, or hand a reply to another "
                                      "message), and nothing of an erased line may be kept to prevent that; erase "
                                      "the listed lines first, then repeat this"}
                if erased is None:
                    raise RuntimeError(f"{unstored} capture(s) of what you asked to erase are still waiting to be "
                                       "stored; nothing was erased, try again in a minute")
                return self._after_erasure(plan, *erased, waiting, snapshots=snapshots, legacy=legacy)
        except LockBusy:
            raise RuntimeError("the capture worker is still busy; nothing was erased, try again in a minute") from None
        finally:
            if managed:
                _wake_queued(self.ws)

    def _unstored(self, session: str | None, integration: str | None) -> int:
        """How many readable captures of this session or integration are still in the queue."""
        if not self._manages_workspace() or not (session or integration):
            return 0
        scope = {"session": None if integration else session, "integration": integration}
        return sum(1 for path in capture.pending(self.ws) if _queued_match(path, [], set(), scope))

    def _would_revive(self, plan: dict[str, Any]) -> list[dict[str, Any]]:
        """Identify decisions that deleting the selected evidence would revive.

        Check both live and retractable sources. Refuse an erasure if an earlier
        decision would become current again without its replacement.
        """
        conn = self.store.conn
        ids = [row["id"] for key in plan["keys"]
               if (row := conn.execute("SELECT id FROM events WHERE key=? AND state != 'purged'", (key,)).fetchone())]
        from lavett import validity

        unprovable: set[str] = set()
        out = list(validity.erasure_revivals(self.store, ids, unprovable))
        plan["typed_unprovable"] = len(unprovable)  # (a count: no subject or text of what is erased is kept)
        for row, becomes, by_event in indexer.would_revive(self.store, ids):
            by = conn.execute("SELECT key FROM events WHERE id=?", (by_event,)).fetchone() \
                if by_event is not None else None
            out.append({"handle": handle_for(row["key"], row["line"]), "text": row["text"],
                        "date": iso(row["ets"], date_only=True), "kind": row["kind"], "by": row["authority"],
                        "stands_as": row["status"], "would_become": becomes,
                        "replaced_by": handle_for(by["key"]) if by else None})
        return out

    def _erase(self, plan: dict[str, Any]) -> tuple[list[sqlite3.Row], set[str]]:
        """Erase the selected events, their content and their items, inside the caller's transaction."""
        conn = self.store.conn
        keys = plan["keys"]
        rows = [conn.execute("SELECT * FROM events WHERE key=?", (k,)).fetchone() for k in keys]
        blobs = set()
        for row in rows:
            if row["blob"]:
                blobs.add(row["blob"])
            raw = json.loads(row["meta"] or "{}").get("raw_sha256")
            if raw:
                blobs.add(raw)
        with self.store.write():
            if plan.get("typed_unprovable") and not self.store.meta("typed_unprovable"):
                self.store.set_meta("typed_unprovable", json.dumps({"reason": "erasure-unchecked", "ts": time.time()}))
            indexer.mark_erased_places(conn, rows)
            for row in rows:
                self.store.add_tombstone("event", row["key"], "purge")
                conn.execute("DELETE FROM retracted_spans WHERE event=?", (row["id"],))
                conn.execute("DELETE FROM work WHERE event=? OR answer_event=?", (row["id"], row["id"]))
                conn.execute("UPDATE events SET state='purged', blob=NULL, meta='{}', session='', turn='', path='', "
                             "size=0 WHERE id=?", (row["id"],))
            for blob in blobs:
                if self._blob_survives(blob, plan, rows, blobs):
                    continue
                self.store.add_tombstone("blob", blob, "purge")
                chunk_ids = [r[0] for r in conn.execute("SELECT id FROM chunks WHERE blob=?", (blob,))]
                for chunk_id in chunk_ids:
                    conn.execute("DELETE FROM vectors WHERE chunk=?", (chunk_id,))
                    conn.execute("DELETE FROM keep WHERE chunk=?", (chunk_id,))
                    conn.execute("DELETE FROM mentions WHERE chunk=?", (chunk_id,))
                conn.execute("DELETE FROM chunks WHERE blob=?", (blob,))
                conn.execute("DELETE FROM blobs WHERE sha256=?", (blob,))
            conn.execute("DELETE FROM cache")
            conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('optimize')")
            conn.execute("INSERT INTO chunks_stem(chunks_stem) VALUES('optimize')")
            conn.execute("INSERT INTO chunks_tri(chunks_tri) VALUES('optimize')")
            # Everything derived from the erased text goes: its chunks and full-text entries above (the index is
            # then rewritten without them) and its items (authority is re-derived from the earliest erased message
            # on, the same result as a full rebuild).
            indexer.ensure_rules(self.store)
            indexer.remove_items(self.store, [row["id"] for row in rows])
            indexer.rebuild_entities(self.store)
            indexer.drop_orphans(conn)
            self.store.set_meta("erasures", str(int(self.store.meta("erasures", "0") or 0) + 1))
            self.store.bump_rev()
        return rows, blobs

    def _tombstone_queued(self, plan: dict[str, Any], rows: list[sqlite3.Row], blobs: set[str]) -> list[Path]:
        """The queued captures an erasure selects (copies of what it erases, or within its scope and not yet
        stored): each gets its tombstones now, inside the caller's transaction; the files are removed after it."""
        if not self._manages_workspace():
            return []
        waiting = []
        paths = capture.pending(self.ws)
        if plan.get('scope', {}).get('everything'):
            paths += [Path(p) for p in plan.get('quarantined_captures', []) if not Path(p).is_dir() and not Path(p).is_symlink()]
        for path in paths:
            if not _queued_match(path, rows, blobs, plan.get("scope")):
                continue
            record = capture.read_record(path)
            if record is not None:
                if record.get("key"):
                    self.store.add_tombstone("event", record["key"], "purge")
                if record.get("text") is not None:
                    blob = sha256_hex(record["text"].encode("utf-8"))
                    if not self._blob_survives(blob, plan, rows, blobs):
                        self.store.add_tombstone("blob", blob, "purge")
            waiting.append(path)
        return waiting

    def _blob_survives(self, blob: str, plan, rows, blobs) -> bool:
        if self.store.conn.execute("SELECT 1 FROM events WHERE state!='purged' AND "
                "(blob=? OR instr(meta,?)>0) LIMIT 1", (blob, blob)).fetchone():
            return True
        scope = plan.get('scope', {})
        if not self._manages_workspace() or not (scope.get('session') or scope.get('integration')):
            return False
        if '_queued_survivors' not in plan:
            surviving = set()
            for path in capture.pending(self.ws):
                record = capture.read_record(path)
                if record is not None and record.get('text') is not None and not _queued_match(path, rows, blobs, scope):
                    surviving.add(sha256_hex(record['text']))
            plan['_queued_survivors'] = surviving  # this confirmed erasure holds the sequence lock
        return blob in plan['_queued_survivors']

    def _after_erasure(self, plan: dict[str, Any], rows: list[sqlite3.Row], blobs: set[str], waiting: list[Path], *,
                       snapshots: bool, legacy: bool) -> dict[str, Any]:
        """What follows the erasure itself: queued files, the names the erased text introduced, the file, and
        everything this process had memoized from the text."""
        from lavett.util import forget_cached_text

        conn = self.store.conn
        for path in waiting:
            path.unlink(missing_ok=True)
        removed_queue = len(waiting)
        forget_cached_text()
        self._erasures_seen = self.store.meta("erasures", "0")
        conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('optimize')")
        conn.execute("INSERT INTO chunks_stem(chunks_stem) VALUES('optimize')")
        conn.execute("INSERT INTO chunks_tri(chunks_tri) VALUES('optimize')")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("VACUUM")
        # VACUUM writes the rewritten database through the write-ahead log; until the checkpoint completes, the old
        # pages (with the erased text) are still in the main file. A reader's open snapshot makes the checkpoint
        # report "busy" instead of failing, so it is retried until it completes.
        settled = _checkpoint(conn, seconds=30)
        removed_snapshots = []
        retained_snapshots = list(plan.get('snapshot_ownership_unknown', []))
        if snapshots:
            for path in plan["snapshots_may_contain"]:
                owner = snapshot.verify(Path(path))
                if owner.get('ok') and owner.get('store_id') == self.store.meta('store_id'):
                    Path(path).unlink(missing_ok=True)
                    removed_snapshots.append(path)
                elif Path(path).exists():
                    retained_snapshots.append(path)
        legacy_removed = False
        if legacy and self.ws.legacy_db.exists():
            for suffix in ("", "-wal", "-shm"):
                Path(str(self.ws.legacy_db) + suffix).unlink(missing_ok=True)
            legacy_removed = True
        return {"purged": len(rows), "contents": len(blobs), "queued_removed": removed_queue,
                "snapshots_removed": removed_snapshots, "legacy_removed": legacy_removed,
                "file_rewritten": settled,
                "remaining_copies": [p for p in plan.get('quarantined_captures', []) if Path(p) not in waiting] +
                                    retained_snapshots + ([] if snapshots else plan["snapshots_may_contain"]) +
                                    ([plan["legacy_store"]] if plan["legacy_store"] and not legacy_removed else [])}

    def compact(self, seconds: float = 30) -> bool:
        """Finish rewriting the database file after an erasure (``lavett doctor --compact``)."""
        conn = self.store.conn
        conn.execute("VACUUM")
        return _checkpoint(conn, seconds=seconds)

    def forget_workspace(self, *, confirm: bool = False) -> dict[str, Any]:
        """Erase this workspace's memory entirely (database, queue, sessions, settings)."""
        if not self._manages_workspace():
            return {"refused": True, "forgotten": False, "database": str(self.db_path),
                    "reason": "Workspace erasure requires a workspace binding"}
        if self.db_path.is_symlink() or (self.db_path.exists() and self.db_path.stat().st_nlink > 1):
            return {"refused": True, "forgotten": False, "database": str(self.db_path),
                    "reason": "Workspace erasure cannot remove a linked database"}
        target = self.ws.dir
        size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file()) if target.exists() else 0
        preview = {"workspace": str(self.ws.root), "directory": str(target), "bytes": size, "irreversible": True}
        if not confirm:
            return {"preview": True, **preview}
        self.close()
        existed = target.exists()
        if existed:
            shutil.rmtree(target)
        from lavett.util import forget_cached_text

        forget_cached_text()
        snap_dir = self.home / "snapshots" / self.ws.key
        return {"forgotten": existed, **preview,
                "snapshots_left": [str(p) for p in snap_dir.glob("*.tar.gz")] if snap_dir.is_dir() else []}

    # ------------------------------------------------------------------ portability
    def export(self, target: str | os.PathLike[str]) -> dict[str, Any]:
        return snapshot.export(self.store, Path(target).expanduser(), label=self.ws.root.name)

    def import_(self, source: str | os.PathLike[str], *, accept_unprovable: bool = False) -> dict[str, Any]:
        """Merge an export. One from a store whose erasures cannot be vouched for marks this store too (no current
        state, no automatic capture); into a workspace with memory of its own that needs ``accept_unprovable``
        (``snapshot.ImportRefused`` otherwise, with nothing imported)."""
        return snapshot.import_into(self.store, Path(source).expanduser(), accept_unprovable=accept_unprovable)

    def snapshot(self) -> dict[str, Any]:
        return snapshot.snapshot(self.store, self._snapshot_directory(), label=self.ws.root.name)

    def snapshots(self) -> list[dict[str, Any]]:
        return snapshot.lineage(self._snapshot_directory(), store_id=self.store.meta('store_id'))

    def _snapshot_directory(self) -> Path:
        if self._manages_workspace():
            return self.home / 'snapshots' / self.ws.key
        store_id = self.store.meta('store_id') or ''
        if not re.fullmatch(r'[0-9a-f]{32}', store_id):
            raise StoreError('standalone snapshot requires a valid database identity')
        return self.home / 'snapshots' / 'databases' / store_id

    # ------------------------------------------------------------------ health
    def status(self) -> dict[str, Any]:
        exists = self.db_path.exists()
        out: dict[str, Any] = {"workspace": str(self.ws.root), "data": str(self.ws.dir), "store": str(self.db_path),
                               "exists": exists, "queue": self.ws.queue_size(), "settings": self.ws.settings(),
                               "policy": capture.policy(self.ws).__dict__}
        from lavett.util import read_json
        waiting = capture.pending(self.ws)
        out["gaps"] = read_json(self.ws.dir / "gaps.json", {}) or {}
        out["oldest_pending_seconds"] = capture.queue_age(waiting)
        from lavett.maintenance import DEFAULT_RETENTION_DAYS
        out["retention"] = {**DEFAULT_RETENTION_DAYS, **self.config().get("retention", {})}
        out["capture_profile"] = self.config()["capture"]
        if exists:
            store = self.store
            out["revision"] = store.rev()
            out["commit_watermark"] = int(store.meta("commit_watermark", "0"))
            out["last_commit"] = store.meta("last_commit")
            out["retention_due"] = {kind: store.conn.execute(
                "SELECT count(*) FROM events WHERE kind=? AND state!='purged' AND ts<?",
                (kind, time.time()-float(days)*86400)).fetchone()[0]
                for kind, days in out["retention"].items() if days not in ("keep", None, 0)}
            out["largest"] = [{"handle": handle_for(r[0]), "bytes": r[1], "kind": r[2]}
                              for r in store.conn.execute("SELECT key,size,kind FROM events WHERE state='live' "
                                                          "ORDER BY size DESC,key LIMIT 10")]
            counts = store.counts()
            out["counts"] = counts
            out["by_kind"] = store.by_role()
            out["size"] = human_bytes(sum(Path(str(self.db_path) + s).stat().st_size for s in ("", "-wal")
                                          if Path(str(self.db_path) + s).exists()))
            last = store.conn.execute("SELECT max(ts) FROM events").fetchone()[0]
            out["last_capture"] = iso(last) if last else None
            migrated = store.meta("legacy_migrated")
            out["legacy"] = json.loads(migrated) if migrated else ("pending" if self.ws.legacy_db.exists() else None)
            out["current_withheld"] = bool(indexer.current_withheld(store) or capture.backlog(self.ws))
            if out["current_withheld"]:
                counts["current_items"] = "withheld"
            latest = store.conn.execute("SELECT key, kind, host FROM events WHERE state='live' ORDER BY id DESC LIMIT 1").fetchone()
            if latest:
                out["latest"] = {"handle": handle_for(latest["key"]), "kind": latest["kind"], "host": latest["host"]}
            latest_state = max(self.ws.sessions_dir.glob("*.json"), key=lambda p:p.stat().st_mtime, default=None)
            out["generated"] = (read_json(latest_state, {}) or {}).get("generated", [])[-12:] if latest_state else []
        elif self.ws.legacy_db.exists():
            out["legacy"] = "pending (runs on first capture or `lavett migrate`)"
        # (the policy above says the same in its reason; this names it for a reader of the status)
        out["capture_refused"] = out["policy"]["reason"] == capture.REFUSED
        out["worker_running"] = self._manages_workspace() and _worker_running(self.ws)
        from lavett.util import read_json as _read_json

        failed = _read_json(self.ws.dir / "worker.error", None)
        if failed:  # (the last background run failed: its exception's type and place, never its message)
            out["worker_error"] = failed
        status = self.models.status()
        out["semantic"] = status["embedder"]["in_use"]
        out["semantic_state"] = self.models.semantic()
        if exists and out["semantic"]:
            total = out["counts"]["chunks"]
            done = out["counts"]["vectors"]
            out["semantic_state"]["indexed"] = f"{done} of {total} passages indexed" if done < total else \
                "all passages indexed"
        out["models"] = {kind: ("in use" if status[kind]["in_use"] else "installed, off" if status[kind]["installed"]
                                else "not installed") for kind in ("embedder", "reranker", "nli", "compressor")}
        out["rerank"] = status["rerank"]
        from lavett import hms

        out["hms"] = "connected" if hms.enabled(self.home, self.config()) else "off"
        if self.ws.queue_size() >= capture.QUEUE_SOFT_LIMIT:
            out["backpressure"] = f"{self.ws.queue_size()} events waiting; large tool outputs are not being kept"
        return out

    def impact(self, *, since: float | None = None) -> dict[str, Any]:
        from lavett import metrics

        if not self.db_path.exists():
            return {"empty": True}
        if not self.store.readonly:
            metrics.ingest_spool(self.ws, self.store)
        return metrics.impact(self.store, prices=self.config().get("prices"), since=since)

    def doctor(self, *, rebuild: bool = False) -> dict[str, Any]:
        checks: list[dict[str, Any]] = []

        def add(name: str, ok: bool, detail: str = "", fix: str = "") -> None:
            checks.append({"check": name, "ok": ok, "detail": detail, **({"fix": fix} if fix and not ok else {})})

        import sys

        add("python", sys.version_info >= (3, 11), sys.version.split()[0], "use Python 3.11 or newer")
        try:
            probe = sqlite3.connect(":memory:")
            probe.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
            probe.close()
            add("sqlite fts5", True, sqlite3.sqlite_version)
        except sqlite3.Error as exc:
            add("sqlite fts5", False, str(exc), "install a Python whose SQLite has FTS5")
        if self.db_path.exists():
            try:
                result = self.store.conn.execute("PRAGMA quick_check").fetchone()[0]
                add("store integrity", result == "ok", result, "restore a snapshot: `lavett import <snapshot>`")
            except sqlite3.Error as exc:
                add("store integrity", False, str(exc))
            bad = 0
            for row in self.store.conn.execute("SELECT sha256 FROM blobs ORDER BY random() LIMIT 200"):
                try:
                    self.store.blob_bytes(row[0])
                except StoreError:
                    bad += 1
            add("content hashes (sample)", bad == 0, f"{bad} mismatched", "restore from a verified snapshot")
            pending = self.store.counts()["pending_index"]
            add("index up to date", pending == 0, f"{pending} events not yet indexed", "run `lavett doctor --rebuild`")
        queue = capture.pending(self.ws)
        age = capture.queue_age(queue)
        oldest = time.time() - age if age else None
        stale = age > 300 and not (self._manages_workspace() and _worker_running(self.ws))
        add("capture queue", not stale, f"{len(queue)} waiting" + (f", oldest {int(time.time() - oldest)} s" if oldest else ""),
            "run `lavett sync`")
        quarantine = list((self.ws.dir / "quarantine").glob("*")) if (self.ws.dir / "quarantine").exists() else []
        add("damaged captures", not quarantine, f"{len(quarantine)} quarantined", "inspect the quarantine folder")
        if capture.refusal(self.ws) is not None:  # a state to know about, not a fault
            add("automatic capture", True, "refused for this workspace: its earlier erasures cannot be vouched for "
                                           "(`lavett current` says why)")
        from lavett import hosts

        for row in hosts.detect(versions=False):
            if row.get("hooks", {}).get("configured"):
                ok = bool(row["hooks"].get("interpreter_ok"))
                add(f"{row['id']} hooks", ok, "legacy 0.1 command" if row["hooks"].get("legacy_command") else "configured",
                    "run `lavett update` to point the hooks at this installation")
        for row in hosts.legacy_clients(self.home):  # a state to know about, not a fault
            add(f"{row['client']} (connected by Lavett 0.1)", True,
                "works through the 0.1 entry points this version keeps; not managed by this version")
        models = self.models.status()
        problems = [f"{kind}: {models[kind]['load_error']}" for kind in ("embedder", "reranker", "nli", "compressor")
                    if models[kind].get("load_error")]
        add("optional models", not problems, "; ".join(problems) or ", ".join(
            f"{kind} {'in use' if models[kind]['in_use'] else 'installed' if models[kind]['installed'] else 'absent'}"
            for kind in ("embedder", "reranker", "nli", "compressor")), "`lavett models get KIND` reinstalls a model")
        if rebuild and self.db_path.exists():
            indexer.rebuild(self.store)
            add("rebuild", True, "derived indexes rebuilt from sources")
        return {"ok": all(c["ok"] for c in checks), "checks": checks}


def _mask(text: str, spans: list[tuple[int, int]]) -> str:
    out = list(text)
    for start, end in spans:
        for i in range(max(0, start), min(len(out), end)):
            if out[i] != "\n":
                out[i] = "░"
    return "".join(out)


def _line_span(text: str, first: int, last: int) -> tuple[int, int]:
    from lavett.migrate_v1 import _line_offsets

    return _line_offsets(text, first, last)


def _provenance(record: dict[str, Any]) -> str:
    role, kind, meta = record["role"], record["kind"], record.get("meta") or {}
    if role == "user" and kind == "prompt":
        source = meta.get("source")
        return "your message" if record.get("origin") in ("human", "host-user") else f"host-supplied prompt ({source})"
    if kind == "user_reply":
        return f"your answer to: {meta.get('question', '')[:200]}"
    if role == "assistant":
        return "assistant text (a proposal, not a decision)"
    if role == "tool":
        command = meta.get("command")
        return f"tool output of `{command}` (exit {meta.get('exit_code')})" if command else "tool output"
    if role == "file":
        return f"file {record.get('path', '')} ({meta.get('format', 'text')})"
    if role == "note":
        return "imported note" if record.get("origin") == "import" else "your note"
    if kind == "summary":
        return "generated summary (not a source of decisions)"
    return role


def _queued_match(path: Path, rows, blobs: set[str], scope: dict[str, Any] | None = None) -> bool:
    """Is this queued capture among what an erasure selects: a copy of a selected event or content, or (not yet in
    the database at all) within the scope asked for: everything, a session, an integration?"""
    scope = scope or {}
    if scope.get("everything"):
        return True  # readable or not
    record = capture.read_record(path)
    if record is None:
        return False
    if scope.get("session"):
        return record.get("session") == scope["session"]
    if scope.get("integration"):
        return (record.get("meta") or {}).get("integration") == scope["integration"]
    keys = {r["key"] for r in rows}
    text = record.get("text")
    return record.get("key") in keys or (text is not None and sha256_hex(text.encode("utf-8")) in blobs)


def _worker_running(ws: Workspace) -> bool:
    from lavett.util import release_lock, try_lock

    if not ws.dir.exists():
        return False
    gate = try_lock(ws.dir / "worker.start.lock")
    if gate is None:
        return True  # a startup or another short observation holds the gate
    try:
        lock = try_lock(ws.dir / "worker.lock")
        if lock is None:
            return True
        release_lock(lock)
        return False
    finally:
        release_lock(gate)


def _wake_queued(ws: Workspace) -> None:
    """A temporary non-worker reservation must not consume the producer's wake-up."""
    if ws.queue_size():
        from lavett.hook import ensure_worker

        try:
            ensure_worker(ws)
        except OSError:
            pass  # the durable queue and health diagnostics remain available


def _as_requests(cls: type) -> None:
    """Every public method of the API is one request against stored text (``util.request``)."""
    import functools

    from lavett.util import request

    def requested(method):
        @functools.wraps(method)
        def call(self, *args, **kwargs):
            with request():
                if method.__name__ in {"lookup", "packet", "current", "brief", "search", "source", "output",
                                       "verify_quote", "check", "work", "procedures", "retracted", "impact",
                                       "turns", "receipt", "verify_receipt", "recover", "applicable"}:
                    with self._read() as view:
                        return method(view, *args, **kwargs)
                with self._writer:
                    return method(self, *args, **kwargs)
        return call

    for name, member in list(vars(cls).items()):
        if not name.startswith("_") and callable(member) and not isinstance(member, (classmethod, staticmethod, type)):
            setattr(cls, name, requested(member))


_as_requests(Lavett)
LavettMemory = Lavett

# Report the replacement method when a caller uses a retired 0.1 API name.
_FROM_0_1 = {"ingest_text": "add(text)", "ingest_path": "ingest(paths)", "stats": "status()",
             "list_sources": "search(...) or the inspector", "list_workspaces": "`lavett status --all`",
             "export_snapshot": "export(target) or snapshot()", "verify_snapshot": "`lavett snapshot verify`"}


def _gone(self, name: str):
    if name in _FROM_0_1:
        raise AttributeError(f"Lavett.{name} was part of Lavett 0.1's Python API; in 0.2 use {_FROM_0_1[name]}")
    raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")


Lavett.__getattr__ = _gone  # type: ignore[attr-defined]


def _checkpoint(conn: sqlite3.Connection, *, seconds: float) -> bool:
    """Copy every write-ahead-log page into the main file and truncate the log; True once that completed."""
    deadline = time.monotonic() + seconds
    while True:
        busy, _log, _done = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if not busy:
            return True
        if time.monotonic() > deadline:
            return False
        time.sleep(0.1)
