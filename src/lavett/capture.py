"""Durable, ordered, idempotent capture.

A hook never opens the database for writing. It writes one fsynced, atomically
renamed JSON file per event into the workspace queue and returns. A detached
worker (``lavett worker``) commits queued files in arrival order, in short
batches, then deletes them. Every event has a deterministic identity, so a
crash between commit and delete, a host retry or a replayed queue stores
nothing twice; purged identities are refused at commit.

Policy is checked when an event is captured: the workspace and session switches
(``off`` stops capture and recall, ``pause`` stops capture only), project
markers (``.lavett-off``, ``.lavettignore``), the per-prompt ``[no-memory]``
marker and global exclusions. Obvious credentials are redacted before they are
queued; the event records where, so the stored text is visibly not the exact
original at those spans.

If prior erasures cannot be verified, hooks stop queueing captures for the
affected store. The worker also refuses pending captures at commit time.
Exact sources remain readable and manual additions are still available.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from lavett.util import (IDENTITY_FILE, QUEUE_DIR, SESSIONS_DIR, DB_NAME, LEGACY_DB_NAME, canonical_json,
                         data_home, fsync_dir, identity, file_lock, private_dir, read_json, sha256_hex, workspace_key,
                         workspace_root, write_json)

QUEUE_SOFT_LIMIT = 2_000  # events: health warns, large tool outputs stop being externalized
QUEUE_HARD_LIMIT = 20_000  # events: only user prompts and replies are still queued
MAX_EVENT_BYTES = 4_000_000
NO_MEMORY_MARKERS = ("[no-memory]", "[nomem]", "#no-memory")
LAVETT_BLOCK = re.compile(r"<lavett-(?:memory|context|brief|output)\b.*?</lavett-(?:memory|context|brief|output)>",
                          re.S)
LAVETT_LINE = re.compile(r"^\[lavett[^\]]*\].*$", re.M)

SECRET_PATTERNS = (
    ("private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S)),
    ("anthropic-key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}")),
    ("openai-key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}")),
    ("github-token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{30,}")),
    ("aws-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack-token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("google-key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
    ("assignment", re.compile(r"(?i)\b(?:password|passwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)\s*[:=]\s*"
                              r"[\"']?(?P<value>[^\s\"']{8,})")),
)

DEFAULT_CONFIG: dict[str, Any] = {
    "enabled": True,
    "capture": {"prompts": True, "answers": True, "tool_outputs": True, "file_reads": True, "redact_secrets": True},
    # effort "auto": lexical first; optional models only when the lexical result is weak or ambiguous.
    # session_window: when a prompt is a question, how many of its conversation's latest messages (the person's and
    # the assistant's) are taken to be in the model's view. What the person said, and what was given, earlier than
    # that in the same conversation may then be recalled; 0 never recalls from the conversation itself.
    # per_prompt: false keeps only the session-start brief (a handoff-only comparison arm); prompts get no packet.
    "recall": {"inject": True, "max_tokens": 900, "brief_tokens": 700, "bypass_short": True, "effort": "auto",
               "session_window": 6, "per_prompt": True, "trigram": True},
    "output": {"reduce": True, "min_bytes": 2_000, "min_saving": 0.30},
    # Auto reranking uses existing vectors. The cross-encoder and decision model require explicit selection.
    "semantic": "auto",
    "rerank": "auto",
    "decide_model": "off",
    "exclude": [],
    "experiments": {},
}


def merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def global_config(home: Path | None = None) -> dict[str, Any]:
    return merge(DEFAULT_CONFIG, read_json((home or data_home()) / "config.json", {}) or {})


def set_global(home: Path | None, path: str, value: Any) -> dict[str, Any]:
    def edit(current):
        node = current
        parts = path.split('.')
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return _update_global(home, edit)


def _update_global(home, edit):
    home = home or data_home()
    private_dir(home)
    with file_lock(home / 'config.lock'):
        current = read_json(home / 'config.json', {}) or {}
        edit(current)
        write_json(home / 'config.json', current)
    return global_config(home)


def preserve_legacy_profile(home, host, choice):
    def edit(current):
        cap = current.setdefault('capture', {})
        disabled = cap.setdefault('disabled_hosts', [])
        if choice['disabled'] and host not in disabled:
            disabled.append(host)
        if choice['profile'] is not None:
            cap.setdefault('legacy_profiles', {})[host] = choice['profile']
    return _update_global(home, edit)


def configure_profile(home, profile, hosts, *, explicit=False):
    def edit(current):
        cap = current.setdefault('capture', {})
        cap.update(prompts=True, answers=profile in ('dialog', 'full'), file_reads=profile == 'full',
                   tool_outputs=profile == 'full', summaries=profile == 'full', usage=profile == 'full')
        if explicit:
            cap['disabled_hosts'] = [h for h in cap.get('disabled_hosts', []) if h not in hosts]
            cap['legacy_profiles'] = {h: p for h, p in cap.get('legacy_profiles', {}).items() if h not in hosts}
    return _update_global(home, edit)


def limited_profile(config: dict[str, Any], profile: str | None) -> dict[str, Any]:
    """Retain the limits of an installed 0.1 profile without expanding newer choices."""
    if profile is None:
        return config
    answers = profile in ('turns', 'dialog', 'full')
    limits = {'answers': answers, 'file_reads': profile == 'full', 'tool_outputs': profile == 'full',
              'summaries': profile == 'full', 'usage': profile == 'full'}
    cap = config.get('capture', {})
    return merge(config, {'capture': {k: bool(cap.get(k, True)) and v for k, v in limits.items()}})


@dataclass
class Workspace:
    root: Path
    home: Path
    host: str = ""
    cwd: Path | None = None

    @classmethod
    def at(cls, path: str | os.PathLike[str] | None = None, *, home: Path | None = None) -> "Workspace":
        selected = Path(path or os.getcwd()).expanduser().resolve()
        return cls(workspace_root(selected), home or data_home(), cwd=selected)

    @property
    def key(self) -> str:
        return workspace_key(self.root)

    @property
    def dir(self) -> Path:
        return self.home / "workspaces" / self.key

    @property
    def db_path(self) -> Path:
        return self.dir / DB_NAME

    @property
    def legacy_db(self) -> Path:
        return self.dir / LEGACY_DB_NAME

    @property
    def queue_dir(self) -> Path:
        return self.dir / QUEUE_DIR

    @property
    def sessions_dir(self) -> Path:
        return self.dir / SESSIONS_DIR

    def ensure(self) -> "Workspace":
        private_dir(self.dir)
        ident = self.dir / IDENTITY_FILE
        expected = {"version": 1, "workspace": str(self.root), "key": self.key}
        found = read_json(ident)
        if found is None:
            write_json(ident, expected)
        elif found.get("workspace") != str(self.root) or found.get("key") != self.key:
            raise ValueError("workspace identity mismatch in the Lavett data directory")
        return self

    # ------------------------------------------------------------------ settings
    def settings(self) -> dict[str, Any]:
        return read_json(self.dir / "settings.json", {}) or {}

    def update_settings(self, **values: Any) -> dict[str, Any]:
        self.ensure()
        current = self.settings()
        current.update(values)
        write_json(self.dir / "settings.json", current)
        return current

    def config(self) -> dict[str, Any]:
        config = merge(global_config(self.home), self.settings().get("config", {}))
        if not self.host:
            return config
        profile = config['capture'].get('legacy_profiles', {}).get(self.host)
        # Before `update`, the installed command supplies the old choice. Afterwards
        # its preserved per-host limit survives replacement of that command.
        from lavett.hosts import legacy_capture_choice

        choice = legacy_capture_choice(self.host)
        if choice:
            profile = choice.get('profile') if choice.get('profile') is not None else profile
            if choice['disabled']:
                config = merge(config, {'paused': True})
        return limited_profile(config, profile)

    def session_state(self, session: str, *, inherit: bool = True) -> dict[str, Any]:
        if not session:
            return {}
        session_key = sha256_hex(session)[:32]
        if not self.host:
            return read_json(self.sessions_dir / f"{session_key}.json", {}) or {}
        specific = read_json(self.sessions_dir / f"{identity(self.host, session)[:32]}.json", {}) or {}
        return self.with_session_switches(session_key, specific) if inherit else specific

    def with_session_switches(self, session_key: str, specific: dict[str, Any]) -> dict[str, Any]:
        try:
            general = json.loads((self.sessions_dir / f"{session_key}.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return specific
        except (OSError, ValueError):
            return {**specific, "off": True}
        if not isinstance(general, dict):
            return {**specific, "off": True}
        return {**specific, **{k: v for k, v in general.items() if k in ("paused", "off") and v}}

    def save_session_state(self, session: str, state: dict[str, Any]) -> None:
        if session:
            session_key = sha256_hex(session)[:32]
            key = identity(self.host, session)[:32] if self.host else session_key
            if self.host and state.get("transcript"):
                state = {**state, "session_key": session_key}
            write_json(self.sessions_dir / f"{key}.json", state, durable=False)

    def queue_size(self) -> int:
        """Published events only; a producer's hidden staging file is not yet queued."""
        try:
            return sum(1 for name in os.listdir(self.queue_dir) if name.endswith(".json") and not name.startswith("."))
        except FileNotFoundError:
            return 0


@dataclass
class Policy:
    capture: bool
    recall: bool
    reason: str = ""


def policy(ws: Workspace, *, session: str = "", text: str | None = None, config: dict[str, Any] | None = None,
           session_state: dict[str, Any] | None = None) -> Policy:
    """What Lavett may do for this event: capture it, recall for it, or neither."""
    config = config or ws.config()
    from lavett.legacy_policy import decision

    allowed, legacy_recall, legacy_reason = decision(ws, text)
    if not legacy_recall:
        return Policy(False, False, legacy_reason)
    sess = ws.session_state(session) if session_state is None else session_state
    if not config.get("enabled", True) and not sess.get("on"):
        return Policy(False, False, "disabled")  # off by default; a session turned on with [lavett:on] still works
    root = str(ws.root)
    for pattern in config.get("exclude", []) or []:
        if fnmatch.fnmatch(root, os.path.expanduser(str(pattern))):
            return Policy(False, False, "excluded")
    if (ws.root / ".lavett-off").exists():
        return Policy(False, False, "project-off")
    settings = ws.settings()
    if settings.get("off"):
        return Policy(False, False, "workspace-off")
    if sess.get("off"):
        return Policy(False, False, "session-off")
    if refusal(ws) is not None:
        return Policy(False, True, REFUSED)  # nothing automatic enters this store; recall from it still works
    capture = (not config.get("paused") and not settings.get("paused") and not sess.get("paused")
               and ws.host not in config.get('capture', {}).get('disabled_hosts', []) and allowed)
    reason = "" if capture else (legacy_reason or "paused")
    if text is not None and any(marker in text for marker in NO_MEMORY_MARKERS):
        return Policy(False, True, "no-memory-marker")  # this prompt is not stored; recall still helps it
    return Policy(capture, True, reason)


REFUSED = "erasures-unprovable"


def refusal(ws: Workspace) -> dict[str, Any] | None:
    """Why this workspace's store takes no automatic captures, or None.

    The store's own mark decides (``Store.withheld``: its earlier erasures cannot be vouched for, so a capture
    could be a copy of something erased and nothing kept here could recognise it). A 0.1 store that is still to
    be imported is asked the same question, so that nothing is queued, and no recovery handle is given out, for a
    store that will refuse it. Read-only and cheap: a hook asks this for every event it would capture."""
    import sqlite3

    migrated = False
    if ws.db_path.exists():
        from lavett.store import Store

        try:
            store = Store(ws.db_path, readonly=True)
        except (sqlite3.Error, OSError, RuntimeError):
            return {"reason": "unreadable"}  # do not queue when consent cannot be established (``drain`` asks the store it writes to)
        if store is not None:
            try:
                # One read snapshot: the mark and the record of the 0.1 import are read together. Read apart, a
                # worker committing its import (the mark, then the record) between the two reads would make the
                # store look imported and unmarked.
                store.conn.execute("BEGIN")
                found = store.withheld()
                from lavett.migrate_v1 import up_to_date
                migrated = up_to_date(ws, store)
            except sqlite3.Error:
                found = {"reason": "unreadable"}
            finally:
                try:
                    if store.conn.in_transaction:
                        store.conn.execute("ROLLBACK")
                finally:
                    store.close()
            if found:
                return found
    if not migrated and ws.legacy_db.exists() and ws.settings().get("legacy_migration") != "skip":
        from lavett import migrate_v1

        return migrate_v1.unprovable(ws.legacy_db)
    return None


def ignored_path(ws: Workspace, relative: str) -> bool:
    patterns = [".git/*", ".env", ".env.*", "*.pem", "*.key", "id_rsa*", "id_ed25519*", ".ssh/*", ".aws/*",
                ".gnupg/*", "*.kdbx", "secrets.*"]
    ignore = ws.root / ".lavettignore"
    if ignore.is_file():
        try:
            patterns += [line.strip() for line in ignore.read_text(encoding="utf-8").splitlines()
                         if line.strip() and not line.startswith("#")]
        except (OSError, UnicodeError):
            pass
    name = Path(relative).name
    return any(fnmatch.fnmatch(relative, p) or fnmatch.fnmatch(name, p) for p in patterns)


# --------------------------------------------------------------------------- text hygiene
def strip_injected(text: str) -> tuple[str, bool]:
    """Remove Lavett's own injected blocks so recalled memory is never recaptured as new evidence."""
    cleaned = LAVETT_BLOCK.sub("", text)
    cleaned = LAVETT_LINE.sub("", cleaned) if "[lavett" in cleaned else cleaned
    changed = cleaned != text
    return (cleaned.strip("\n") if changed else text), changed


def redact(text: str) -> tuple[str, list[dict[str, Any]]]:
    found: list[tuple[int, int, str]] = []
    for kind, pattern in SECRET_PATTERNS:
        for match in pattern.finditer(text):
            start, end = (match.start("value"), match.end("value")) if "value" in pattern.groupindex else match.span()
            if any(start < e and s < end for s, e, _ in found):
                continue
            found.append((start, end, kind))
    if not found:
        return text, []
    found.sort()
    pieces: list[str] = []
    notes: list[dict[str, Any]] = []
    cursor = 0
    for start, end, kind in found:
        pieces.append(text[cursor:start])
        marker = f"[REDACTED:{kind}:{sha256_hex(text[start:end])[:8]}]"
        notes.append({"kind": kind, "original_start": start, "original_end": end, "marker": marker})
        pieces.append(marker)
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces), notes


# --------------------------------------------------------------------------- queue
def queue_record(event_record: dict[str, Any]) -> bytes:
    body = dict(event_record)
    body["v"] = 2
    body["crc"] = sha256_hex(canonical_json({k: v for k, v in body.items() if k != "crc"}))
    return (json.dumps(body, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def read_record(path: Path) -> dict[str, Any] | None:
    try:
        body = json.loads(path.read_bytes().decode("utf-8"))
    except (OSError, ValueError, UnicodeError):
        return None
    if not isinstance(body, dict) or body.get("v") != 2:
        return None
    crc = body.pop("crc", None)
    if crc != sha256_hex(canonical_json(body)):
        return None
    body.pop("v", None)
    return body


def enqueue(ws: Workspace, record: dict[str, Any], *, essential: bool = False,
            output_digest: str | None = None) -> Path | None:
    """Durably queue one event record; returns the queue file, or None when refused by backpressure."""
    ws.ensure()
    queue = private_dir(ws.queue_dir)
    record = dict(record)
    record["workspace"] = ws.key
    record["queued_at"] = time.time()
    origin = identity(record.get("host"))
    with file_lock(ws.dir / "sequence.lock"):
        if output_digest is not None and not _output_admissible(ws, record, output_digest):
            return None
        counters = read_json(ws.dir / "sequence.json", {}) or {}
        record["sequence"] = counters[origin] = counters.get(origin, 0) + 1
        write_json(ws.dir / "sequence.json", counters)
        if record.pop("local_clock", False):
            record["ts"] = time.time()
        return _publish(ws, record, queue, essential)


def _output_admissible(ws: Workspace, record: dict[str, Any], original: str) -> bool:
    """Check erasure and recovery authority while holding the queue publisher's lock."""
    from lavett.store import Store

    if ws.legacy_db.exists() and refusal(ws):
        return False
    key = record["key"]
    pending = queued_record(ws, key)
    if pending is not None and pending.get("text") != record["text"]:
        return False
    if not ws.db_path.exists():
        return True
    digest = sha256_hex(record["text"])
    with Store(ws.db_path, readonly=True) as store:
        store.conn.execute("BEGIN")
        if (store.withheld() or store.is_tombstoned(key=key, blob=digest)
                or original != digest and store.is_tombstoned(blob=original)):
            return False
        row = store.resolve(key)
        return row is None or (row["state"] == "live" and row["blob"] == digest and not store.retracted_ranges(row["id"]))


def _publish(ws, record, queue, essential):
    data = queue_record(record)
    if len(data) > MAX_EVENT_BYTES:
        gap(ws, "oversize", record)
        raise ValueError("event exceeds the capture size limit")
    size = ws.queue_size()
    if size >= QUEUE_HARD_LIMIT and not essential:
        gap(ws, "hard-limit", record)
        return None
    stamp = int(float(record.get("ts") or time.time()) * 1_000_000_000)
    name = f"{stamp:020d}-{os.getpid():07d}-{secrets.token_hex(3)}.json"
    tmp = queue / f".tmp-{name}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        final = queue / name
        os.replace(tmp, final)
        fsync_dir(queue)
        return final
    finally:
        if tmp.exists():
            tmp.unlink()


def pending(ws: Workspace) -> list[Path]:
    try:
        names = sorted(n for n in os.listdir(ws.queue_dir) if n.endswith(".json") and not n.startswith("."))
    except FileNotFoundError:
        return []
    return [ws.queue_dir / n for n in names]


def gap(ws, reason, record=None):
    """A content-free local record of a missing event, including its position when known."""
    record = record or {}
    ws.ensure()
    with file_lock(ws.dir / "gaps.lock"):
        path = ws.dir / "gaps.json"
        report = read_json(path, {}) or {}
        report[reason] = {"count": report.get(reason, {}).get("count", 0) + 1, "last": time.time(),
                          "kind": record.get("kind"), "sequence": record.get("sequence")}
        write_json(path, report)


def queue_age(files):
    age = 0.0
    now = time.time()
    for path in files:
        try:
            age = max(age, now - path.stat().st_mtime)
        except FileNotFoundError:
            continue  # committed between enumeration and stat
    return age


def backlog(ws, *, exclude=""):
    for path in pending(ws):
        row = read_record(path)
        if not row or (row.get("key") != exclude and row.get("role") in ("user", "note", "assistant")):
            return True
    return False


def queued_record(ws: Workspace, key: str) -> dict[str, Any] | None:
    """A still-queued record by key or key prefix (recovery handles work before the worker commits)."""
    if len(key) < 6 or refusal(ws):
        return None
    matches = {}
    for path in pending(ws):
        record = read_record(path)
        if record and record.get("workspace", ws.key) == ws.key and str(record.get("key", "")).startswith(key):
            matches.setdefault(record["key"], record)  # drain also keeps the first occurrence of a key
    return next(iter(matches.values())) if len(matches) == 1 else None


@dataclass
class DrainReport:
    committed: int = 0
    duplicates: int = 0
    refused: int = 0
    corrupt: int = 0
    remaining: int = 0
    seconds: float = 0.0
    events: list[int] = field(default_factory=list)
    deferred_reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()
                if k != "events" and (k != "deferred_reason" or v)}


def drain(ws: Workspace, *, batch: int = 64, budget: float = 30.0, store=None) -> DrainReport:
    """Commit queued events in arrival order. Safe to run concurrently with readers; one drainer at a time."""
    from lavett.indexer import ensure_rules, index_batch
    from lavett.store import Event, Store

    started = time.monotonic()
    report = DrainReport()
    files = pending(ws)
    if not files:
        _recover_temps(ws)
        report.remaining = ws.queue_size()
        return report
    own = store is None
    store = store or Store(ws.db_path)
    try:
        legacy_mark = refusal(ws) if ws.legacy_db.exists() else None
        if store.withheld() is not None or legacy_mark and legacy_mark.get("reason") != "unreadable":
            # This store takes no automatic captures (``refusal``). What was waiting is not stored and not kept
            # anywhere: it may be a copy of something erased. Only the count is recorded.
            for path in files:
                path.unlink(missing_ok=True)
            report.refused = len(files)
            with store.write():
                store.metric("capture.refused", len(files), unit="count", basis="measured",
                             meta={"reason": REFUSED})
            report.remaining = len(pending(ws))
            report.seconds = round(time.monotonic() - started, 4)
            return report
        if legacy_mark:
            report.remaining = len(files)
            report.deferred_reason = "legacy-unreadable"
            return report
        ensure_rules(store)
        position = 0
        while position < len(files) and time.monotonic() - started < budget:
            group = files[position: position + batch]
            position += len(group)
            done: list[Path] = []
            with store.write():
                staged = []
                for path in group:
                    record = read_record(path)
                    if record is not None and record.get("workspace", ws.key) != ws.key:
                        gap(ws, "wrong-workspace", record)
                        report.refused += 1
                        _quarantine(ws, path)
                        continue
                    if record is None:
                        gap(ws, "corrupt")
                        report.corrupt += 1
                        _quarantine(ws, path)
                        continue
                    try:
                        event = Event.from_record(record)
                        event.meta.update({k: record[k] for k in ("queued_at", "sequence") if k in record})
                    except (KeyError, TypeError, ValueError):
                        report.corrupt += 1
                        _quarantine(ws, path)
                        continue
                    if store.withheld() or store.is_tombstoned(key=event.key):
                        store.metric("capture.refused", 1, unit="count", basis="measured")
                        report.refused += 1
                        done.append(path)
                        continue
                    existed = store.conn.execute("SELECT 1 FROM events WHERE key=?", (event.key,)).fetchone()
                    event_id, new_blob = store.insert_event(event)
                    if event_id is None:
                        report.refused += 1
                    elif existed:
                        report.duplicates += 1
                    else:
                        staged.append(event_id)
                        report.committed += 1
                        report.events.append(event_id)
                    done.append(path)
                if done:
                    index_batch(store, staged)
                    if staged:
                        from lavett.worker import _post_commit
                        _post_commit(store, staged)
                    if staged:
                        store.set_meta("commit_watermark", str(max(staged)))
                        store.set_meta("last_commit", str(time.time()))
                    store.bump_rev()
            for path in done:
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
        report.remaining = len(pending(ws))
    finally:
        if own:
            store.close()
    report.seconds = round(time.monotonic() - started, 4)
    return report


def _quarantine(ws: Workspace, path: Path) -> None:
    target = private_dir(ws.dir / "quarantine") / path.name
    try:
        os.replace(path, target)
    except OSError:
        pass


def _recover_temps(ws: Workspace, older_than: float = 60.0) -> None:
    """A writer killed mid-write leaves ``.tmp-*``: a complete, checksummed record is queued, anything else dropped."""
    try:
        names = [n for n in os.listdir(ws.queue_dir) if n.startswith(".tmp-")]
    except FileNotFoundError:
        return
    for name in names:
        path = ws.queue_dir / name
        try:
            if older_than > 0 and time.time() - path.stat().st_mtime < older_than:
                continue
        except FileNotFoundError:
            continue
        if read_record(path) is not None:
            os.replace(path, ws.queue_dir / name[len(".tmp-"):])
        else:
            _quarantine(ws, path)


# --------------------------------------------------------------------------- event construction
def clean_fields(value):
    """Apply the same redaction to nested metadata, including arbitrary answer keys."""
    if isinstance(value, str):
        return redact(value)[0]
    if isinstance(value, dict):
        return {clean_fields(k): clean_fields(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean_fields(v) for v in value]
    return value


def make_record(*, host: str, role: str, kind: str, origin: str, text: str | None, session: str = "",
                turn: str = "", path: str = "", meta: dict[str, Any] | None = None, ts: float | None = None,
                ts_basis: str = "capture", key_parts: Iterable[Any] = (), parent_key: str = "",
                redact_secrets: bool = True) -> dict[str, Any]:
    meta = dict(meta or {})
    if text is not None:
        text, injected = strip_injected(text)
        if injected:
            meta["stripped_lavett_context"] = True
        if redact_secrets:
            text, notes = redact(text)
            if notes:
                meta["redactions"] = notes
    if redact_secrets:
        meta, path, session, turn = clean_fields((meta, path, session, turn))
    meta["capture_policy"] = {"redact_secrets": redact_secrets}
    meta["representation"] = "redacted" if meta.get("redactions") else (
        "normalized" if meta.get("stripped_lavett_context") else "stored-text")
    local_clock = ts is None
    ts = time.time() if ts is None else ts
    parts = list(key_parts) or [host, session, turn, role, kind, sha256_hex(text or ""), path]
    return {"key": identity(*parts), "ts": ts, "local_clock": local_clock, "ts_basis": ts_basis, "host": host, "role": role, "kind": kind,
            "origin": origin, "session": session, "turn": turn, "path": path, "parent_key": parent_key,
            "meta": meta, "text": text}
