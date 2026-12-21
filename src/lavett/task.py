"""Explicit local check contracts. Running a check always requires a user request.

An observed zero exit can satisfy this contract. Only an explicit declaration
of the dependency boundary makes the receipt eligible for conditional reuse.
No record carries permission to execute a command elsewhere.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import time
from pathlib import Path

from lavett import capture, indexer
from lavett.store import Event, handle_for
from lavett.text import stem, terms
from lavett.util import identity, sha256_hex


def _path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError("dependencies must be inside the workspace")
    return path


def _files(root, spec):
    out = []
    for name in sorted(spec["files"]):
        path = _path(root, name)
        row = {"path": name, "sha256": None}
        if path.is_file():
            with path.open("rb") as stream:
                row["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        elif path.is_dir():
            contents = []
            for child in sorted(path.rglob("*")):
                if child.is_symlink():
                    raise ValueError("declare symlink targets separately")
                if child.is_file():
                    with child.open("rb") as stream:
                        contents.append((str(child.relative_to(root)), hashlib.file_digest(stream, "sha256").hexdigest()))
            row.update(directory=True, sha256=identity(contents))
        out.append(row)
    for name in sorted(spec.get("absent", [])):
        out.append({"path": name, "absent": True, "missing": not os.path.lexists(_path(root, name))})
    return out


def _manifest(root, spec):
    def git(*args):
        try:
            done = subprocess.run(["git", "--no-optional-locks", *args], cwd=root, capture_output=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return done.stdout.strip().decode(errors="replace") if done.returncode == 0 else None

    return {"files": _files(root, spec), "branch": git("symbolic-ref", "-q", "--short", "HEAD"),
            "revision": git("rev-parse", "--verify", "HEAD"), "platform": platform.platform(),
            "policy": spec.get("policy"), "commands": identity(spec["checks"]),
            "environment": {k: identity(os.environ.get(k)) for k in spec.get("environment", [])}}


def _missing(manifest):
    return [r["path"] for r in manifest["files"] if not (r.get("missing") or r.get("sha256"))]


def new(memory, goal, checks, files=None, *, absent=None, environment=None, complete=False, requires=None):
    if not goal.strip() or not checks or any(not c.strip() for c in checks):
        raise ValueError("a task needs a goal and nonempty check commands")
    spec = {"task": True, "checks": checks, "files": files or [], "absent": absent or [],
            "environment": environment or [], "complete": bool(complete), "requires": requires or [],
            "policy": identity(memory.config()["capture"])}
    text = goal.strip() + "\n" + "\n".join(f"check: {c}" for c in checks)
    if capture.redact(text)[1] or capture.clean_fields(spec) != spec:
        raise ValueError("keep credentials out of contract text, commands and paths")
    for path in spec["files"] + spec["absent"]:
        _path(memory.ws.root, path)
        if capture.ignored_path(memory.ws, path):
            raise ValueError("excluded dependency")
    event = Event(key=identity("task", goal, time.time_ns()), ts=time.time(), host="cli", role="note", kind="contract",
                  origin="cli", text=text, path="task-contract", meta=spec)
    with memory.store.write() as conn:
        spec["prerequisite_keys"] = {}
        for prerequisite in spec["requires"]:
            parent = _row(memory.store, prerequisite)
            if parent is None:
                raise ValueError("unknown prerequisite")
            spec["prerequisite_keys"][str(prerequisite)] = memory.store.event(parent["event"])["key"]
        event_id, handle = memory._insert(event)
        if not event_id:
            raise ValueError("contract was erased")
        cursor = conn.execute(
            "INSERT INTO work(kind,event,session,terms,answer_event,files,checks,status,ts) VALUES(?,?,?,?,?,?,?,?,?)",
            ("contract", event_id, "", " ".join(sorted({stem(t) for t in terms(goal)})), None,
             json.dumps([{"path": f} for f in files or []]), json.dumps([{"command": c, "exit": None} for c in checks]),
             "open", time.time()))
        task_id = int(cursor.lastrowid)
        conn.execute("INSERT INTO work_sources VALUES(?,?)", (task_id, event_id))
    return {"id": task_id, "handle": handle, "status": "open"}


def _row(store, task_id):
    return store.conn.execute("SELECT w.* FROM work w JOIN events e ON e.id=w.event WHERE w.id=? AND "
                              "w.kind='contract' AND e.state='live' AND NOT EXISTS "
                              "(SELECT 1 FROM retracted_spans WHERE event=e.id)", (task_id,)).fetchone()


def _dependencies(store, root, spec, seen):
    result = {}
    for task_id in spec.get("requires", []):
        row = _row(store, task_id)
        if (row is None or task_id in seen or
                store.event(row["event"])["key"] != spec.get("prerequisite_keys", {}).get(str(task_id))):
            return None
        checked = validate(store, row, root, seen)
        if not checked["reusable"]:
            return None
        result[str(task_id)] = identity(row["event"], row["checks"], row["files"])
    return result


def validate(store, row, root, seen=frozenset()):
    """Recheck the declared inputs and every prerequisite. An incomplete boundary is a hint only."""
    def invalid(why):
        return {"reusable": False, "reuse": why}

    if indexer.current_withheld(store) or row["status"] != "accepted":
        return invalid("no eligible accepted result")
    spec = json.loads(store.event(row["event"])["meta"])
    workspace = getattr(store, "workspace", None)
    if workspace and spec.get("policy") != identity(workspace.config()["capture"]):
        return invalid("capture policy changed")
    if workspace and any(capture.ignored_path(workspace, path) for path in spec.get("files", [])):
        return invalid("input excluded")
    if not spec.get("complete") or not spec.get("files"):
        return invalid("incomplete dependencies")
    try:
        current = _manifest(root, spec)
        deps = _dependencies(store, root, spec, seen | {row["id"]})
    except (OSError, ValueError):
        return invalid("unreadable dependency")
    checks = json.loads(row["checks"])
    for result in checks:
        source = store.resolve(result["handle"])
        if source is None or source["state"] != "live" or store.retracted_ranges(source["id"]):
            return invalid("source withdrawn")
        if result.get("manifest") != current or _missing(current):
            return invalid("dependency changed")
        if deps is None or deps != result.get("requires"):
            return invalid("prerequisite changed")
        if result.get("exit") != 0 or source["blob"] != result.get("sha256"):
            return invalid("check failed or source changed")
    if not checks:
        return invalid("no checks")
    return {"reusable": True, "reuse": "valid for the declared inputs only", "freshness": "unchanged"}


def check(memory, task_id: int, *, timeout: float = 600.0):
    root, store = memory.ws.root, memory.store
    row = _row(store, task_id)
    if row is None:
        raise ValueError(f"no live task contract {task_id}")
    spec = json.loads(store.event(row["event"])["meta"])
    if any(capture.ignored_path(memory.ws, path) for path in spec["files"]):
        raise ValueError("input excluded")
    before = _manifest(root, spec)
    deps = _dependencies(store, root, spec, {task_id})
    invalid = _missing(before)
    if invalid or deps is None or spec.get("policy") != identity(memory.config()["capture"]):
        return {"id": task_id, "status": "blocked", "checks": [], "missing": invalid,
                "reason": "missing input, changed policy or invalid prerequisite"}
    results, sources = [], []
    for command in spec["checks"]:
        started = time.perf_counter()
        try:
            done = subprocess.run(command, shell=True, cwd=root, capture_output=True, timeout=timeout)
            code, raw = done.returncode, done.stdout + (b"\n" + done.stderr if done.stderr else b"")
        except subprocess.TimeoutExpired as exc:
            code, raw = None, exc.stdout or b""
        text, notes = capture.redact(raw.decode(errors="replace") or "(no output)")
        stable = before == _manifest(root, spec)
        skipped = bool(re.search(r"\b(?:[1-9]\d* skipped|0 passed|no tests (?:ran|collected))\b", text, re.I))
        event = Event(key=identity("task-check", task_id, time.time_ns()), ts=time.time(), host="cli",
                      role="tool", kind="tool_output", origin="tool", text=text, path="task-check",
                      meta={"command": command, "exit_code": code, "exit_basis": "reported" if code is not None else "timeout",
                            "task": task_id, "redactions": notes, "seconds": round(time.perf_counter() - started, 3)})
        event_id, handle = memory._insert(event)
        if event_id:
            sources.append(event_id)
        results.append({"command": command, "exit": code, "handle": handle, "sha256": sha256_hex(text),
                        "ts": time.time(), "stable": stable, "skipped": skipped, "manifest": before,
                        "requires": deps, "timeout": code is None})
        if not stable:
            break
    passed = len(sources) == len(spec["checks"]) and all(
        r["exit"] == 0 and r["stable"] and not r["skipped"] for r in results)
    with store.write() as conn:
        live = _row(store, task_id)
        if live is None or live["event"] != row["event"] or any(store.event(i)["state"] != "live" or store.retracted_ranges(i)
                                              for i in sources):
            raise ValueError("contract or evidence withdrawn during check")
        passed = passed and before == _manifest(root, spec) and deps == _dependencies(store, root, spec, {task_id})
        status = "accepted" if passed else "failing"
        conn.execute("DELETE FROM work_sources WHERE work=? AND event!=?", (task_id, row["event"]))
        conn.executemany("INSERT INTO work_sources VALUES(?,?)", ((task_id, i) for i in sources))
        conn.execute("UPDATE work SET checks=?, files=?, status=?, ts=? WHERE id=?",
                     (json.dumps(results), json.dumps(before["files"]), status, time.time(), task_id))
    return {"id": task_id, "status": status, "checks": results, "files": before["files"],
            "basis": "declared contract", "user_accepted": None, **validate(store, _row(store, task_id), root)}


def listing(memory):
    out = []
    for row in memory.store.conn.execute("SELECT w.*, e.key FROM work w JOIN events e ON e.id=w.event "
                                         "WHERE w.kind='contract' AND e.state='live' ORDER BY w.id DESC LIMIT 200"):
        goal = (memory.store.event_text(memory.store.event(row["event"])) or "").split("\n", 1)[0]
        out.append({"id": row["id"], "goal": goal, "status": row["status"], "handle": handle_for(row["key"]),
                    "checks": json.loads(row["checks"]), **validate(memory.store, row, memory.ws.root)})
    return out
