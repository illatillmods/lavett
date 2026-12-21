"""Reuse of successful work, bound to the exact sources it depended on.

After an assistant answer is committed, the turn that produced it is
summarized from stored events only: the user's request, the files the agent
wrote (with their content hashes) and the checks it ran (command and exit
status). A later, similar request gets that record as *context*: what was done,
whether checks passed afterwards, and whether every bound file is still
byte-identical on disk. A changed or missing file marks the record stale; it is
never presented as a current answer. hms GUI procedures use the same table.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from lavett.store import Store, handle_for
from lavett.text import stem, terms
from lavett.util import sha256_hex

CHECK = re.compile(r"\b(pytest|py\.test|unittest|tox|nox|npm (?:run )?test|yarn test|pnpm test|vitest|jest|go test|"
                   r"cargo (?:test|check|build|clippy)|make(?: \w+)?|ctest|mvn (?:test|verify)|gradle(?:w)? (?:test|build)|"
                   r"tsc|eslint|ruff|mypy|flake8|black --check|dotnet (?:test|build)|bun test|deno test)\b")


def infer_exit(text: str) -> int | None:
    """Exit status from a test/build summary when the host did not report one."""
    tail = text[-4000:]
    if re.search(r"\b([1-9]\d* (?:failed|errors?)|FAILED|FAIL\b|Error [1-9]|error:|Traceback|panicked|BUILD FAILED)", tail):
        return 1
    if re.search(r"\b(?:0 passed|no tests (?:ran|collected))\b", tail, re.I):
        return None
    if re.search(r"\b([1-9]\d* passed|OK\b|ok\s|BUILD SUCCESSFUL|no issues found|All checks passed)", tail):
        return 0
    return None


def _terms(text: str) -> str:
    return " ".join(sorted({stem(t) for t in terms(text)}))


def derive(store: Store, answer_event: int) -> int | None:
    """Create the work record for the turn that ended with ``answer_event``; returns its id."""
    conn = store.conn
    answer = conn.execute("SELECT * FROM events WHERE id=?", (answer_event,)).fetchone()
    if answer is None or answer["state"] != "live" or store.retracted_ranges(answer_event) or answer["role"] != "assistant" or not answer["session"]:
        return None
    conn.execute("DELETE FROM work WHERE answer_event=?", (answer_event,))
    prompt = conn.execute("SELECT * FROM events WHERE host=? AND session=? AND role='user' AND kind='prompt' "
                          "AND ts<=? ORDER BY ts DESC,key DESC LIMIT 1",
                          (answer["host"], answer["session"], answer["ts"])).fetchone()
    if prompt is None or prompt["state"] != "live" or store.retracted_ranges(prompt["id"]):
        return None
    if answer["turn"] and prompt["turn"] != answer["turn"]:
        return None
    window = conn.execute("SELECT * FROM events WHERE host=? AND session=? AND ts>=? AND ts<=? AND state='live' "
                          "AND NOT EXISTS (SELECT 1 FROM retracted_spans WHERE event=events.id) ORDER BY ts,key",
                          (answer["host"], answer["session"], prompt["ts"], answer["ts"])).fetchall()
    window = [r for r in window if not r["turn"] or r["turn"] == prompt["turn"]]
    files: dict[str, dict[str, Any]] = {}
    checks: list[dict[str, Any]] = []
    last_edit = -1.0
    for event in window:
        meta = json.loads(event["meta"] or "{}")
        if event["kind"] == "file_version" and event["origin"] == "agent-edit":
            files[event["path"]] = {"path": event["path"], "sha256": meta.get("disk_sha256") or event["blob"],
                                    "handle": handle_for(event["key"])}
            last_edit = event["ts"]
        elif event["kind"] == "tool_output" and meta.get("command") and CHECK.search(str(meta["command"])):
            checks.append({"basis": meta.get("exit_basis", "unknown"), "command": str(meta["command"])[:300], "exit": meta.get("exit_code"), "ts": event["ts"],
                           "handle": handle_for(event["key"])})
    after = [c for c in checks if c["ts"] > last_edit]
    if after and all(type(c["exit"]) is int and c["exit"] == 0 and c["basis"] == "reported" for c in after):
        status = "checks-passed"
    elif after and any(c["exit"] not in (0, None) for c in after):
        status = "checks-failed"
    else:
        status = "unverified"
    if not files and not checks:
        return None
    prompt_text = store.event_text(prompt) or ""
    cursor = conn.execute(
        "INSERT INTO work(kind,event,session,terms,answer_event,files,checks,status,ts) VALUES(?,?,?,?,?,?,?,?,?)",
        ("task", prompt["id"], answer["session"], _terms(prompt_text), answer_event,
         json.dumps(list(files.values())), json.dumps(checks), status, answer["ts"]))
    work_id = int(cursor.lastrowid)
    conn.executemany("INSERT OR IGNORE INTO work_sources VALUES(?,?)", ((work_id, r["id"]) for r in window))
    return work_id


def record_procedure(store: Store, event_id: int) -> int | None:
    """Derive a GUI procedure from one stored hms result, only on explicit evidence of verified success.

    The evidence is re-checked here (not trusted from the capture flag). A newer procedure for the same goal
    supersedes older ones, and a failed or stopped run of the same goal marks earlier procedures stale.
    """
    from lavett import hms

    event = store.conn.execute("SELECT * FROM events WHERE id=?", (event_id,)).fetchone()
    if event is None or event["state"] != "live":
        return None
    meta = json.loads(event["meta"] or "{}")
    if meta.get("integration") != "hms":
        return None
    goal = str(meta.get("goal") or "")
    goal_terms = set(_terms(goal).split())
    op = str(meta.get("op") or str(meta.get("tool", "")).rsplit("__", 1)[-1])

    def same_goal(row) -> bool:
        return bool(goal_terms) and _overlap(set(row["terms"].split()), goal_terms) >= 0.8

    if not (meta.get("procedure") and hms.is_procedure(op, meta)):
        if goal and meta.get("status") in ("failed", "stopped"):
            for row in store.conn.execute("SELECT id, terms FROM work WHERE kind='gui' AND status='verified'"):
                if same_goal(row):
                    store.conn.execute("UPDATE work SET status='failed-since' WHERE id=?", (row["id"],))
        return None
    for row in store.conn.execute("SELECT id, terms FROM work WHERE kind='gui' AND status='verified' AND ts <= ?",
                                  (event["ts"],)).fetchall():
        if same_goal(row):
            store.conn.execute("UPDATE work SET status='superseded' WHERE id=?", (row["id"],))
    checks = [{"run": meta.get("run"), "ops": meta.get("ops"), "failed": meta.get("failed"),
               "verified": meta.get("verified"), "elapsed_s": meta.get("elapsed_s"), "mode": meta.get("mode"),
               "navigator_calls": meta.get("nav_calls")}]
    cursor = store.conn.execute(
        "INSERT INTO work(kind,event,session,terms,answer_event,files,checks,status,ts) VALUES(?,?,?,?,?,?,?,?,?)",
        ("gui", event_id, event["session"], _terms(goal or str(meta.get("answer", ""))), None, "[]",
         json.dumps(checks), "verified", event["ts"]))
    return int(cursor.lastrowid)


def _overlap(a: set[str], b: set[str]) -> float:
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


def freshness(root: Path, files: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    report = []
    state = "unchanged"
    for item in files:
        path = root / item["path"]
        try:
            current = sha256_hex(path.read_bytes()) if path.resolve().is_relative_to(root.resolve()) and path.is_file() else None
        except OSError:
            current = None
        if current is None:
            status = "missing"
        elif current == item.get("sha256"):
            status = "unchanged"
        else:
            status = "changed"
        if status != "unchanged":
            state = "stale"
        report.append({**item, "now": status})
    return state, report


def relevant(store: Store, query: str, root: Path, *, limit: int = 3, kind: str | None = None,
             include_gui: bool = True) -> list[dict[str, Any]]:
    """Earlier work records similar to ``query``; GUI procedures only when ``include_gui`` (the hms switch)."""
    from lavett.indexer import current_withheld
    if current_withheld(store):
        return []
    wanted = set(_terms(query).split())
    if not wanted:
        return []
    rows: list[tuple[float, sqlite3.Row]] = []
    sql = "SELECT w.*, e.key, e.state FROM work w JOIN events e ON e.id=w.event WHERE e.state='live'"
    params: tuple = ()
    if kind:
        sql += " AND w.kind=?"
        params = (kind,)
    if not include_gui:
        sql += " AND w.kind != 'gui'"
    for row in store.conn.execute(sql + " ORDER BY w.ts DESC LIMIT 2000", params):
        if row["kind"] == "gui" and row["status"] == "superseded":
            continue  # a newer verified run of the same goal is the one worth offering
        score = _overlap(wanted, set(row["terms"].split()))
        if score >= 0.6:
            rows.append((score, row))
    rows.sort(key=lambda x: (-x[0], -x[1]["ts"]))
    out = []
    for score, row in rows[:limit]:
        files = json.loads(row["files"] or "[]")
        state, report = freshness(root, files) if files else ("n/a", [])
        entry = {"kind": row["kind"], "status": row["status"], "freshness": state, "files": report,
                 "checks": json.loads(row["checks"] or "[]"), "request": handle_for(row["key"]), "score": round(score, 3),
                 "ts": row["ts"]}
        if row["answer_event"]:
            answer = store.conn.execute("SELECT key, state FROM events WHERE id=?", (row["answer_event"],)).fetchone()
            if answer is not None and answer["state"] == "live":
                entry["answer"] = handle_for(answer["key"])
        entry["reuse"] = "historical only"
        if row["kind"] == "contract":
            from lavett.task import validate
            entry.update(validate(store, row, root))
        if row["kind"] == "gui":
            from lavett import hms

            event = store.conn.execute("SELECT meta FROM events WHERE id=?", (row["event"],)).fetchone()
            meta = json.loads(event["meta"]) if event else {}
            op = str(meta.get("op") or str(meta.get("tool", "")).rsplit("__", 1)[-1])
            if not hms.is_procedure(op, meta):
                continue  # recorded under an older, laxer rule: evidence, not a procedure
            entry["goal"] = meta.get("goal", "")
            entry["program"] = meta.get("program", "")
            entry["prerequisites"] = meta.get("prerequisites", {})
            entry["authorization"] = False
            entry["reuse"] = "historical steps only, independently check app version, visible state and goal"
        out.append(entry)
    return out
