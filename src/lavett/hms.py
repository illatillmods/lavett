"""Optional interoperability with hms (hold-my-sandbox), entirely on Lavett's side.

Off until the user connects the two (``lavett connect hms``); ``--off`` turns it off
again. The switch (``install.json``) governs the whole path: the hook matchers, capture,
procedure records, packets, ``lavett work --gui`` and the ``lavett_procedures`` tool.
Neither product needs the other: no shared installer, no service, no change to hms.

When connected, Lavett's own PostToolUse hook also sees hms tool results. It keeps them
as scoped tool evidence (credentials redacted, typed secrets removed from programs),
subject to pause/off, retraction, purge (``lavett purge --hms``) and retention like any
other capture. Runs on the user's own desktop (``gui_desktop`` on) are not kept unless
the user allows that too (``lavett connect hms --desktop``): the hidden session is hms's
privacy boundary, and Lavett keeps to it.

A *procedure* is recorded only from actual evidence: a ``gui_run`` result in the format
Lavett recognizes that reports ``done`` with ``verified: True`` explicitly, no failed
step, no navigator repair, no evidence marked off-screen, and the program text. A
missing or unrecognized verification result is evidence of nothing. A later task with
a similar goal gets the latest such procedure as context, with its date: earlier
success is not permission to act and not proof that the screens it named still look
the same; hms has to establish the current state and verify effects again. A later
failed run of the same goal marks earlier procedures stale.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from lavett.capture import redact

OPS = ("gui_run", "gui_do", "gui_result", "gui_desktop")
FORMAT = "hms-result/1"  # the result text hms 0.2-0.3 writes (status, answer, evidence, vars, run line)
RESULT_STATUS = re.compile(r"(?m)^status:\s*(?P<status>\w+)(?:\s*\(verified:\s*(?P<verified>\w+)\))?\s*$")
RESULT_ANSWER = re.compile(r"(?m)^answer:\s*(?P<answer>.*)$")
RESULT_EVIDENCE = re.compile(r"(?m)^evidence:\s*(?P<evidence>.*)$")
RESULT_RUN = re.compile(r"(?m)^run (?P<run>\S+): (?P<elapsed>[\d.]+|None)s, mode (?P<mode>\S+), ops (?P<ops>\d+|None) "
                        r"\((?P<failed>\d+|None) failed\)(?:, navigator calls (?P<nav>\d+|None))?")
BANNER = re.compile(r"(?m)^⚠ (?P<banner>.+)$")
DESKTOP_ON = re.compile(r"\b(?:now works on the user's own desktop|already works on your desktop)\b")
DESKTOP_OFF = re.compile(r"\b(?:works in its hidden session again|already works hidden)\b")
SECRETISH_TARGET = re.compile(r"(?i)pass(?:word|wd|code)?|secret|token|pin\b|otp|2fa|credit|card|cvv|ssn")


# --------------------------------------------------------------------------- the switch
def settings(home: Path | None = None) -> dict[str, Any]:
    """The user's hms choice: {"enabled", "desktop", "servers"} (``install.json``; off when absent)."""
    from lavett.util import data_home, read_json

    raw = (read_json((home or data_home()) / "install.json", {}) or {}).get("hms")
    if isinstance(raw, dict):
        servers = [str(s) for s in raw.get("servers") or [] if re.fullmatch(r"[\w.-]{1,64}", str(s))]
        return {"enabled": bool(raw.get("enabled")), "desktop": bool(raw.get("desktop")),
                "servers": servers or ["hms"], "ts": raw.get("ts")}
    return {"enabled": bool(raw), "desktop": False, "servers": ["hms"], "ts": None}


def enabled(home: Path | None = None, config: dict[str, Any] | None = None) -> bool:
    """Connected by the user, and not switched off in configuration (``experiments.hms: false``)."""
    if (config or {}).get("experiments", {}).get("hms") is False:
        return False
    return settings(home)["enabled"]


def save(home: Path | None, *, on: bool, desktop: bool | None = None, servers: list[str] | None = None) -> dict:
    from lavett.util import data_home, read_json, write_json

    home = home or data_home()
    data = read_json(home / "install.json", {}) or {}
    current = settings(home)
    data["hms"] = {"enabled": on, "desktop": current["desktop"] if desktop is None else bool(desktop),
                   "servers": servers or current["servers"], "ts": time.time()}
    write_json(home / "install.json", data)
    return settings(home)


def tool(name: str, servers: list[str] | tuple[str, ...]) -> str | None:
    """The hms operation (gui_run, ...) a tool name calls through one of the user's hms servers, else None."""
    for server in servers:
        prefix = f"mcp__{server}__"
        if name.startswith(prefix) and name[len(prefix):] in OPS:
            return name[len(prefix):]
    return None


def tool_names(servers: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f"mcp__{s}__{op}" for s in servers for op in OPS)


def detect(env: dict | None = None) -> dict[str, Any]:
    """What is actually on this machine: the hms program and version, and which apps register its MCP server."""
    env = dict(env or os.environ)
    found: dict[str, Any] = {"program": shutil.which("hms", path=env.get("PATH")), "version": None,
                             "registered": {}}
    if found["program"]:
        try:
            done = subprocess.run([found["program"], "--version"], capture_output=True, text=True, timeout=5, env=env)
            match = re.search(r"\d+\.\d+(?:\.\d+)?", done.stdout + done.stderr)
            found["version"] = match.group(0) if match else "unknown"
        except (OSError, subprocess.TimeoutExpired):
            found["version"] = "unknown"
    from lavett import hosts

    for host_id in ("claude-code", "codex"):
        try:
            names = hosts.mcp_servers_running(hosts.get(host_id), env, program="hms")
        except Exception:  # noqa: BLE001 - a client config Lavett cannot read is reported, not fatal
            names = []
        if names:
            found["registered"][host_id] = names
    servers = sorted({n for names in found["registered"].values() for n in names})
    found["servers"] = servers or ["hms"]
    return found


# --------------------------------------------------------------------------- results
def tool_result_text(response: Any) -> str:
    if isinstance(response, str):
        return response
    if isinstance(response, list):
        return "\n".join(p.get("text", "") for p in response if isinstance(p, dict))
    if isinstance(response, dict):
        content = response.get("content")
        if isinstance(content, list):
            return "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
        for key in ("text", "result", "output"):
            if isinstance(response.get(key), str):
                return response[key]
    return ""


def parse_result(text: str) -> dict[str, Any]:
    """The facts a result states, in the format Lavett recognizes; ``format`` says whether it was recognized.

    ``verified`` is True or False only when hms said so; when the result omits it, it is None (unknown), never
    a pass. Evidence quotes keep hms's own on-screen marks.
    """
    out: dict[str, Any] = {}
    text = text or ""
    status = RESULT_STATUS.search(text)
    run = RESULT_RUN.search(text)
    if status:
        out["status"] = status.group("status")
        verified = status.group("verified")
        out["verified"] = None if verified in (None, "None") else verified == "True"
    else:
        out["verified"] = None
    match = RESULT_ANSWER.search(text)
    if match:
        out["answer"] = match.group("answer").strip()[:500]
    match = RESULT_EVIDENCE.search(text)
    if match:
        line = match.group("evidence")
        out["evidence_quotes"] = len(re.findall(r"'[^']*'|\"[^\"]*\"", line)) or 1
        out["evidence_off_screen"] = line.count("(NOT on screen)")
    if run:
        def num(value: str | None, cast=int):
            return None if value in (None, "None") else cast(value)

        out.update(run=run.group("run"), elapsed_s=num(run.group("elapsed"), float), mode=run.group("mode"),
                   ops=num(run.group("ops")), failed=num(run.group("failed")), nav_calls=num(run.group("nav")))
    banners = [m.group("banner")[:200] for m in BANNER.finditer(text)]
    if banners:
        out["banners"] = banners
    out["format"] = FORMAT if status and run else "unrecognized"
    return out


def desktop_switch(text: str) -> bool | None:
    """gui_desktop's own words: True (now on the user's desktop), False (hidden again), None (no change said)."""
    if DESKTOP_ON.search(text or ""):
        return True
    if DESKTOP_OFF.search(text or ""):
        return False
    return None


def sanitize_program(program: str) -> tuple[str, int]:
    """Redact typed values aimed at secret-looking fields and any recognizable credential."""
    redacted = 0
    lines_out: list[str] = []
    for line in (program or "").splitlines():
        try:
            op = json.loads(line)
        except ValueError:
            op = None
        if isinstance(op, dict) and op.get("op") == "type" and isinstance(op.get("text"), str):
            target = json.dumps(op.get("target", ""), ensure_ascii=False)
            if SECRETISH_TARGET.search(target):
                op["text"] = "[REDACTED:typed-secret]"
                redacted += 1
                line = json.dumps(op, ensure_ascii=False)
        lines_out.append(line)
    text, notes = redact("\n".join(lines_out))
    return text, redacted + len(notes)


def is_procedure(op: str, meta: dict[str, Any]) -> bool:
    """A reusable procedure only on explicit, complete evidence of success (see the module docstring)."""
    return (op == "gui_run" and meta.get("format") == FORMAT and meta.get("status") == "done"
            and meta.get("verified") is True and meta.get("failed") == 0 and (meta.get("ops") or 0) > 0
            and meta.get("nav_calls") == 0 and meta.get("mode") == "program"
            and not meta.get("evidence_off_screen") and bool(meta.get("program")))


def why_not(op: str, meta: dict[str, Any]) -> str:
    """Why a result is evidence but not a procedure (stored with it, shown in the inspector)."""
    if op != "gui_run":
        return f"{op} result (only gui_run programs become procedures)"
    if meta.get("format") != FORMAT:
        return "result format not recognized"
    if meta.get("status") != "done":
        return f"status {meta.get('status')}"
    if meta.get("verified") is not True:
        return "verification not reported" if meta.get("verified") is None else "not verified"
    if meta.get("failed"):
        return f"{meta.get('failed')} failed step(s)"
    if meta.get("nav_calls"):
        return "the navigator repaired the program"
    if meta.get("evidence_off_screen"):
        return "evidence not on screen"
    if not meta.get("program"):
        return "no program text"
    return ""


def procedure_note() -> str:
    return ("prior verified GUI procedure: context, not permission. Re-establish the current screen with hms and "
            "verify effects; screen references may have changed.")


def procedure_line(entry: dict[str, Any]) -> str:
    """The packet line for an earlier GUI procedure: what it did, how it was verified, and when."""
    from lavett.util import iso

    when = iso(entry.get("ts"), date_only=True) if entry.get("ts") else "unknown date"
    age = ""
    if entry.get("ts"):
        days = int(max(0.0, time.time() - float(entry["ts"])) // 86400)
        age = f", {days} day{'s' if days != 1 else ''} ago" if days else ", today"
    return (f"[earlier GUI procedure · {entry['status']} · {when}{age}] “{str(entry.get('goal', ''))[:120]}” "
            f"({entry['request']}; context, not permission: re-check the screen with hms)")
