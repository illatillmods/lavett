"""A disposable cross-client handoff using only synthetic events and local checks."""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from lavett import capture, hook, task
from lavett.api import Lavett
from lavett.util import estimate_tokens


def _check(expression):
    args = [sys.executable, "-I", "-c", expression]
    return subprocess.list2cmdline(args) if os.name == "nt" else shlex.join(args)


def run():
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="lavett-trial-") as directory:
        root = Path(directory) / "project"
        root.mkdir()
        (root / ".git").mkdir()
        schema, style = root / "schema.txt", root / "format.txt"
        schema.write_text("version 1")
        style.write_text("two spaces")
        home = Path(directory) / "local"
        with Lavett(root, home=home, semantic=False) as m:
            ws = m.ws
            ws.host = "claude-code"
            cfg = m.config()
            production = "Use Postgres for production."
            exception = "For the demo only, use SQLite instead of Postgres."
            for turn, prompt in enumerate((production, exception)):
                hook.on_prompt(ws, ws.host, {"prompt": prompt, "session_id": "first", "source": "user",
                                             "prompt_id": str(turn)}, cfg)
            hook.on_stop(ws, ws.host, {"session_id": "first", "prompt_id": "1",
                                      "last_assistant_message": "I suggest moving production to SQLite."}, cfg)
            report = m.sync()
            if report["committed"] != 3:
                raise RuntimeError("expected three synthetic input events, check capture settings")
            contracts = {}
            for name, file, command in (
                ("migration", schema, "assert open('schema.txt').read() == 'version 1'"),
                ("formatter", style, "assert open('format.txt').read() == 'two spaces'"),
                ("smoke", schema, "raise SystemExit(1)")):
                new = task.new(m, name, [_check(command)], [file.name], complete=True)
                contracts[name] = task.check(m, new["id"])["status"]
            schema.write_text("version 2")
        with Lavett(root, home=home, semantic=False) as second:
            second.ws.host = "codex"
            query = "Which database should we use for production?"
            event = {"session_id": "second", "turn_id": "read", "prompt": query, "source": "user"}
            reply = hook.on_prompt(second.ws, "codex", event, second.config())
            context = reply.get("hookSpecificOutput", {}).get("additionalContext", "")
            second.sync()
            current = second.current(scope="production")
            decisions = current.get("in_force") or []
            if not context or "Postgres" not in context or [r["text"] for r in decisions] != [production]:
                raise RuntimeError("cross-client recall missing or production scope ambiguous")
            handle = decisions[0]["handle"]
            source = second.source(handle, raw=True)
            receipt = second.receipt(handle)
            if source["text"] != production or not second.verify_receipt(receipt)["valid"]:
                raise RuntimeError("source replay failed")
            checks = {r["goal"]: {"status": r["status"], "reusable": r["reusable"], "reason": r["reuse"]}
                      for r in task.listing(second)}
            if {k for k, v in checks.items() if v["reusable"]} != {"formatter"} or contracts["smoke"] != "failing":
                raise RuntimeError("check dependency validation failed")
            second.ws.update_settings(off=True)
            disabled = capture.policy(second.ws)
            if disabled.capture or disabled.recall:
                raise RuntimeError("off switch did not stop capture and recall")
            result = {"synthetic": True, "clients": "Claude Code and Codex hook payloads, simulated locally",
                      "production": source["text"], "exception": exception, "source": handle,
                      "source_reopened": True, "assistant_suggestion": "unapproved", "checks": checks,
                      "changed_file": "schema.txt", "next": "Review the changed schema and rerun migration and smoke checks.",
                      "context_estimate": estimate_tokens(context), "seconds": round(time.monotonic() - started, 3),
                      "delivery_confirmed": False, "charges": None, "capture_and_recall_off": True}
    result["removed"] = not Path(directory).exists()
    return result
