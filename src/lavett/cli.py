"""The ``lavett`` command. Human-readable by default; ``--json`` for machines."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from lavett import __version__


def _out(args, value: Any, text: str | None = None) -> None:
    if getattr(args, "json", False) or text is None:
        print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str))
    else:
        print(text)


def _memory(args):
    from lavett.api import Lavett

    return Lavett(getattr(args, "workspace", None) or os.getcwd(), home=getattr(args, "home", None))


def _lines(value: str | None) -> tuple[int, int] | None:
    if not value:
        return None
    first, _, last = value.partition("-")
    return int(first), int(last or first)


# --------------------------------------------------------------------------- setup and hosts
def cmd_trial(args):
    from lavett.trial import run
    if not args.json:
        print("Temporary local project. Three synthetic messages and three local checks. "
              "No client configuration, model, or network. The project is removed on exit.")
    result = run()
    report = [result["clients"], result["production"] + "  " + result["source"], result["exception"],
              "The assistant suggestion stays unapproved. Production source reopened and verified."]
    report.extend(f"{k}  {v['status']}  {v['reason']}" for k, v in result["checks"].items())
    report += [result["next"], "Capture and recall off. Temporary project removed." if result["removed"]
               else "Temporary project cleanup failed."]
    _out(args, result, "\n".join(report))
    return 0 if result["removed"] else 1


def cmd_setup(args) -> int:
    from lavett import hosts

    detected = hosts.detect()
    wanted = [h.strip() for h in args.hosts.split(",") if h.strip() and h.strip() != "none"] if args.hosts else \
        [row["id"] for row in detected if row["present"] and row["native"]]
    if not wanted and args.preview:
        _out(args, {"hosts": [], "changes": [], "reason": "no native client selected"})
        return 0
    if not wanted:
        print("No Claude Code or Codex installation found. Lavett still works from the command line "
              "(`lavett add`, `lavett context`) and through MCP: `lavett connect <host>`.")
        if not args.json:
            print()
            for line in _semantic_setup(args):
                print(line)
        return 0
    results = []
    memory = _memory(args)
    from lavett.capture import set_global
    profile = getattr(args, "capture", None)
    if not profile and not (memory.home / "install.json").exists() and not (memory.home / "installation.json").exists():
        from lavett.util import read_json
        if not (read_json(memory.home / "config.json", {}) or {}).get("capture") and \
                not any(hosts.legacy_capture_choice(h) for h in wanted):
            profile = "prompts"
    opts = dict(memory.config()["capture"])
    if profile:
        opts.update(prompts=True, answers=profile in ("dialog", "full"), file_reads=profile == "full",
                    tool_outputs=profile == "full", summaries=profile == "full", usage=profile == "full")
        if getattr(args, 'capture', None):
            opts['disabled_hosts'] = [h for h in opts.get('disabled_hosts', []) if h not in wanted]
            opts['legacy_profiles'] = {h: p for h, p in opts.get('legacy_profiles', {}).items() if h not in wanted}
    preview = {"hosts": wanted, "project": str(memory.ws.root), "storage": str(memory.home), "capture": opts,
               "retention_days": {"tool_output": 30, "summary": 30},
               "other_retention": "until removed", "forwarding": "recalled text may reach the client provider",
               "exclusions": [".lavett-off", ".lavettignore"], "disk": "content plus indexes, varies with workload"}
    if args.preview:
        _out(args, preview)
        return 0
    if not args.json:
        print("Project", preview["project"], "Local data", preview["storage"])
        print("Capture", ", ".join(k for k, v in opts.items() if v and k != "redact_secrets"))
        print("Lavett connects these clients for each project you open: " + ", ".join(wanted))
        print("Allow disk space for source text and indexes. Tool output and summaries "
              "expire after 30 days by default. Other records remain until removed. Exclude files with "
              ".lavettignore or a project with .lavett-off. Your coding client may forward recalled text "
              "to its provider. Model downloads are separate from local inference.")
    try:
        for host_id in wanted:
            hosts.get(host_id)
    except (RuntimeError, ValueError) as exc:
        _out(args, {"connected": [], "error": str(exc)}, str(exc))
        return 1
    if profile:
        from lavett.capture import configure_profile

        configure_profile(_home(args), profile, wanted, explicit=bool(getattr(args, 'capture', None)))
    if args.hms:
        from lavett import hms

        found = hms.detect()
        hms.save(_home(args), on=True, servers=found["servers"])
    for host_id in wanted:
        try:
            results.append(hosts.connect(host_id, home=_home(args), preserve_capture=not bool(getattr(args, 'capture', None))))
        except (RuntimeError, ValueError) as exc:
            results.append({"host": host_id, "error": str(exc)})
    if args.json:
        _out(args, {"connected": results, "policy": preview})
        return 0 if all("error" not in r for r in results) else 1
    for result in results:
        if "error" in result:
            print(f"✗ {result['host']}: {result['error']}")
            continue
        print(f"✓ {result['name']}: hooks {'on' if result.get('hooks') else 'n/a'}, MCP tools on")
        if result.get("next_step"):
            print(f"  next: {result['next_step']}")
    if any("error" in result for result in results):
        return 1
    if shutil.which("hms") and not args.hms:
        print("\nhms is installed: `lavett connect hms` lets Lavett remember verified hms GUI runs as procedures "
              "(offered later as context, never as permission). It stays off until you choose it.")
    print("\nClient entries written. Restart each client and test a synthetic prompt. Inspect with "
          "`lavett status`; pause with `lavett pause`; see it in the browser with `lavett inspect`.")
    print()
    for line in _semantic_setup(args):
        print(line)
    return 0


def _semantic_setup(args) -> list[str]:
    """Recall by meaning as part of getting started: the recommended local embedding model, explained, chosen
    once (asked in a terminal; ``--semantic`` / ``--lexical`` choose without asking), obtained and verified.
    Offline or declined, recall stays by matching words and everything else works the same."""
    from lavett import models
    from lavett.capture import global_config, set_global
    from lavett.util import data_home

    home = _home(args) or data_home()
    if getattr(args, "lexical", False):
        set_global(home, "semantic", "off")
        return ["Recall: by matching words only, as you chose. `lavett setup --semantic` adds recall by meaning "
                "later."]
    chosen = getattr(args, "semantic", False)
    if chosen:
        set_global(home, "semantic", "auto")
    status = models.Models(global_config(home), home).semantic()
    if status["state"] == "on":
        return ["Recall: by words and by meaning (the local embedding model is installed)."]
    if status["state"] == "off by choice":
        return ["Recall: by matching words only (your choice). `lavett setup --semantic` turns on recall by meaning."]
    explain = ("Semantic recall can match related phrases such as profile pictures and avatars. "
               "It needs " + models.SEMANTIC_COST)
    interactive = sys.stdin.isatty() and sys.stdout.isatty() and not getattr(args, "json", False)
    if not chosen and interactive:
        print(explain)
        try:
            answer = input("Set up recall by meaning now? [Y/n] ").strip().casefold()
        except EOFError:
            answer = "n"
        chosen = answer in ("", "y", "yes", "j", "ja")
        set_global(home, "semantic", "auto" if chosen else "off")
        if not chosen:
            return ["Recall: by matching words only. `lavett setup --semantic` adds recall by meaning later."]
    if not chosen:
        return [explain, "Add it with `lavett setup --semantic`; keep word matching with `lavett setup --lexical`."]
    lines: list[str] = []
    if getattr(args, "offline", False):
        return ["Offline: nothing downloaded. With a copy of the model files, `lavett models get embedder --from DIR` "
                "installs them (checked the same way); the runtime is `pip install 'lavett[semantic]'`."]
    if not models.runtime_ok():
        plan = models.install_plan()
        if not plan["auto"]:
            return [f"Recall by meaning needs its runtime in this {plan['kind']} installation first: "
                    f"{plan['manual']}, then `lavett setup --semantic`. Until then recall is by matching words."]
        print(f"Adding the runtime (onnxruntime, tokenizers, numpy) to this {plan['kind']}…", file=sys.stderr)
        result = models.install_runtime()
        if not result["installed"]:
            return [f"Could not add the runtime ({(result.get('error') or 'unknown error').strip()[-300:]}). Recall "
                    f"stays by matching words; try `{' '.join(plan['command'])}`, then `lavett setup --semantic`."]
        lines.append("✓ runtime added")
    import time

    last = [0.0]

    def progress(name: str, done: int, total: int) -> None:
        if done == total or time.monotonic() - last[0] > 2:
            last[0] = time.monotonic()
            print(f"  {name}: {done / 1e6:.1f}/{total / 1e6:.1f} MB", file=sys.stderr)

    try:
        result = models.fetch("embedder", home, progress=progress)
    except Exception as exc:  # offline, a proxy, a failed check: nothing unverified is installed
        return lines + [f"Could not get the embedding model ({type(exc).__name__}: {str(exc)[:200]}). Recall stays by "
                        "matching words; `lavett setup --semantic` tries again, `lavett models get embedder --from DIR` "
                        "installs a local copy."]
    lines.append(f"✓ recall by meaning is on: {models.SPECS['embedder'].repo} verified at {result['path']}. Memory "
                 "already stored is indexed for it in the background.")
    return lines


def _home(args) -> Path | None:
    return Path(args.home).expanduser() if getattr(args, "home", None) else None


def cmd_connect(args) -> int:
    from lavett import hosts

    if args.host == "hms":
        return _connect_hms(args)
    if not args.json:
        print("Review capture with lavett config capture. Local evidence returned to this client can reach "
              "its provider. Use lavett off to disable capture and recall for the project.")
    if args.hms:
        from lavett import hms

        hms.save(_home(args), on=True, servers=hms.detect()["servers"])
    result = hosts.connect(args.host, home=_home(args))
    _out(args, result, f"✓ connected {result['name']}" + (f"\n  next: {result['next_step']}" if result.get("next_step")
                                                          else ""))
    return 0


def _connect_hms(args) -> int:
    """Turn hms interoperability on or off, from what is actually installed; re-point connected hooks."""
    from lavett import hms, hosts
    from lavett.util import data_home, read_json

    home = _home(args) or data_home()
    found = hms.detect()
    on = not args.off
    choice = hms.save(home, on=on, desktop=True if args.desktop else (False if args.no_desktop else None),
                      servers=found["servers"] if on else None)
    changed = []
    for host_id, info in ((read_json(home / "install.json", {}) or {}).get("hosts") or {}).items():
        if info.get("hooks"):
            hosts.connect(host_id, home=home, commands=False)
            changed.append(host_id)
    evidence = (f"hms {found['version']} at {found['program']}" if found["program"] else "hms is not installed here")
    registered = ", ".join(f"{h} ({', '.join(n)})" for h, n in found["registered"].items()) or "no app"
    lines = [f"hms interoperability {'on' if on else 'off'}; hooks updated for: {', '.join(changed) or 'no connected app'}",
             f"found: {evidence}; registered with: {registered}"]
    if on:
        lines.append("Lavett keeps hms results as evidence and verified gui_run programs as procedures (context, never "
                     "permission). Runs on your own desktop are " + ("kept" if choice["desktop"] else
                                                                     "not kept (add --desktop to allow)") + ".")
        if not found["program"]:
            lines.append("Nothing happens until hms is installed and registered; Lavett works on its own meanwhile.")
    else:
        lines.append("Existing hms records stay stored but are no longer offered; erase them with "
                     "`lavett purge --hms --yes`.")
    _out(args, {"hms": choice, "updated_hosts": changed, "found": found}, "\n".join(lines))
    return 0


def cmd_disconnect(args) -> int:
    from lavett import hosts

    result = hosts.disconnect(args.host, home=_home(args))
    _out(args, result, f"✓ removed Lavett from {args.host} (other settings untouched)")
    return 0


def cmd_hosts(args) -> int:
    from lavett import hosts
    from lavett.util import data_home

    from lavett import capture
    from lavett.util import iso

    rows = hosts.detect()
    matrix = {m["id"]: m for m in hosts.matrix()}
    kept = hosts.legacy_clients(_home(args) or data_home())
    ws = capture.Workspace.at(args.workspace, home=_home(args))
    seen = hosts.activity(ws)
    policy = capture.policy(ws)
    for row in rows:
        row["readiness"] = hosts.readiness(row, seen, policy)
        row["activity"] = {k: (iso(v) if isinstance(v, float) else v) for k, v in seen.get(row["id"], {}).items()}
    if args.json:
        _out(args, {"hosts": rows, "capabilities": matrix, "kept_from_0_1": kept, "workspace": str(ws.root)})
        return 0
    for row in rows:
        cap = matrix[row["id"]]
        print(f"{row['name']} [{row['readiness']}{', v' + row['version'] if row.get('version') else ''}]")
        activity = row["activity"]
        if activity.get("last_hook"):
            print(f"  last hook here: {activity['last_event']} at {activity['last_hook']}"
                  + (f"; last context given at {activity['last_context']}" if activity.get("last_context") else ""))
        for key in ("capture_prompts", "inject_context", "replace_tool_output", "capture_user_replies", "usage",
                    "model_switching"):
            print(f"  {key.replace('_', ' ')}: {cap[key]}")
        if cap.get("notes"):
            print(f"  note: {cap['notes']}")
    for row in kept:
        print(f"{row['client']} [connected by Lavett 0.1; not managed by this version]")
        print("  its entries call this installation through the 0.1 entry points, which are kept: a prompt hook "
              "still captures and recalls, an MCP entry starts this version's server")
        for name in row["files"] + row["settings"]:
            print(f"  {name}")
    return 0


# --------------------------------------------------------------------------- state
def cmd_status(args) -> int:
    memory = _memory(args)
    status = memory.status()
    if args.json:
        _out(args, status)
        return 0
    counts = status.get("counts") or {}
    pol = status["policy"]
    print(f"Workspace: {status['workspace']}")
    print(f"Capture: {'on' if pol['capture'] else 'off (' + (pol['reason'] or 'paused') + ')'}; "
          f"recall: {'on' if pol['recall'] else 'off'}")
    if status["exists"]:
        print(f"Remembered: {counts.get('live', 0)} items ({status['size']}), {counts.get('current_items', 0)} current "
              f"decisions/open items, {counts.get('retracted', 0)} retracted, {counts.get('purged', 0)} erased")
        print(f"Last capture: {status.get('last_capture') or 'never'}; queued: {status['queue']}")
    else:
        print("Nothing remembered yet." + (" A Lavett 0.1 store will be imported on first use." if status.get("legacy")
                                            else ""))
    if status.get("current_withheld"):
        print("Current state is withheld: see `lavett current`.")
    if status.get("capture_refused"):
        from lavett.store import CAPTURE_REFUSED

        print(CAPTURE_REFUSED)
    if status.get("backpressure"):
        print("Backpressure: " + status["backpressure"])
    semantic = status.get("semantic_state") or {}
    vectors = semantic.get("indexed")
    print("Recall by meaning: " + {"on": "on" + (f" ({vectors})" if vectors else ""),
                                    "off by choice": "off (your choice; `lavett setup --semantic` turns it on)",
                                    "runtime missing": "not set up (`lavett setup --semantic`)",
                                    "model missing": "not set up (`lavett setup --semantic` gets the 23 MB model)"}.get(
        semantic.get("state", ""), "unknown"))
    models = status.get("models") or {}
    if models:
        print("Local models: " + ", ".join(f"{k} {v}" for k, v in models.items()) + " (`lavett models`)")
    print(f"hms interoperability: {status.get('hms', 'off')}")
    return 0


def cmd_doctor(args) -> int:
    if args.compact:
        done = _memory(args).compact()
        print("Database file rewritten; erased content no longer remains in it." if done else
              "Another Lavett process still has the database open; close it and run this again.")
        return 0 if done else 4
    report = _memory(args).doctor(rebuild=args.rebuild)
    if args.json:
        _out(args, report)
    else:
        for check in report["checks"]:
            print(f"{'✓' if check['ok'] else '✗'} {check['check']}: {check['detail']}" +
                  (f"  → {check['fix']}" if check.get("fix") else ""))
    return 0 if report["ok"] else 4


def cmd_switch(args) -> int:
    memory = _memory(args)
    verb = args.verb
    if verb in ('resume', 'on') and not args.session:
        from lavett.legacy_policy import resume

        resume(memory.ws, everywhere=args.everywhere)
    if args.session:
        state = memory.ws.session_state(args.session)
        state.update({"off": verb == "off", "paused": verb == "pause"} if verb in ("off", "pause") else
                     {"off": False, "paused": False})
        memory.ws.save_session_state(args.session, state)
        scope = f"session {args.session}"
    elif args.everywhere:
        from lavett.capture import set_global

        if verb in ("pause", "resume"):
            set_global(_home(args), "paused", verb == "pause")
        else:
            set_global(_home(args), "enabled", verb == "on")
            if verb == "on":
                set_global(_home(args), "paused", False)
        scope = "every workspace"
    else:
        values = {"pause": {"paused": True}, "resume": {"paused": False}, "off": {"off": True},
                  "on": {"off": False, "paused": False}}[verb]
        memory.ws.update_settings(**values)
        scope = str(memory.ws.root)
    meaning = {"pause": "capture paused (recall continues)", "resume": "capture resumed",
               "off": "off: no capture and no recall", "on": "on: capture and recall"}[verb]
    _out(args, {"scope": scope, "state": verb}, f"Lavett {meaning} for {scope}.")
    return 0


# --------------------------------------------------------------------------- writing
def cmd_add(args) -> int:
    memory = _memory(args)
    if args.file:
        receipt = memory.ingest(args.file)
        _out(args, receipt, _receipt_text(receipt))
        return 0 if not receipt["failed"] else 1
    text = " ".join(args.text) if args.text else sys.stdin.read()
    result = memory.add(text, title=args.title or "")
    _out(args, result, f"Stored as your note: {result['handle']}" +
         (f" ({result['redactions']} credential(s) redacted)" if result["redactions"] else ""))
    return 0


def _when(value: str | None) -> float | None:
    """An ISO date or date-time (UTC when no zone is given), or Unix seconds."""
    if not value:
        return None
    from datetime import datetime, timezone

    try:
        return float(value)
    except ValueError:
        pass
    stamp = datetime.fromisoformat(value)
    return (stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)).timestamp()


def cmd_record(args) -> int:
    from lavett.validity import RecordError

    memory = _memory(args)
    try:
        result = memory.record(args.subject, args.value, scope=args.scope or (), effective_from=_when(args.since),
                               effective_until=_when(args.until), condition=args.condition,
                               replaces=args.replaces or (), origin="cli")
    except RecordError as exc:
        _out(args, {"stored": False, "error": str(exc)}, f"Not recorded: {exc}")
        return 2
    _out(args, result, f"Recorded {result['handle']}: {result['text']}")
    return 0


def cmd_applicable(args) -> int:
    from lavett.validity import RecordError

    memory = _memory(args)
    switches: dict[str, str | None] = {}
    for item in args.switch or ():
        name, _, state = item.partition("=")
        switches[name.strip().casefold()] = None if state.strip().casefold() in ("", "unknown") else state.strip().casefold()
    try:
        result = memory.applicable(args.subject, scope=args.scope or (), at=_when(args.at),
                                   known_at=_when(args.known_at), switches=switches)
    except RecordError as exc:
        _out(args, {"error": str(exc)}, f"Cannot evaluate: {exc}")
        return 2
    lines = [f"{result['subject']}: {result['answer'] if result['answer'] is not None else result['status']}"
             + (f" ({result['reason']})" if result["reason"] else "")]
    lines += [f"  supported by {h}" for h in result["support"]]
    _out(args, result, "\n".join(lines))
    return 0 if result["status"] == "applies" else 1


def _receipt_text(receipt: dict[str, Any]) -> str:
    lines = [f"Read {len(receipt['read'])}, unchanged {len(receipt['unchanged'])}, skipped {len(receipt['skipped'])}, "
             f"failed {len(receipt['failed'])}"]
    for item in receipt["read"][:20]:
        lines.append(f"  + {item['path']} → {item['handle']} ({item['format']})")
    for item in receipt["skipped"][:20]:
        lines.append(f"  - {item['path']}: {item['reason']}")
    for item in receipt["failed"][:20]:
        lines.append(f"  ✗ {item['path']}: {item['reason']}")
    return "\n".join(lines)


def cmd_ingest(args) -> int:
    receipt = _memory(args).ingest(args.paths, include_hidden=args.hidden, limit=args.limit, cursor=args.cursor)
    if receipt.get("truncated") and not args.json:
        print(f"Traversal incomplete. Resume with --cursor {receipt['next_cursor']}")
    _out(args, receipt, _receipt_text(receipt))
    return 0 if not receipt["failed"] else 1


def cmd_sync(args) -> int:
    _out(args, _memory(args).sync(), None)
    return 0


# --------------------------------------------------------------------------- reading
def cmd_search(args) -> int:
    from lavett.retrieval import explain

    memory = _memory(args)
    result = memory.search(" ".join(args.query), limit=args.limit, effort=args.effort)
    if args.json:
        _out(args, result.as_dict())
        return 0
    if not result.hits:
        print("No stored evidence matched.")
        return 1
    for hit in result.hits:
        text = " ".join(hit.text.split())
        print(f"{hit.handle}  [{hit.role} · {hit.kind}]  {text[:240]}{'…' if len(text) > 240 else ''}")
    if args.explain:
        print("\n" + "\n".join(explain(result)))
    if not result.sufficient:
        print("\n(weak match: some query terms have no stored evidence)")
    return 0


def cmd_turns(args):
    p = _memory(args).turns(" ".join(args.query), budget=args.budget, method=args.method)
    _out(args, p.as_dict(), p.text or p.bypass)
    return 0


def cmd_receipt(args):
    memory = _memory(args)
    if args.verify:
        result = memory.verify_receipt(json.loads(Path(args.handle).read_text(encoding="utf-8")))
        _out(args, result)
        return 0 if result["valid"] else 4
    _out(args, memory.receipt(args.handle))
    return 0


def cmd_recover(args):
    result = _memory(args).recover(args.handle, operation=args.operation, field=args.field, value=args.value,
                                   start=args.start, limit=args.limit)
    _out(args, result)
    return 0 if result["available"] else 4


def cmd_context(args) -> int:
    memory = _memory(args)
    packet = memory.packet(" ".join(args.query), budget=args.budget, mode="prompt" if args.as_hook else "explicit",
                           whole_history=bool(getattr(args, "all", False)))
    if args.json:
        _out(args, packet.as_dict())
    else:
        print(packet.text or f"(no packet: {packet.bypass})")
    return 0


def cmd_brief(args) -> int:
    packet = _memory(args).brief(budget=args.budget)
    _out(args, packet.as_dict(), packet.text or "(nothing remembered yet)")
    return 0


def cmd_ask(args) -> int:
    """An extractive answer: the most relevant current decision and its evidence, or an honest 'not found'."""
    memory = _memory(args)
    question = " ".join(args.question)
    packet = memory.packet(question, budget=args.budget)
    result = {"question": question, "packet": packet.as_dict()}
    if args.json:
        _out(args, result)
        return 0
    if not packet.text:
        print("Nothing stored answers this. (Lavett does not guess.)")
        return 1
    print(packet.text)
    print("\nEach line quotes a stored source; open one with `lavett source <handle>`.")
    return 0


def cmd_current(args) -> int:
    memory = _memory(args)
    data = memory.current(limit=args.limit, scope=args.scope, as_of=args.as_of, known_at=args.known_at)
    if args.json:
        _out(args, data)
        return 0
    if data.get("withheld"):
        from lavett.store import CAPTURE_REFUSED

        print(data["withheld"]["message"])
        if data["withheld"].get("reason") != "behind":
            print(CAPTURE_REFUSED)
        return 3
    titles = {"qualified": "Conditions and scheduled changes", "in_force": "In force", "ruled_out": "Ruled out", "goals": "Goals", "open": "Open",
              "done": "Done", "replaced": "Replaced (history)", "proposals": "Assistant proposals (not decided)"}
    shown = False
    for group in data.get("contested") or []:
        shown = True
        print("Contested (both still stand; decide which holds)")
        for item in group:
            print(f"  - {item['text'].strip()}  ({item['handle']}, {item['date']})")
    for key, title in titles.items():
        items = data.get(key) or []
        if not items:
            continue
        shown = True
        print(title)
        for item in items:
            extra = f"  ← replaced by {item['replaced_by']['handle']}" if item.get("replaced_by") else ""
            if item.get("changed_in_part_by"):
                other = item["changed_in_part_by"]
                extra = f"\n      ← changed in part by: {other['text'].strip()}  ({other['handle']})"
            elif item.get("possibly_changed_by"):
                other = item["possibly_changed_by"]
                extra = f"\n      ← possibly changed by: {other['text'].strip()}  ({other['handle']})"
            elif item.get('confirmed_by') or item.get('pinned_by'):
                verb = 'confirmed' if item.get('confirmed_by') else 'pinned'
                other = item.get('confirmed_by') or item['pinned_by']
                extra = f"\n      ← {verb} by your retained action: {other['handle']}"
            elif item.get("later"):
                other = item["later"]
                extra = f"\n      → said later, may change this: {other['text'].strip()}  ({other['handle']}, {other['date']})"
                if other.get("accepted_by"):  # the assistant's proposal, accepted by a go-ahead of the person's
                    extra = (f"\n      → accepted later, may change this: the assistant's “{other['text'].strip()}”  "
                             f"({other['handle']}, {other['date']})")
            if item.get("accepts"):
                extra += f"\n      accepts the assistant's: {item['accepts']['text'].strip()}  ({item['accepts']['handle']})"
            print(f"  - {item['text'].strip()}  ({item['handle']}, {item['date']}){extra}")
    typed = data.get("typed") or []
    if typed:
        shown = True
        print("Typed decisions")
        if data.get("typed_withheld"):
            print(f"  Answers withheld: {data['typed_withheld']}")
        elif data.get("typed_answers"):
            print(f"  What they say at {data.get('typed_at', 'now')} (derived by exact rules from the records below):")
        for answer in data.get("typed_answers") or []:
            cited = ", ".join(answer["support"]) + ("; scheduled " + ", ".join(answer["related"])
                                                    if answer.get("related") else "")
            print(f"  = {answer['line']}" + (f"  ({cited})" if cited.strip("; ") else ""))
        print("  Recorded (exact text):")
        for item in typed:
            replaced = item.get("changed_in_region_by") or []
            extra = f"\n      ← replaced in part of its region by {', '.join(replaced)}" if replaced else ""
            print(f"  - {item['text']}  ({item['handle']}, {item['issued']}){extra}")
    if not shown:
        print("Nothing decided or open on record yet.")
    return 0


def cmd_source(args) -> int:
    result = _memory(args).source(args.handle, lines=_lines(args.lines), context=args.context,
                                  include_retracted=args.include_retracted, raw=args.raw)
    if args.json or not result.get("found"):
        _out(args, result, None if args.json else result.get("reason"))
        return 0 if result.get("found") else 1
    if result.get("text") is None:
        print(result.get("reason"))
        return 1
    if args.raw:
        sys.stdout.write(result["text"])  # the exact stored bytes, nothing added
        return 0
    print(f"{result['handle']} · {result['provenance']} · {result['date']} · sha256 {result['sha256']}")
    if result.get("locator"):
        print(f"original location: {result['locator']}")
    print(result["text"])
    return 0


def cmd_output(args) -> int:
    result = _memory(args).output(args.handle, lines=_lines(args.lines), grep=args.grep or "", raw=args.raw)
    if args.json or not result.get("found"):
        _out(args, result, None if args.json else result.get("reason"))
        return 0 if result.get("found") else 1
    if args.raw:
        sys.stdout.write(result.get("text") or "")  # the exact stored bytes, nothing added
        return 0
    print(result.get("text") or "")
    return 0


def cmd_verify_quote(args) -> int:
    result = _memory(args).verify_quote(args.handle, " ".join(args.quote))
    _out(args, result, ("✓ verified (" + result.get("match", "") + ")" if result["verified"] else
                        "✗ not verified: " + result.get("reason", "")) + f"\n{result.get('note', '')}")
    return 0 if result["verified"] else 4


def cmd_check(args) -> int:
    text = sys.stdin.read() if args.file in (None, "-") else Path(args.file).read_text(encoding="utf-8")
    report = _memory(args).check(text)
    if args.json:
        _out(args, report)
    else:
        print(f"{report['verified']}/{report['citations']} citations verified")
        for check in report["checks"]:
            mark = "✓" if check.get("verified") else "✗"
            print(f"  {mark} {check['handle']}: {check.get('match') or check.get('reason', '')}" +
                  (f"  ⚠ {check['warning']}" if check.get("warning") else ""))
        if report["uncited_sentences"]:
            print(f"{len(report['uncited_sentences'])} sentence(s) carry no citation.")
        print(report["note"])
    return 0 if report["failed"] == 0 else 4


def cmd_decide(args) -> int:
    memory = _memory(args)
    if args.file:
        questions = json.loads(Path(args.file).read_text(encoding="utf-8"))
    else:
        if not args.question:
            print("give --file QUESTIONS.json or a question", file=sys.stderr)
            return 2
        kind = "choice" if args.option else "yesno"
        if args.multi:
            kind = "multi"
        if args.number:
            kind = "number"
        question: dict[str, Any] = {"type": kind, "question": " ".join(args.question), "options": args.option or []}
        if args.score is not None:
            question.update(type="score", min=args.score[0], max=args.score[1])
        questions = [question]
    answers = memory.decide(questions)
    if args.json:
        _out(args, answers)
    else:
        for a in answers:
            value = a.get("answer")
            shown = "abstain (" + a.get("abstain", "") + ")" if value in (None, []) and a.get("abstain") else \
                json.dumps(value, ensure_ascii=False)
            print(f"{a['id']}: {shown}  confidence {a['confidence']} ({a.get('judged_by', 'rule')}, "
                  f"{a.get('calibration', 'uncalibrated')}) — {a['basis']}")
            for entry in a.get("evidence", [])[:5]:
                if isinstance(entry, dict):
                    quote = f" “{entry['quote'][:100]}”" if entry.get("quote") else ""
                    print(f"    {entry.get('stance', '')} {entry['handle']}{quote}")
                else:
                    print(f"    {entry}")
    return 0


# --------------------------------------------------------------------------- privacy
def cmd_retract(args) -> int:
    memory = _memory(args)
    if args.undo:
        _out(args, memory.unretract(args.handle), f"Restored {args.handle}.")
    else:
        result = memory.retract(args.handle, reason=args.reason or "")
        _out(args, result, f"Retracted {result['scope']} of {args.handle}: no longer recalled (reversible with "
                           f"`lavett retract --undo {args.handle}`).")
    return 0


def cmd_retracted(args) -> int:
    items = _memory(args).retracted()
    _out(args, items, "\n".join(f"{i['handle']}  {i['scope']}  {i['date']}" for i in items) or "Nothing retracted.")
    return 0


def cmd_purge(args) -> int:
    memory = _memory(args)
    result = memory.purge(args.handle, session=args.session, everything=args.all, confirm=args.yes,
                          snapshots=args.snapshots, legacy=args.legacy, integration="hms" if args.hms else None)
    if args.json:
        _out(args, result)
        return 4 if result.get("refused") else 0 if not result.get("preview") else 3
    revived = result.get("would_return_to_current") or []

    def explain() -> None:
        print("Erasing this would change how these surviving lines stand:")
        for item in revived:
            print(f"  {item['handle']}  {item['date']}  {item['text'].strip()}  "
                  f"({item.get('stands_as', '?')} now, would be {item.get('would_become', '?')})")
        print("Nothing of an erased line may be kept to prevent that. Erase those lines first (`lavett purge HANDLE "
              "--yes`), then repeat this.")

    if result.get("refused"):
        print("Nothing was erased.")
        explain()
        return 4
    if result.get("preview"):
        print(f"Would permanently erase {result['events']} occurrence(s) of {result['contents']} content item(s) and "
              f"everything derived from them (index, state, caches, {result['queued_matches']} queued capture(s)).")
        for example in result["examples"]:
            print(f"  {example['handle']}  {example['role']}/{example['kind']}  {example['date']}")
        if revived:
            explain()
            print("As it stands, --yes would be refused.")
        if result["snapshots_may_contain"]:
            print(f"{len(result['snapshots_may_contain'])} snapshot file(s) may contain it (add --snapshots to delete "
                  f"them).")
        if result["legacy_store"]:
            print("The Lavett 0.1 database may still contain it (add --legacy to delete that file).")
        print("Nothing changed. Add --yes to erase.")
        return 3
    print(f"Erased {result['purged']} occurrence(s). Only a non-reversible identity is kept so it cannot come back "
          f"through an import or a replayed capture.")
    if not result.get("file_rewritten", True):
        print("Another Lavett process kept the database file open, so its old pages may still hold the erased text; "
              "close Lavett's MCP server and inspector and run `lavett doctor --compact`.")
    if result["remaining_copies"]:
        print("Copies may remain in: " + ", ".join(result["remaining_copies"]))
    return 0


def cmd_forget(args) -> int:
    result = _memory(args).forget_workspace(confirm=args.yes)
    if args.json:
        _out(args, result)
    elif result.get("refused"):
        print(result["reason"], file=sys.stderr)
    elif result.get("preview"):
        print(f"Would erase all Lavett memory for {result['workspace']} ({result['bytes']} bytes in "
              f"{result['directory']}). Nothing changed. Add --yes to erase.")
        return 3
    elif result["forgotten"]:
        print(f"Erased all Lavett memory for {result['workspace']}.")
    else:
        print(f"Lavett memory for {result['workspace']} is already absent.")
    return 3 if result.get("refused") else 0


# --------------------------------------------------------------------------- portability
def cmd_export(args) -> int:
    manifest = _memory(args).export(args.target)
    _out(args, manifest, f"Exported {sum(manifest['counts'].values())} items to {args.target} "
                         f"(snapshot {manifest['snapshot_id'][:16]}).")
    return 0


def cmd_import(args) -> int:
    from lavett.snapshot import ImportRefused
    from lavett.store import CAPTURE_REFUSED

    try:
        result = _memory(args).import_(args.source, accept_unprovable=args.accept_unprovable)
    except ImportRefused as refused:
        _out(args, {"refused": True, "added": 0, "reason": str(refused)}, str(refused))
        return 4
    text = (f"Imported {result['added']} new, {result['duplicates']} already present, "
            f"{result['refused']} refused (erased content).")
    if result.get("withheld"):
        text += "\n" + result["withheld"]["message"] + "\n" + CAPTURE_REFUSED
    _out(args, result, text)
    return 0


def cmd_snapshot(args) -> int:
    from lavett import snapshot

    memory = _memory(args)
    if args.action == "create":
        result = memory.snapshot()
        _out(args, result, f"Snapshot {result['snapshot_id'][:16]} at {result['path']} (verified: {result['verified']}).")
    elif args.action == "list":
        chain = memory.snapshots()
        _out(args, chain, "\n".join(f"{c['path']}  ok={c.get('ok')}  parent_ok={c.get('parent_ok', '-')}"
                                    for c in chain) or "No snapshots yet.")
    elif args.action == "verify":
        result = snapshot.verify(Path(args.paths[0]))
        _out(args, result, ("✓ verified" if result["ok"] else "✗ " + "; ".join(result["problems"])) +
             f" ({result['events']} events)")
        return 0 if result["ok"] else 4
    elif args.action == "diff":
        result = snapshot.diff(Path(args.paths[0]), Path(args.paths[1]))
        _out(args, result, f"+{result['added']} −{result['removed']} ~{result['state_changed']}; current decisions "
                           f"added {len(result['current_added'])}, removed {len(result['current_removed'])}")
    return 0


def cmd_migrate(args) -> int:
    from lavett import migrate_v1
    from lavett.api import Lavett
    from lavett.util import data_home, read_json

    home = _home(args) or data_home()
    targets = []
    if args.all:
        for directory in sorted((home / "workspaces").glob("*")):
            identity = read_json(directory / "workspace.json", {}) or {}
            if (directory / "memory.sqlite").exists() and identity.get("workspace"):
                targets.append(identity["workspace"])
    else:
        targets.append(args.workspace or os.getcwd())
    reports = []
    for root in targets:
        if not Path(root).is_dir():
            reports.append({"workspace": root, "skipped": "workspace directory no longer exists"})
            continue
        memory = Lavett(root, home=home)
        if not memory.ws.legacy_db.exists():
            reports.append({"workspace": root, "skipped": "no 0.1 store"})
            continue
        if args.dry_run:
            reports.append({"workspace": root, **migrate_v1.plan(memory.ws.legacy_db)})
            continue
        if migrate_v1.up_to_date(memory.ws, memory.store) and not args.again:
            # (a 0.1 store that has changed since it was imported is imported again, like the worker does)
            reports.append({"workspace": root, "skipped": "already migrated"})
            continue
        report = migrate_v1.migrate(memory.ws, memory.store)
        with memory.store.write():
            memory.store.set_meta("legacy_migrated", json.dumps(report, sort_keys=True))
        reports.append({"workspace": root, **report})
        memory.close()
    _out(args, reports, "\n".join(json.dumps(r, sort_keys=True) for r in reports))
    return 0


# --------------------------------------------------------------------------- impact, ui, lifecycle
def cmd_impact(args) -> int:
    data = _memory(args).impact()
    if args.json or data.get("empty"):
        _out(args, data)
        return 0
    p, o = data["packets"], data["tool_output"]
    print(f"Hook latency: {data['hook_latency_ms'] or 'no data'}")
    print(f"Context generated: {p['generated']} packets (~{p['tokens_added_estimate']} tokens) and {p['briefs']} briefs "
          f"(~{p['brief_tokens_estimate']} tokens); prompts left alone: "
          f"{sum(v for k, v in p['decisions'].items() if k != 'injected')}")
    print(f"Tool output removed: {o['reductions']} outputs, {o['bytes_removed']:,} bytes (~{o['tokens_removed_estimate']:,} "
          f"tokens, estimate)")
    print(f"Net context change (estimate): {data['context_delta_tokens_estimate']:+,} tokens")
    if data["model_reported_usage"]:
        for model, counts in data["model_reported_usage"].items():
            print(f"Model-reported usage, {model}: " + ", ".join(f"{k.split('.', 1)[1]} {int(v):,}" for k, v in
                                                                  sorted(counts.items())))
            print(f"  estimated price: {data['estimated_price_usd'].get(model)}")
    print(f"Actual charges: {data['actual_charges']}. Allowance: {data['allowance']}.")
    print(f"Savings from avoided reads/tool calls: {data['counterfactual']}.")
    return 0


def cmd_inspect(args) -> int:
    from lavett.inspector import serve

    return serve(_memory(args), port=args.port, open_browser=not args.no_open)


def cmd_update(args) -> int:
    from lavett import hosts
    from lavett.util import data_home, read_json

    home = _home(args) or data_home()
    if args.source:
        installer = _installer()
        if installer is None:
            print("Cannot tell how Lavett was installed; reinstall it with your package manager, then run "
                  "`lavett update` again.", file=sys.stderr)
            return 2
        command = installer + [args.source]
        print("running: " + " ".join(command))
        completed = subprocess.run(command)
        if completed.returncode != 0:
            return completed.returncode
        # The new code re-wires the hosts in a fresh process.
        return subprocess.run([sys.executable, "-m", "lavett", "update"] + (["--home", str(home)] if args.home else
                                                                            [])).returncode
    record = read_json(home / "install.json", {}) or {}
    rewired = []
    errors = []
    for host_id, info in (record.get("hosts") or {}).items():
        try:
            hosts.connect(host_id, home=home, commands=True)
            rewired.append(host_id)
        except (RuntimeError, ValueError) as exc:
            errors.append({"host": host_id, "error": str(exc)})
    recorded = set((hosts.legacy_record(home).get("clients")) or [])
    for row in hosts.detect(versions=False):
        # ... and what Lavett 0.1 had connected: its hook commands, and its MCP entry in an app this version manages.
        legacy = row.get("hooks", {}).get("legacy_command") or (row["id"] in recorded and row["mcp_configured"])
        if legacy and row["id"] not in rewired:
            hosts.connect(row["id"], home=home)
            rewired.append(row["id"])
    kept = hosts.legacy_clients(home)
    note = ""
    if kept:
        note = ("\nConnected by Lavett 0.1 and still working through its entry points, which this version keeps: "
                f"{', '.join(row['client'] for row in kept)}. This version does not manage those apps: their entries "
                "stay as 0.1 wrote them (`lavett hosts` lists them; `lavett uninstall` takes Lavett's files away).")
    if errors:
        _out(args, {"version": __version__, "rewired": rewired, "errors": errors})
        return 1
    _out(args, {"version": __version__, "rewired": rewired, "kept_from_0_1": kept},
         f"Lavett {__version__}: integrations pointed at this installation ({', '.join(rewired) or 'none connected'}). "
         f"0.1 stores migrate in the background on first use (`lavett migrate --all` does it now)." + note)
    return 0


def _installer() -> list[str] | None:
    prefix = Path(sys.prefix)
    if "uv/tools" in str(prefix).replace("\\", "/") and shutil.which("uv"):
        return ["uv", "tool", "install", "--force", "--reinstall"]
    if "pipx/venvs" in str(prefix).replace("\\", "/") and shutil.which("pipx"):
        return ["pipx", "install", "--force"]
    return [sys.executable, "-m", "pip", "install", "--upgrade", "--force-reinstall"]


def _check_data_home_erasure(home: Path, confirmation: str) -> None:
    """An exact target plus positive Lavett ownership, before any side effects."""
    from lavett.util import read_json, workspace_key

    resolved = home.resolve()
    if confirmation not in (str(home), str(resolved)):
        raise ValueError(f'confirmation must match the exact Lavett directory {home}')
    if (home.is_symlink() or not home.is_dir() or resolved == Path(resolved.anchor) or
            resolved in (Path.home().resolve(), *Path.home().resolve().parents) or
            Path.cwd().resolve().is_relative_to(resolved) or Path(sys.prefix).resolve().is_relative_to(resolved)):
        raise ValueError('refusing to remove a shared, linked or active installation directory')
    known = {'install.json', 'installation.json', 'config.json', 'config.lock', 'config.toml', 'capture-policy.json',
             'capture-policy.lock', 'workspaces', 'backups', 'snapshots', 'models', 'router.json',
             'txn', 'hook-health', 'installer.lock', 'measurements'}
    unknown = sorted(p.name for p in home.iterdir() if p.name not in known)
    if unknown:
        raise ValueError('refusing to erase a shared directory containing non-Lavett entries: ' + ', '.join(unknown))
    owned = False
    for name in ('install.json', 'installation.json'):
        value = read_json(home / name, {}) or {}
        if isinstance(value, dict):
            owned |= (name == 'install.json' and isinstance(value.get('hosts'), dict) and
                      isinstance(value.get('python'), str) and isinstance(value.get('version'), str))
            owned |= (name == 'installation.json' and value.get('version') in (1, 2) and
                      isinstance(value.get('entries'), list) and isinstance(value.get('clients'), list))
    directory = home / 'workspaces'
    if directory.is_dir() and not directory.is_symlink():
        for folder in directory.iterdir():
            if folder.name == '.lavett-runtime-ownership' and not folder.is_symlink():
                continue  # the 0.1 process-ownership registry, not a workspace
            if not folder.is_dir() or folder.is_symlink():
                raise ValueError('refusing to erase an unrecognised workspace entry')
            value = read_json(folder / 'workspace.json', {}) or {}
            if (not isinstance(value, dict) or not isinstance(value.get('workspace'), str) or
                    value.get('key') != folder.name or workspace_key(Path(value['workspace'])) != folder.name):
                raise ValueError('refusing to erase a workspace without verified Lavett ownership')
            owned = True
    if not owned:
        raise ValueError(f'{home} has no verified Lavett ownership; nothing was deleted')


def cmd_uninstall(args) -> int:
    from lavett import hosts
    from lavett.util import data_home

    home = _home(args) or data_home()
    if args.purge_data and (not args.yes or getattr(args, 'confirm_home', None) is None):
        _out(args, {"preview": True, "data": str(home)}, f"Would disconnect clients and erase data in {home}. "
             f"Confirm the exact directory with --yes --confirm-home {str(home)!r}.")
        return 3
    if args.purge_data:
        _check_data_home_erasure(home, args.confirm_home)
    removed = []
    failures = []
    for host in hosts.HOSTS:
        try:
            result = hosts.disconnect(host.id, home=home)
        except RuntimeError as exc:
            failures.append({"host": host.id, "error": str(exc)})
            continue
        if (result.get("hooks") or {}).get("removed") or (result.get("mcp") or {}).get("removed") or result.get("commands"):
            removed.append(host.id)
    from lavett import experiments

    if failures:
        _out(args, {"removed": removed, "errors": failures})
        return 1
    if experiments.agent_installed(home):
        experiments.disable(home)
        removed.append("lavett-quick subagent")
    old = hosts.remove_legacy_files(home)
    message = [f"Removed Lavett from: {', '.join(removed) or 'no client configuration'}."]
    if old["moved"]:
        message.append(f"Files Lavett 0.1 had created for other apps were moved to {old['backup']}: "
                       f"{', '.join(old['moved'])}.")
    if old["left"]:
        message.append("Lavett 0.1 also set values in these files of other apps; they are yours and were not "
                       f"edited (remove the Lavett entries by hand if you no longer want them): {', '.join(old['left'])}.")
    if args.purge_data:
        if home.exists():
            _check_data_home_erasure(home, args.confirm_home)
            shutil.rmtree(home)
        message.append(f"Deleted all Lavett data in {home}.")
    else:
        message.append(f"Your memory is kept in {home} (`lavett uninstall --purge-data` previews permanent removal).")
    if args.remove_package:
        installer = _installer()
        if installer and installer[0] == "uv":
            subprocess.run(["uv", "tool", "uninstall", "lavett"], check=True)
        elif installer and installer[0] == "pipx":
            subprocess.run(["pipx", "uninstall", "lavett"], check=True)
        else:
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "lavett"], check=True)
        message.append("Package removed.")
    else:
        message.append("To remove the program too: `lavett uninstall --remove-package` (or your package manager).")
    _out(args, {"removed": removed, "purged": bool(args.purge_data), "from_0_1": old}, "\n".join(message))
    return 0


def cmd_work(args) -> int:
    memory = _memory(args)
    items = memory.procedures(" ".join(args.query)) if args.gui else memory.work(" ".join(args.query))
    _out(args, items, None)
    return 0


def cmd_route(args) -> int:
    """Routing experiment: advice, calibration from outcomes, and the Claude Code subagent integration."""
    from lavett import experiments
    from lavett.util import data_home, write_json

    home = _home(args) or data_home()
    verb = args.prompt[:1]
    if verb == ["enable"]:
        result = experiments.enable(home)
        _out(args, result, f"routing experiment on; Claude Code subagent installed at {result['agent']} "
                           "(the prompt hook names it on routine requests; the model decides). Codex: advice only.")
        return 0
    if verb == ["disable"]:
        result = experiments.disable(home)
        _out(args, result, "routing experiment off" + ("; subagent removed" if result["agent_removed"] else ""))
        return 0
    if verb == ["fit"]:
        if args.prompt[1:2] == ["--history"] or args.history:
            memory = _memory(args)
            rows = experiments.history_rows(memory.store, memory.config())
            source = f"{len(rows)} local outcomes"
        elif len(args.prompt) > 1:
            rows = [json.loads(l) for l in Path(args.prompt[1]).read_text(encoding="utf-8").splitlines() if l.strip()]
            source = args.prompt[1]
        else:
            print("give a labelled JSONL file or --history", file=sys.stderr)
            return 2
        result = experiments.fit_rows(rows)
        write_json(home / "router.json", result)
        _out(args, result, f"router fitted on {result['train']} requests from {source}; held-out Brier "
                           f"{result['brier_held_out']} (prior {result['brier_prior_held_out']}); saved to "
                           f"{home / 'router.json'}")
        return 0
    advice = experiments.route(" ".join(args.prompt), weights=experiments.load_weights(home), host=args.host_id)
    _out(args, advice, f"{advice['tier']} model (p_strong {advice['p_strong']}, {advice['basis']}) — "
                       f"{advice['host_support']}")
    return 0


def cmd_models(args) -> int:
    """Optional local models: what is installed and in use, and getting or removing one."""
    from lavett import models
    from lavett.capture import global_config
    from lavett.util import data_home

    home = _home(args) or data_home()
    action = args.action
    if action == "get":
        if args.kind not in models.SPECS:
            print(f"choose one of: {', '.join(models.SPECS)}", file=sys.stderr)
            return 2
        spec = models.SPECS[args.kind]
        size = sum(spec.files[f][0] for f in spec.files if not f.endswith(".onnx")) + \
            spec.files[args.variant or spec.onnx.get(models.cpu_family(), "onnx/model.onnx")][0]
        if args.source:
            result = models.fetch(args.kind, home, variant=args.variant, source=Path(args.source).expanduser())
            _out(args, result, f"✓ {args.kind}: {spec.repo} installed from {args.source} (verified) at {result['path']}")
            return 0
        if not args.yes:
            print(f"Would download {spec.repo} at revision {spec.revision[:12]} ({spec.license}, about "
                  f"{size / 1e6:.0f} MB) from Hugging Face into {models.models_dir(home)}. Only the pinned public "
                  f"files are requested; each is size- and hash-checked. Add --yes to download.")
            return 3
        if not models.runtime_ok():
            print("note: the runtime is not installed yet: `pip install 'lavett[semantic]'` (onnxruntime, tokenizers, "
                  "numpy). Downloading anyway.", file=sys.stderr)
        import time

        last = [0.0]

        def progress(name: str, done: int, total: int) -> None:
            if not args.json and (done == total or time.monotonic() - last[0] > 2):
                last[0] = time.monotonic()
                print(f"  {name}: {done / 1e6:.1f}/{total / 1e6:.1f} MB", file=sys.stderr)

        result = models.fetch(args.kind, home, variant=args.variant, progress=progress)
        _out(args, result, f"✓ {args.kind}: {spec.repo} ready at {result['path']} (verified)")
        return 0
    if action == "remove":
        result = models.remove(args.kind, home)
        _out(args, result, f"{'removed' if result['removed'] else 'nothing to remove at'} {result['path']}")
        return 0
    status = models.Models(global_config(home), home).status()
    if args.json:
        _out(args, status)
        return 0
    runtime = status["runtime"]
    print("runtime: " + ("ready" if all(runtime.values()) else "missing " + ", ".join(k for k, v in runtime.items()
                                                                                  if not v)
                         + " (`pip install 'lavett[semantic]'`)"))
    for kind in models.SPECS:
        row = status[kind]
        state = "in use" if row["in_use"] else ("installed, not in use" if row["installed"] else "not installed")
        print(f"{kind:<11} {state:<22} {row['model']}  — {row['purpose']}")
        if row.get("load_error"):
            print(f"{'':<11} load error: {row['load_error']}")
        if not row["installed"]:
            print(f"{'':<11} get it: lavett models get {kind}")
        elif not row["allowed"]:
            switch = {"nli": "lavett config decide_model auto  (optional inference, may answer unknowns incorrectly)",
                      "compressor": "lavett config experiments.learned_compression true  (experiment)",
                      "embedder": "lavett config semantic auto",
                      "reranker": "lavett config rerank cross-encoder  (optional extra inference)"}[kind]
            print(f"{'':<11} turn it on: {switch}")
    print(f"reranking: {status['rerank']}")
    return 0


def cmd_task(args) -> int:
    from lavett import task

    memory = _memory(args)
    if args.action == "new":
        result = task.new(memory, " ".join(args.rest), args.check or [], args.file or [],
                          absent=args.absent, environment=args.env, requires=args.requires, complete=args.complete)
        _out(args, result, f"task {result['id']} created ({result['handle']}); run `lavett task check {result['id']}`")
    elif args.action == "check":
        result = task.check(memory, int(args.rest[0]))
        _out(args, result, f"task {result['id']}: {result['status']}\n" + "\n".join(
            f"  {'✓' if c['exit'] == 0 else '✗'} {c['command']} (exit {c['exit']}, {c['handle']})" for c in result["checks"]))
        return 0 if result["status"] == "accepted" else 4
    else:
        rows = task.listing(memory)
        _out(args, rows, "\n".join(f"{r['id']:>4}  {r['status']:<9} {r['goal']}" for r in rows) or "No task contracts.")
    return 0


def cmd_config(args) -> int:
    from lavett.capture import global_config, set_global

    if args.key and args.value is not None:
        try:
            value = json.loads(args.value)
        except ValueError:
            value = args.value
        _out(args, set_global(_home(args), args.key, value))
    else:
        config = global_config(_home(args))
        if args.key:
            for part in args.key.split("."):
                config = config.get(part) if isinstance(config, dict) else None
        _out(args, config)
    return 0


def cmd_version(args) -> int:
    print(f"lavett {__version__}")
    return 0


def cmd_bench(args) -> int:
    from lavett.bench import main as bench_main

    return bench_main(args.bench_args)


def cmd_appeals(args) -> int:
    from lavett.appeals.cli import main as appeals_main

    return appeals_main(args.appeals_args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lavett", description="Local, source-exact memory and context for AI work.")
    parser.add_argument("--version", action="version", version=f"lavett {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--workspace", "-w", help="project directory (default: the current directory)")
    common.add_argument("--home", "--data-home", dest="home", help="Lavett data directory (default: LAVETT_HOME or ~/.local/state/lavett)")
    common.add_argument("--json", action="store_true", help="machine-readable output")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    def add(name, func, help_text, aliases=()):
        p = sub.add_parser(name, parents=[common], help=help_text, aliases=list(aliases))
        p.set_defaults(func=func)
        return p

    add("trial", cmd_trial, "run a disposable synthetic cross-client handoff")
    p = add("setup", cmd_setup, "connect the AI apps found on this machine (Claude Code, Codex)")
    p.add_argument("--semantic", action="store_true",
                   help="set up recall by meaning without asking (local embedding model; the recommended setup)")
    p.add_argument("--lexical", action="store_true", help="keep recall by matching words only (smallest install)")
    p.add_argument("--offline", action="store_true", help="download nothing (see `lavett models get --from`)")
    p.add_argument("--hosts", help="comma-separated host ids (default: detected native hosts)")
    p.add_argument("--preview", action="store_true", help="show data flow without connecting")
    p.add_argument("--capture", choices=["prompts", "dialog", "full"], help="new setup defaults to prompts and recorded replies")
    p.add_argument("--hms", action="store_true", help="also remember verified hms GUI runs")
    p = add("connect", cmd_connect, "connect one host (or `hms` for hms interoperability)")
    p.add_argument("host")
    p.add_argument("--hms", action="store_true")
    p.add_argument("--off", action="store_true", help="with `connect hms`: turn it off again")
    p.add_argument("--desktop", action="store_true", help="with `connect hms`: also keep runs on your own desktop")
    p.add_argument("--no-desktop", action="store_true", help="with `connect hms`: keep only hidden-session runs")
    p = add("disconnect", cmd_disconnect, "remove Lavett from one host")
    p.add_argument("host")
    add("hosts", cmd_hosts, "what each AI app can do with Lavett, and what is connected")
    add("status", cmd_status, "what Lavett remembers here and whether capture is on", aliases=("where",))
    p = add("doctor", cmd_doctor, "check the installation and this workspace's store")
    p.add_argument("--rebuild", action="store_true", help="rebuild derived indexes from sources")
    p.add_argument("--compact", action="store_true", help="rewrite the database file (finishes an erasure)")
    for verb, text in (("pause", "pause capture (recall continues)"), ("resume", "resume capture"),
                       ("off", "turn capture and recall off"), ("on", "turn capture and recall on")):
        p = add(verb, cmd_switch, text)
        p.set_defaults(verb=verb)
        p.add_argument("--session", help="only this host session id")
        p.add_argument("--everywhere", action="store_true", help="every workspace")
    p = add("add", cmd_add, "remember a note in your own words, or files (--file)", aliases=("remember",))
    p.add_argument("text", nargs="*")
    p.add_argument("--title")
    p.add_argument("--file", nargs="+", help="files or directories to store as sources")
    p = add("record", cmd_record, "record a typed decision: subject, value, scope, interval, condition, what it replaces")
    p.add_argument("subject", help="what the decision is about (e.g. storage)")
    p.add_argument("value", nargs="?", help="the chosen value; omit to withdraw what --replaces names, there")
    p.add_argument("--scope", action="append", metavar="DIMENSION=VALUE[,VALUE]",
                   help="where it applies, one dimension per flag (e.g. environment=production)")
    p.add_argument("--from", dest="since", metavar="WHEN", help="effective from (ISO date/time UTC, or Unix seconds)")
    p.add_argument("--until", metavar="WHEN", help="effective until, exclusive")
    p.add_argument("--if", dest="condition", metavar="SWITCH=on|off", help="only while a named switch is on or off")
    p.add_argument("--replaces", action="append", metavar="HANDLE",
                   help="a typed decision it changes, inside that decision's region only")
    p = add("applicable", cmd_applicable, "what your typed decisions say for a subject in one scope cell")
    p.add_argument("subject")
    p.add_argument("--scope", action="append", metavar="DIMENSION=VALUE")
    p.add_argument("--at", metavar="WHEN", help="the time asked about (default now)")
    p.add_argument("--known-at", metavar="WHEN", help="what was known by then (default now)")
    p.add_argument("--switch", action="append", metavar="NAME=on|off|unknown", help="a switch state (default unknown)")
    p = add("ingest", cmd_ingest, "store files or directories as exact, versioned sources")
    p.add_argument("paths", nargs="+")
    p.add_argument("--hidden", action="store_true")
    p.add_argument("--limit", type=int, default=5000)
    p.add_argument("--cursor")
    add("sync", cmd_sync, "commit queued captures now")
    p = add("search", cmd_search, "find stored evidence (exact handles)")
    p.add_argument("query", nargs="+")
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--effort", choices=("cheap", "auto", "full"), default="full")
    p.add_argument("--explain", action="store_true", help="why each result appeared")
    p = add("turns", cmd_turns, "look up intact historical messages")
    p.add_argument("query", nargs="+")
    p.add_argument("--method", choices=("turn", "session", "parent"), default="turn")
    p.add_argument("--budget", type=int, default=900)
    p = add("receipt", cmd_receipt, "issue a source receipt or replay a saved receipt")
    p.add_argument("handle", help="source handle or receipt JSON file with --verify")
    p.add_argument("--verify", action="store_true")
    p = add("recover", cmd_recover, "query a previously stored tool result without executing it")
    p.add_argument("handle")
    p.add_argument("operation", choices=("find", "bytes", "max", "min", "count", "rows", "failures", "diff"))
    p.add_argument("--field", default="")
    p.add_argument("--value", default="")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int, default=20)
    p = add("context", cmd_context, "the context packet for a question (what a hook would inject)",
            aliases=("packet", "preview-hook"))
    p.add_argument("query", nargs="+")
    p.add_argument("--budget", type=int)
    p.add_argument("--as-hook", action="store_true", help="apply the hook's benefit-aware bypass")
    p.add_argument("--all", action="store_true", help="a small store's whole history, each line with its standing")
    p = add("brief", cmd_brief, "where this project stands (the session-start brief)")
    p.add_argument("--budget", type=int)
    p = add("ask", cmd_ask, "answer from stored evidence only, with sources (no guessing)")
    p.add_argument("question", nargs="+")
    p.add_argument("--budget", type=int)
    p = add("current", cmd_current, "decisions in force, ruled out, open, done and replaced", aliases=("now",))
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--scope", default="")
    p.add_argument("--as-of", type=float, help="effective time, Unix seconds")
    p.add_argument("--known-at", type=float, help="ingest cutoff, Unix seconds")
    p = add("source", cmd_source, "open the exact stored source behind a handle", aliases=("open-source",))
    p.add_argument("handle")
    p.add_argument("--lines")
    p.add_argument("--context", type=int, default=0)
    p.add_argument("--include-retracted", action="store_true")
    p.add_argument("--raw", action="store_true", help="the exact stored text, without line numbers or a size cap")
    p = add("output", cmd_output, "recover a shortened tool output exactly")
    p.add_argument("handle")
    p.add_argument("--lines")
    p.add_argument("--grep")
    p.add_argument("--raw", action="store_true", help="the exact stored text, without line numbers or a size cap")
    p = add("verify-quote", cmd_verify_quote, "check that a quote is exactly in a cited source")
    p.add_argument("handle")
    p.add_argument("quote", nargs="+")
    p = add("check", cmd_check, "verify every quoted citation in an answer (file or stdin)")
    p.add_argument("file", nargs="?")
    p = add("decide", cmd_decide, "typed decisions from stored evidence (yes/no, choice, multi, number, score)")
    p.add_argument("question", nargs="*")
    p.add_argument("--option", action="append")
    p.add_argument("--multi", action="store_true")
    p.add_argument("--number", action="store_true")
    p.add_argument("--score", nargs=2, type=float, metavar=("MIN", "MAX"), help="a score question in this range")
    p.add_argument("--file", help="JSON list of {type, question, options}")
    p = add("retract", cmd_retract, "stop recalling a source or some of its lines (reversible)")
    p.add_argument("handle")
    p.add_argument("--reason")
    p.add_argument("--undo", action="store_true")
    p = add("unretract", cmd_retract, "restore a withdrawn source")
    p.add_argument("handle")
    p.set_defaults(undo=True)
    add("retracted", cmd_retracted, "list retracted sources")
    p = add("purge", cmd_purge, "permanently erase content and everything derived from it (preview first)")
    p.add_argument("handle", nargs="?")
    p.add_argument("--session")
    p.add_argument("--all", action="store_true")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--snapshots", action="store_true", help="also delete snapshot files that may contain it")
    p.add_argument("--legacy", action="store_true", help="also delete the Lavett 0.1 database file")
    p.add_argument("--hms", action="store_true", help="everything captured from hms (results, programs, procedures)")
    p = add("forget", cmd_forget, "erase this workspace's memory entirely (preview first)")
    p.add_argument("--yes", action="store_true")
    p = add("export", cmd_export, "readable export (a directory, or .tar.gz)")
    p.add_argument("target")
    p = add("import", cmd_import, "merge an export (verified first; erased content stays erased)")
    p.add_argument("source")
    p.add_argument("--accept-unprovable", action="store_true",
                   help="import an export whose erasures cannot be vouched for into a workspace that has memory of "
                        "its own: that workspace then shows no current state and captures nothing automatically")
    p = add("snapshot", cmd_snapshot, "create, list, verify or diff snapshots")
    p.add_argument("action", choices=("create", "list", "verify", "diff"), nargs="?", default="create")
    p.add_argument("paths", nargs="*")
    p = add("migrate", cmd_migrate, "import Lavett 0.1 stores (the old files are not changed)")
    p.add_argument("--all", action="store_true", help="every 0.1 workspace store in the data directory")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--again", action="store_true")
    add("impact", cmd_impact, "measured local effect: context added and removed, latency, model-reported usage")
    p = add("inspect", cmd_inspect, "open the local inspector in your browser", aliases=("ui", "open"))
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--no-open", action="store_true")
    p = add("update", cmd_update, "point integrations at this installation (or install a new version first)")
    p.add_argument("--from", dest="source", help="a wheel, directory or package spec to install first")
    p = add("uninstall", cmd_uninstall, "remove Lavett from every AI app (memory kept unless --purge-data)")
    p.add_argument("--purge-data", action="store_true")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--confirm-home", "--confirm", help="exact Lavett data directory to erase (with --purge-data --yes)")
    p.add_argument("--remove-package", action="store_true")
    p = add("work", cmd_work, "earlier successful work that matches (and whether its files changed)")
    p.add_argument("query", nargs="+")
    p.add_argument("--gui", action="store_true", help="hms GUI procedures")
    p = add("route", cmd_route, "experiment: model routing (`route PROMPT`, `route enable|disable`, "
                                "`route fit FILE|--history`)")
    p.add_argument("prompt", nargs="+")
    p.add_argument("--history", action="store_true", help="with `fit`: calibrate on this workspace's own outcomes")
    p.add_argument("--host", dest="host_id", default="api", help="which client the advice is for")
    p = add("models", cmd_models, "optional local models: status, `models get KIND`, `models remove KIND`")
    p.add_argument("action", nargs="?", choices=("status", "get", "remove"), default="status")
    p.add_argument("kind", nargs="?", default="")
    p.add_argument("--variant", help="with `get`: a specific ONNX file of the pinned revision")
    p.add_argument("--yes", action="store_true", help="with `get`: download without asking")
    p.add_argument("--from", dest="source", help="with `get`: install from a local copy of the pinned files")
    p = add("task", cmd_task, "task contracts: a goal, the checks that decide it, and their recorded results")
    p.add_argument("action", choices=("new", "check", "list"))
    p.add_argument("rest", nargs="*")
    p.add_argument("--absent", action="append", help="path required not to exist")
    p.add_argument("--env", action="append", help="environment variable whose digest is part of the check")
    p.add_argument("--requires", action="append", type=int, help="prerequisite contract ID")
    p.add_argument("--complete", action="store_true", help="declare all dependencies supplied for conditional reuse")
    p.add_argument("--check", action="append", help="a command that must exit 0 (repeatable)")
    p.add_argument("--file", action="append", help="a file the result depends on (repeatable)")
    p = add("config", cmd_config, "show or set a global setting (e.g. recall.max_tokens 600)")
    p.add_argument("key", nargs="?")
    p.add_argument("value", nargs="?")
    add("version", cmd_version, "print the version")
    p = sub.add_parser("bench", help="offline comparisons on generated tasks or separate benchmark fixtures")
    p.add_argument("bench_args", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_bench)
    p = sub.add_parser("appeals", help="Appeals: offline adviser-review evidence bundles")
    p.add_argument("appeals_args", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_appeals)
    # 0.1 spellings
    p = sub.add_parser("memory", help="0.1 spellings: memory show|status|pause|resume|forget|add|export")
    p.add_argument("verb")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(func=None)
    return parser


LEGACY = {"show": "current", "status": "status", "pause": "pause", "resume": "resume", "forget": "forget",
          "add": "add", "export": "export", "list": "status", "source": "source", "sources": "search"}


GLOBAL_VALUE = ("--data-home", "--home", "--workspace", "-w", "--db")
GLOBAL_FLAG = ("--json",)
INTEGRATE = {"install": ["setup"], "remove": ["uninstall"], "uninstall": ["uninstall"], "upgrade": ["update"],
             "doctor": ["doctor"], "status": ["status"], "hosts": ["hosts"], "pause": ["pause"],
             "resume": ["resume"]}


def legacy_argv(argv: list[str]) -> list[str]:
    """0.1 command lines: global options before the command (`--data-home H memory status`), `memory <verb>`,
    `integrate memory-default on|off` and other `integrate` verbs."""
    leading: list[str] = []
    while argv and (argv[0] in GLOBAL_VALUE or argv[0] in GLOBAL_FLAG or
                    argv[0].split("=", 1)[0] in GLOBAL_VALUE):
        option = argv.pop(0)
        leading.append(option)
        if option in GLOBAL_VALUE and argv:
            leading.append(argv.pop(0))
    if argv[:1] == ["memory"] and len(argv) > 1 and argv[1] in LEGACY:
        argv = [LEGACY[argv[1]]] + argv[2:]
    elif argv[:2] == ["integrate", "memory-default"] and len(argv) > 2 and argv[2] in ("on", "off"):
        argv = [argv[2], "--everywhere"] + argv[3:]
    elif argv[:1] == ["integrate"] and len(argv) > 1 and argv[1] in INTEGRATE:
        argv = INTEGRATE[argv[1]] + ["--hosts" if a == "--clients" else a for a in argv[2:] if a not in ("--yes", "-y")]
    if "--db" in leading or any(a.startswith("--db=") for a in leading):
        # 0.1 took a database file here. This version keeps one store per workspace and reads a 0.1 file only to
        # import it: running the command on some other store instead would answer from the wrong memory.
        raise ValueError("--db is a Lavett 0.1 option: name the project with --workspace DIR (its store is found "
                         "from that); a 0.1 database file is imported with `lavett migrate`, never opened in place")
    if leading and argv and not argv[0].startswith("-"):
        leading = ["--home" if a == "--data-home" else a for a in leading]
        argv = argv[:1] + leading + argv[1:]
    return argv


def _utf8_output() -> None:
    """Lavett prints ✓, →, quotes and ⏎. On Windows (Python before 3.15) output that is not a console, such as an AI
    client running `lavett status` through its shell tool, is encoded with the legacy code page and such characters
    would end the command with an error; it is written as UTF-8 instead (undecodable input never stops a command)."""
    for stream in (sys.stdin, sys.stdout, sys.stderr):  # clients send and read UTF-8 (MCP, hooks, piped text)
        encoding = (getattr(stream, "encoding", "") or "").lower().replace("-", "")
        if stream is not None and encoding != "utf8" and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def main(argv: list[str] | None = None) -> int:
    _utf8_output()
    try:
        argv = legacy_argv(list(sys.argv[1:] if argv is None else argv))
    except ValueError as exc:
        print(f"lavett: {exc}", file=sys.stderr)
        return 2
    for name, target in (("hook", "lavett.hook"), ("worker", "lavett.worker"), ("mcp", "lavett.mcp")):
        if argv[:1] == [name]:
            module = __import__(target, fromlist=["main"])
            return module.main(argv[1:])
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    try:
        return int(args.func(args) or 0)
    except (ValueError, RuntimeError, FileExistsError, FileNotFoundError) as exc:
        print(f"lavett: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


def entry() -> None:
    raise SystemExit(main())
