"""Native hook runtime for Claude Code and Codex: one event in, one JSON answer out.

The hook never takes a write lock and never refreshes derived state. It:

1. checks the capture policy (cheap file reads),
2. durably queues what it captures (one fsynced file per event),
3. reads a packet from a read-only WAL snapshot of the store (readers never
   wait for the writer),
4. answers the host, and
5. starts the detached worker if work is queued and none is running.

It always exits 0 and fails open: an error leaves the host's turn unchanged
and is counted (without content) in the workspace metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from lavett import capture
from lavett.capture import Workspace, enqueue, make_record, policy
from lavett.util import estimate_tokens, identity, clip, data_home, iso, release_lock, sha256_hex, try_lock

MAX_INPUT = 8_000_000
HUMAN_SOURCES = ("user",)
NO_RECALL_SOURCES = ("system", "poll_event")


def _metric(ws: Workspace, name: str, value: float, *, unit: str, basis: str = "measured", session: str = "",
            meta: dict[str, Any] | None = None) -> None:
    from lavett.metrics import append_spool

    line = json.dumps({"ts": time.time(), "name": name, "value": value, "unit": unit, "basis": basis,
                       "session": sha256_hex(session)[:16] if session else "", "meta": meta or {}},
                      ensure_ascii=False, sort_keys=True) + "\n"
    try:
        append_spool(ws, line.encode("utf-8"))
    except OSError:
        pass


SPOOL_WAIT = 900.0  # seconds a metrics-only spool may wait for the next capture-triggered worker
SPOOL_BYTES = 256_000


def _spool_due(ws: Workspace) -> bool:
    """A metrics spool alone starts a worker only when it is large or has waited long (not after every event)."""
    from lavett.metrics import SPOOL_NAME, staged_spools

    size = 0
    for spool in [ws.dir / SPOOL_NAME, *staged_spools(ws)]:
        try:
            size += spool.stat().st_size
        except OSError:
            continue
    if not size:
        return False
    if size >= SPOOL_BYTES:
        return True
    try:
        last = (ws.dir / "worker.last").stat().st_mtime
    except OSError:
        last = 0.0
    return time.time() - last >= SPOOL_WAIT


def ensure_worker(ws: Workspace) -> bool:
    """Start the detached capture worker when work is queued (or metrics are overdue) and none is running."""
    if not ws.queue_size() and not _spool_due(ws):
        return False
    gate = try_lock(ws.dir / "worker.start.lock")
    if gate is not None:
        try:
            lock = try_lock(ws.dir / "worker.lock")
            if lock is None:
                return False  # real worker or erasure; both hand queued work back on release
            release_lock(lock)
        finally:
            release_lock(gate)
    # A busy startup gate may be only a read-only observation. The producer
    # must still launch its candidate; that child waits for the short gate.
    # Run exactly this installation's code, isolated from the project directory and PYTHON* variables.
    package_parent = str(Path(__file__).resolve().parent.parent)
    bootstrap = ("import sys; sys.path.insert(0, sys.argv[1]); from lavett.worker import main; "
                 "raise SystemExit(main(sys.argv[2:]))")
    command = [sys.executable, "-I", "-X", "utf8", "-c", bootstrap, package_parent, "--root", str(ws.root),
               "--home", str(ws.home)]
    kwargs: dict[str, Any] = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
                              "stderr": subprocess.DEVNULL, "cwd": str(ws.dir), "close_fds": True}
    if sys.platform == "win32":
        kwargs["creationflags"] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env["LAVETT_HOME"] = str(ws.home)
    try:
        subprocess.Popen(command, env=env, **kwargs)
        return True
    except OSError:
        return False


def _origin(source: Any) -> str:
    if source in HUMAN_SOURCES:
        return "human"
    if not source:
        return "unknown"
    if source == "sdk":
        return "sdk"
    return "host-system"


# --------------------------------------------------------------------------- session epochs
def _session(ws: Workspace, session: str) -> dict[str, Any]:
    state = ws.session_state(session, inherit=False)
    if session and not state:
        state = {"epoch": 1, "epoch_start": 0.0, "confirmed": [], "brief_generated": False, "started": time.time()}
    return state


def acknowledge(ws: Workspace, session: str, received: str) -> bool:
    """Controlled clients only. Confirm the exact generated message in this host/session epoch."""
    state = ws.session_state(session, inherit=False)
    try:
        digest = sha256_hex(received) if received else ""
    except UnicodeEncodeError:  # (text that is not valid Unicode, e.g. decoded with the wrong code page: never a match)
        return False
    if not ws.host or not session or not received or state.get("generated_digest") != digest:
        return False
    state["confirmed"] = state.get("generated", [])
    state["confirmed_at"] = state.get("generated_at", [])
    state.pop("generated_digest")
    ws.save_session_state(session, state)
    _metric(ws, "delivery.confirmed", 1, unit="count", session=session)
    return True


def _new_epoch(state: dict[str, Any], source: str) -> dict[str, Any]:
    state = dict(state)
    state["epoch"] = int(state.get("epoch", 0)) + 1
    state["epoch_start"] = time.time()
    state["confirmed"], state["confirmed_at"] = [], []
    state["generated"], state["generated_at"] = [], []
    state["brief_generated"] = False
    state["followups"] = []
    state.pop("generated_digest", None)
    state["reset_by"] = source
    return state


def _builder(store, ws: Workspace, config: dict[str, Any]):
    """The same builder the API and MCP use: configured models (loaded only when a search needs one), the hms
    switch and the selected experiments."""
    from lavett.packet import builder_for

    return builder_for(store, config, root=ws.root, home=ws.home)


def _open_store(ws: Workspace, *, exclude=""):
    if not ws.db_path.exists():
        return None
    from lavett.store import Store

    store = None
    try:
        waiting = capture.backlog(ws, exclude=exclude)
        store = Store(ws.db_path, readonly=True)
        store.conn.execute("BEGIN")
        store.rev()
        store.behind = waiting or capture.backlog(ws, exclude=exclude) or bool(capture.refusal(ws))
        store.host = ws.host
        store.workspace = ws
        return store
    except Exception:
        if store is not None:
            store.close()
        return None


def _asks(prompt: str) -> bool:
    """Is the prompt a question (the same reading as the packet's note about words never stored)?"""
    from lavett.state import WH_START

    text = prompt.strip()
    return text.endswith("?") or bool(WH_START.match(text))


def _own_conversation(store, session: str, epoch_start: float, window: int) -> tuple[str, float, float]:
    """Return the session, the start of its visible window and the epoch start.

    Ordinary prompts exclude the current conversation. For questions, assume
    only the latest window of messages is visible so earlier decisions can be
    recalled. Preserve the numbered options needed to interpret a reply.
    """
    if window <= 0:
        return session, epoch_start, epoch_start
    row = store.conn.execute(
        "SELECT ts FROM events WHERE session=? AND host=? AND ts >= ? AND state='live' AND role IN ('user','assistant') "
        "ORDER BY ts DESC, key DESC LIMIT 1 OFFSET ?", (session, store.host, epoch_start, window - 1)).fetchone()
    return session, max(epoch_start, float(row[0])) if row is not None else epoch_start, epoch_start


# --------------------------------------------------------------------------- events
SESSION_SWITCH = re.compile(r"^\s*\[lavett:(off|on)\]", re.I)


def _session_switch(ws: Workspace, session: str, verb: str) -> dict[str, Any]:
    """``[lavett:off]`` / ``[lavett:on]`` (the /lavett-off and /lavett-on commands): this session only, confirmed to
    the model; the switch prompt itself is not stored."""
    state = _session(ws, session)
    state.update({"off": verb == "off", "on": verb == "on", "paused": False})
    if verb == "on":
        state["brief_generated"] = False  # recall starts with the next message, with a brief
    ws.save_session_state(session, state)
    text = ("[lavett] Automatic memory is off for the rest of this session: no brief, recall or capture."
            if verb == "off" else "[lavett] Automatic memory is on for this session; recall starts with the next "
            "message.")
    return {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": text}}


def on_prompt(ws: Workspace, host: str, event: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    prompt = event.get("prompt")
    if not isinstance(prompt, str):
        return {}
    session = str(event.get("session_id") or "")
    switch = SESSION_SWITCH.match(prompt)
    if switch and session:
        return _session_switch(ws, session, switch.group(1).lower())
    turn = str(event.get("turn_id") or event.get("prompt_id") or "")
    source = event.get("source")
    origin = _origin(source)
    pol = policy(ws, session=session, text=prompt, config=config)
    key = ""
    if pol.capture and config["capture"].get("prompts", True) and prompt.strip():
        if origin == "unknown":
            capture.gap(ws, "prompt-origin-missing")
        record = make_record(host=host, role="user", kind="prompt", origin=origin, text=prompt, session=session,
                             turn=turn, key_parts=[host, session, turn or event.get("event_id") or time.time_ns(), "prompt",
                                                   sha256_hex(prompt)],
                             meta={k: v for k, v in (("source", source),
                                                     ("permission_mode", event.get("permission_mode")),
                                                     ("agent_id", event.get("agent_id"))) if v},
                             redact_secrets=config["capture"].get("redact_secrets", True))
        key = record["key"]
        enqueue(ws, record, essential=True)
    if not pol.recall or not config["recall"].get("inject", True) or source in NO_RECALL_SOURCES:
        _metric(ws, "packet.skipped", 1, unit="count", session=session, meta={"reason": pol.reason or "not-injected"})
        return {}

    started = time.perf_counter()
    store = _open_store(ws, exclude=key)
    if store is None:
        return {}
    try:
        state = _session(ws, session)
        builder = _builder(store, ws, config)
        pieces: list[str] = []
        now = time.time()
        # Delivery is a host observation, not an inference from a generated message.
        delivered = list(state.get("confirmed", []))
        given_at = list(state.get("confirmed_at", []))
        if len(given_at) != len(delivered):  # a state written before deliveries were dated: all of it counts
            given_at = [now] * len(delivered)
        cap = int(config["recall"].get("max_tokens", 900))
        if session and not state.get("brief_generated"):
            brief = builder.brief(budget=min(cap, int(config["recall"].get("brief_tokens", 700))), exclude_session=session)
            if brief.text:
                pieces.append(brief.text)
                delivered += brief.delivered
                given_at += [now] * len(brief.delivered)
            state["brief_generated"] = True
        own = (session, float(state.get("epoch_start", 0.0))) if session else None
        already = delivered
        if session and _asks(prompt):
            # A question may be about something said or given earlier in this conversation (``_own_conversation``).
            own = _own_conversation(store, session, own[1], int(config["recall"].get("session_window", 6)))
            already = [handle for handle, at in zip(delivered, given_at) if at >= own[1]]
        if own:
            own = (*own[:2], own[2] if len(own) > 2 else own[1], host)
        from lavett.packet import Packet

        # (``recall.per_prompt: false`` is the handoff-only arm: the session brief is the whole intervention)
        packet = builder.build(prompt, budget=max(0, cap - sum(map(estimate_tokens, pieces))), mode="prompt",
                               effort=str(config["recall"].get("effort", "auto")),
                               exclude_keys={key} if key else (), delivered=already, exclude_session_since=own) \
            if config["recall"].get("per_prompt", True) else Packet("", 0, bypass="per-prompt-off")
        if packet.text:
            pieces.append(packet.text)
            delivered += packet.delivered
            given_at += [now] * len(packet.delivered)
        if host == "claude-code" and (config.get("experiments") or {}).get("routing"):
            from lavett import experiments

            size = store.conn.execute("SELECT max(id) FROM events").fetchone()[0] or 0
            note = experiments.note_for_prompt(prompt, home=ws.home, config=config, history_events=int(size))
            if note and estimate_tokens("\n".join([*pieces, note])) <= cap:
                pieces.append(note)
                _metric(ws, "route.advice", 1, unit="count", session=session, meta={"tier": "small"})
        text = "\n".join(pieces)
        if session:
            state["generated"], state["generated_at"] = delivered[-400:], given_at[-400:]
            state["generated_digest"] = sha256_hex(text) if text else ""
            state["last_prompt"] = time.time()
            ws.save_session_state(session, state)
        elapsed = time.perf_counter() - started
        model_ms = {k: round(v * 1000, 2) for k, v in (packet.result.timings if packet.result else {}).items()
                    if k in ("dense", "rerank") or k.startswith("load.")}
        _metric(ws, "packet.latency", round(elapsed * 1000, 3), unit="ms", session=session,
                meta={"bypass": packet.bypass, "tokens": packet.tokens, "brief": len(pieces) > 1 or
                      (bool(pieces) and not packet.text), "coverage": round(packet.result.coverage, 3)
                      if packet.result else None, "escalated": packet.result.escalated if packet.result else [],
                      "models_ms": model_ms})
        if text:
            _metric(ws, "packet.tokens", estimate_tokens(text), unit="tokens", basis="estimate", session=session,
                    meta={"host": host})
        if not text:
            return {}
        return {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": text}}
    finally:
        store.close()


def on_start(ws: Workspace, host: str, event: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    session = str(event.get("session_id") or "")
    source = str(event.get("source") or "startup")
    state = ws.session_state(session, inherit=False)
    resumed = source == "resume" and bool(state.get("confirmed"))
    if source in ("startup", "clear", "compact", "fork") or not state:
        state = _new_epoch(state, source)
    if policy(ws, session=session, config=config).capture and event.get("transcript_path") and config["capture"].get("usage", True):
        state["transcript"] = capture.redact(str(event["transcript_path"]))[0]
        state['cwd'] = str(ws.cwd or ws.root)
        state["host"] = host
    pol = policy(ws, session=session, config=config)
    text = ""
    if pol.recall and config["recall"].get("inject", True) and not resumed:
        # Without an acknowledgement the restarted session may need the brief again.
        store = _open_store(ws)
        if store is not None:
            try:
                from lavett.packet import PacketBuilder

                brief = PacketBuilder(store, root=ws.root).brief(
                    budget=int(config["recall"].get("brief_tokens", 700)),
                    exclude_session=session if source != "compact" else "")
                text = brief.text
                if text:
                    state["brief_generated"] = True
                    state["generated_digest"] = sha256_hex(text)
                    given = list(state.get("confirmed", []))
                    dated = list(state.get("confirmed_at", []))
                    dated = dated if len(dated) == len(given) else [time.time()] * len(given)
                    state["generated"] = given + brief.delivered
                    state["generated_at"] = dated + [time.time()] * len(brief.delivered)
                    _metric(ws, "brief.tokens", brief.tokens, unit="tokens", basis="estimate", session=session,
                            meta={"source": source})
            finally:
                store.close()
    if session:
        ws.save_session_state(session, state)
    if not text:
        return {}
    return {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": text}}


def _replies(host: str, event: dict[str, Any]) -> list[dict[str, Any]]:
    """(question, options, chosen answer) pairs from AskUserQuestion / request_user_input."""
    tool_input = event.get("tool_input") or {}
    response = event.get("tool_response")
    if isinstance(response, str):
        try:
            response = json.loads(response)
        except ValueError:
            return []
    if _dialog_disallowed(event) or _dialog_disallowed(tool_input) or _dialog_disallowed(response):
        return []
    questions = tool_input.get("questions") if isinstance(tool_input, dict) else None
    if not isinstance(questions, list):
        questions = [tool_input] if isinstance(tool_input, dict) and tool_input.get("question") else []
    answers: Any = None
    if isinstance(response, dict):
        if response.get("cancelled") or response.get("canceled") or response.get("status") in ("cancelled", "pending"):
            return []
        answers = response.get("answers", response.get("answer", response.get("response")))
    elif isinstance(response, str):
        try:
            parsed = json.loads(response)
            answers = parsed.get("answers", parsed) if isinstance(parsed, dict) else parsed
        except ValueError:
            return []  # free-form tool status is not a recorded answer
    out = []
    for index, question in enumerate(questions):
        if not isinstance(question, dict) or _dialog_disallowed(question):
            continue
        text_q = str(question.get("question") or question.get("prompt") or question.get("title") or question.get("header") or "")
        options = [str(o.get("label")) if isinstance(o, dict) else str(o) for o in question.get("options") or []]
        reply: Any = None
        if isinstance(answers, dict):
            reply = answers.get(text_q, answers.get(str(question.get("id", "")), answers.get(str(index))))
        elif isinstance(answers, list) and index < len(answers):
            reply = answers[index]
        elif isinstance(answers, str) and len(questions) == 1:
            reply = answers
        if not text_q:
            continue
        if isinstance(reply, dict):
            if reply.get("cancelled") or reply.get("canceled") or _dialog_disallowed(reply):
                continue
            reply = reply.get("answers") or reply.get("answer") or reply.get("label") or reply.get("text") or reply.get("value")
        if isinstance(reply, list):
            if not all(isinstance(r, str) for r in reply):
                continue
            reply = ", ".join(reply)
        if not isinstance(reply, str):
            continue
        if reply is None or not str(reply).strip():
            continue
        reply = str(reply)
        chosen = [o for o in options if o and (reply == o or o in [r.strip() for r in reply.split(",")])]
        out.append({"question": text_q, "question_id": question.get("id"), "choices": question.get("options", []), "header": question.get("header"), "options": options,
                    "multi": bool(question.get("multiSelect")), "reply": reply, "selected": chosen,
                    "free_text": not chosen, "index": index})
    return out


def _dialog_disallowed(value: Any) -> bool:
    """Host privacy/provenance indicators override a tool's ordinary answer shape.

    Missing indicators on supported native question carriers are not fabricated;
    explicit private, replayed or non-human material is never human authority.
    Values and option labels themselves are not interpreted as indicators.
    """
    if not isinstance(value, dict):
        return False
    if any(_dialog_disallowed(value.get(key)) for key in ('metadata', 'meta', 'provenance')):
        return True
    flags = ('isSecret', 'private', 'isPrivate', 'synthetic', 'isSynthetic', 'replay', 'replayed',
             'isReplay', 'programmatic', 'automated', 'agent_origin', 'isAgent')
    if any(key in value and value[key] is not False for key in flags):
        return True
    nonhuman = {'agent', 'assistant', 'system', 'model', 'programmatic', 'synthetic', 'replay', 'sdk',
                'tool', 'automated', 'unknown', 'api'}
    origins = ('origin', 'source', 'role', 'answer_origin', 'response_origin', 'user_origin', 'actor')
    for key in origins:
        selected = value.get(key)
        if isinstance(selected, str) and selected.strip().casefold() in nonhuman:
            return True
        if isinstance(selected, dict):
            kind = selected.get('type')
            if (isinstance(kind, str) and kind.strip().casefold() in nonhuman) or _dialog_disallowed(selected):
                return True
    return False


def on_tool(ws: Workspace, host: str, event: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    from lavett import hosts

    tool = str(event.get("tool_name") or "")
    session = str(event.get("session_id") or "")
    turn = str(event.get("turn_id") or event.get("prompt_id") or "")
    tool_use = str(event.get("tool_use_id") or "")
    pol = policy(ws, session=session, config=config)
    cap = config["capture"]
    if tool in hosts.QUESTION_TOOLS:
        if pol.capture and cap.get("prompts", True):
            replies = _replies(host, event)
            if len(replies) < len((event.get("tool_input") or {}).get("questions") or [None]):
                capture.gap(ws, "answer-unavailable")
            for reply in replies:
                record = make_record(
                    host=host, role="user", kind="user_reply", origin="human", text=reply["reply"], session=session,
                    turn=turn, path=tool, key_parts=[host, session, tool_use or turn, "user_reply", reply["index"]],
                    meta={"question": reply["question"], "question_id": reply["question_id"], "choices": reply["choices"], "header": reply["header"],
                          "options": reply["options"], "selected": reply["selected"], "multi": reply["multi"],
                          "free_text": reply["free_text"], "tool_use_id": tool_use},
                    redact_secrets=cap.get("redact_secrets", True))
                enqueue(ws, record, essential=True)
        return {}
    if pol.capture and isinstance(event.get("tool_input"), dict) and event["tool_input"].get("questions"):
        capture.gap(ws, "unrecognized-question-tool")
        return {}
    if tool.startswith("mcp__"):
        from lavett import hms

        choice = hms.settings(ws.home)
        op = hms.tool(tool, choice["servers"]) if hms.enabled(ws.home, config) else None
        if op is not None:
            if pol.capture:
                _capture_hms(ws, host, event, tool, op, session, turn, tool_use, cap, choice)
            return {}
    if tool in hosts.FILE_TOOLS:
        recover = (tool == "Read" and host == "claude-code" and pol.recall
                   and (config.get("experiments") or {}).get("skip_redundant_reads", False))
        if pol.capture and cap.get("file_reads", True):
            handle = _capture_file(ws, host, event, tool, session, cap, recover=recover)
            if handle:
                return _redundant_read(ws, event, session, handle)
        return {}
    if tool in hosts.SHELL_TOOLS or tool.startswith("mcp__") and config["output"].get("mcp", False):
        retained: list[str] = []
        answer = _shell_output(ws, host, event, tool, session, turn, tool_use, pol, config, retained=retained)
        return _failure_followup(ws, host, event, session, pol, config, answer, retained)
    return {}


def _capture_hms(ws, host, event, tool, op, session, turn, tool_use, cap, choice) -> None:
    from lavett import hms

    text = hms.tool_result_text(event.get("tool_response"))
    if op == "gui_desktop":
        switched = hms.desktop_switch(text)
        if switched is not None and session:
            state = _session(ws, session)
            state["hms_desktop"] = switched
            ws.save_session_state(session, state)
        return  # the switch itself is not evidence worth keeping
    if session and (ws.session_state(session) or {}).get("hms_desktop") and not choice.get("desktop"):
        _metric(ws, "hms.skipped", 1, unit="count", session=session, meta={"reason": "user-desktop", "op": op})
        return  # the user's own screen stays out of memory unless they allowed it (`lavett connect hms --desktop`)
    if not text.strip():
        return
    meta: dict[str, Any] = {"integration": "hms", "tool": tool, "op": op, "tool_use_id": tool_use,
                            **hms.parse_result(text)}
    tool_input = event.get("tool_input") or {}
    if isinstance(tool_input, dict):
        if tool_input.get("goal"):
            meta["prerequisites"] = {key: tool_input.get(key) for key in ("app_version", "window", "verify")}
            meta["goal"] = clip(str(tool_input["goal"]), 2000)
        if tool_input.get("program"):
            program, redactions = hms.sanitize_program(str(tool_input["program"]))
            meta["program"] = clip(program, 20_000)
            if redactions:
                meta["program_redactions"] = redactions
    if (ws.session_state(session) or {}).get("hms_desktop") if session else False:
        meta["desktop"] = True
    meta["procedure"] = hms.is_procedure(op, meta)
    if not meta["procedure"]:
        meta["not_procedure"] = hms.why_not(op, meta)
    record = make_record(host=host, role="tool", kind="tool_output", origin="tool", text=text, session=session,
                         turn=turn, path=tool, key_parts=[host, session, tool_use or sha256_hex(text), "hms"],
                         meta=meta, redact_secrets=cap.get("redact_secrets", True))
    enqueue(ws, record, output_digest=sha256_hex(text))


def _redundant_read(ws: Workspace, event: dict[str, Any], session: str, handle: str) -> dict[str, Any]:
    """Experiment: a second full read of an unchanged file in the same context epoch becomes a pointer."""
    response = event.get("tool_response")
    info = response.get("file") if isinstance(response, dict) and isinstance(response.get("file"), dict) else None
    if not session or info is None or not isinstance(info.get("content"), str):
        return {}
    if info.get("startLine") != 1 or not info.get("totalLines") or info.get("numLines") != info.get("totalLines"):
        return {}
    path = str((event.get("tool_input") or {}).get("file_path") or "")
    digest = sha256_hex(info["content"])
    state = _session(ws, session)
    reads = state.setdefault("reads", {})
    previous = reads.get(sha256_hex(path))
    reads[sha256_hex(path)] = {"sha": digest, "epoch": state.get("epoch", 1), "ts": time.time()}
    ws.save_session_state(session, state)
    if not previous or not previous.get("confirmed") or previous.get("sha") != digest or previous.get("epoch") != state.get("epoch", 1):
        return {}
    note = (f"[lavett: {Path(path).name} is unchanged since you read it earlier in this conversation "
            f"(sha256 {digest[:12]}). Full original: {handle} (lavett_output \"{handle}\" or `lavett output {handle}`).]")
    replacement = dict(response)
    replacement["file"] = {**info, "content": note}
    _metric(ws, "read.skipped", len(info["content"].encode("utf-8")), unit="bytes", session=session)
    return {"hookSpecificOutput": {"hookEventName": "PostToolUse", "updatedToolOutput": replacement}}


def _capture_file(ws, host, event, tool, session, cap, *, recover: bool = False) -> str | None:
    tool_input = event.get("tool_input") or {}
    raw_path = tool_input.get("file_path") or tool_input.get("notebook_path") if isinstance(tool_input, dict) else None
    if not raw_path:
        return
    path = Path(str(raw_path))
    path = path if path.is_absolute() else ws.root / path
    try:
        full = path.resolve()
        rel = full.relative_to(ws.root).as_posix()
    except (OSError, ValueError):
        return
    if capture.ignored_path(ws, rel):
        return
    text = None
    response = event.get("tool_response")
    if tool == "Read" and isinstance(response, dict):
        info = response.get("file") if isinstance(response.get("file"), dict) else response
        content = info.get("content") if isinstance(info, dict) else None
        total, num, start = info.get("totalLines"), info.get("numLines"), info.get("startLine", 1)
        if isinstance(content, str) and (total is None or (num == total and start in (1, None))):
            text = content
    if text is None and tool != "Read":
        try:
            if full.is_file() and full.stat().st_size <= 512_000:
                text = full.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            text = None
    if text is None or len(text.encode("utf-8")) > 512_000:
        return
    try:
        info = full.stat()
        disk_sha = sha256_hex(full.read_bytes()) if info.st_size <= 512_000 else ""
    except OSError:
        return
    record = make_record(host=host, role="file", kind="file_version", origin="read" if tool == "Read" else "agent-edit",
                         text=text, session=session, path=rel,
                         turn=str(event.get("turn_id") or event.get("prompt_id") or ""),
                         key_parts=[host, session, event.get("tool_use_id") or time.time_ns(), "file", rel, sha256_hex(text)],
                         meta={"mtime": info.st_mtime, "size": info.st_size, "disk_sha256": disk_sha, "tool": tool},
                         redact_secrets=cap.get("redact_secrets", True))
    if recover:
        return _retain_output(ws, record, text)
    enqueue(ws, record)
    return None


CLAUDE_PREVIEW_BYTES = 1_900  # Claude Code shows the model only "Preview (first 2KB)" of a persisted output
HOST_PREVIEW_SHOWN = 2_048 + 320  # that preview plus Claude Code's own wrapper (path and size), observed on 2.1.330


def _persisted_original(response: Any) -> str | None:
    """The full output Claude Code saved to disk when it was too large to pass on (its hooks receive only the
    first 30,000 bytes; ``persistedOutputPath``/``persistedOutputSize`` name the file, observed on 2.1.330)."""
    if not isinstance(response, dict):
        return None
    path, size = response.get("persistedOutputPath"), response.get("persistedOutputSize")
    if not isinstance(path, str) or not isinstance(size, int) or size > capture.MAX_EVENT_BYTES - 64_000:
        return None
    file = Path(path)
    if file.parent.name != "tool-results" or file.suffix != ".txt":
        return None  # only Claude Code's own tool-result files
    try:
        if file.is_symlink() or file.parent.is_symlink() or not file.is_file() or file.stat().st_size != size:
            return None
        raw = file.read_bytes().decode("utf-8")
        preview = response.get("stdout", "")
        if isinstance(preview, str) and preview and raw.startswith(preview):
            return raw
        return None
    except (OSError, UnicodeError):
        return None


CODEX_TRUNCATED = re.compile(r"^Warning: truncated output \(original token count: (\d+)\)")
ROLLOUT_TAIL = 8_000_000  # bytes of a Codex rollout read back from its end to find one command's record


def _codex_command_result(event: dict[str, Any]) -> tuple[str, int | None] | None:
    """(exact output, exit code) of a Codex command from its rollout's ``item_completed`` record.

    Codex hands PostToolUse only the model-facing text (already cut above ~10 KB, without the exit status);
    the rollout it names already holds the command's complete ``aggregated_output`` and ``exit_code`` when the
    hook runs (observed on 0.172; the rollout is not a stable interface, so anything unexpected falls back).
    """
    path, call = event.get("transcript_path"), str(event.get("tool_use_id") or "")
    if not isinstance(path, str) or not call or Path(path).suffix != ".jsonl" or Path(path).is_symlink():
        return None
    needle = json.dumps(call).encode()
    try:
        with open(path, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            end = stream.tell()
            start = max(0, end - ROLLOUT_TAIL)
            stream.seek(start)
            tail = stream.read(end - start)
    except OSError:
        return None
    for line in reversed(tail.splitlines()):
        if needle not in line or b"item_completed" not in line:
            continue
        try:
            item = (json.loads(line.decode("utf-8")).get("payload") or {}).get("item") or {}
        except (ValueError, UnicodeError):
            continue
        if item.get("id") == call and item.get("type") == "CommandExecution" and \
                isinstance(item.get("aggregated_output"), str):
            code = item.get("exit_code")
            return item["aggregated_output"], code if isinstance(code, int) and not isinstance(code, bool) else None
    return None


def _failure_followup(ws, host, event, session, pol, config, answer, retained) -> dict[str, Any]:
    """Experiment ``experiments.failure_followup`` (off by default; Claude Code only, where PostToolUse context
    is ordinary context): once per check and context epoch, at a check that failed with an exit code the host
    reported, offer the failing check, the exact recovery handle of its output, and what changed since the same
    command last passed. An inferred or missing exit, a running command, or a pass offers nothing, so an
    intentional re-run after an edit is no trigger. Evidence only: it grants nothing."""
    from lavett.output import tool_text
    from lavett.work import CHECK

    if not (config.get("experiments") or {}).get("failure_followup") or host != "claude-code" or not session or \
            not pol.recall or not retained:
        return answer
    command = str((event.get("tool_input") or {}).get("command") or "")
    _, code, shape = tool_text(event.get("tool_response"))
    if not CHECK.search(command) or shape != "object" or code in (None, 0):
        return answer
    state = _session(ws, session)
    key = sha256_hex(command)[:16]
    if key in state.get("followups", []):
        return answer
    lines = [f"[lavett] A check failed (exit {code}, reported by the host): `{clip(command, 160)}`. "
             f"Full output: {retained[0]} (`lavett recover {retained[0]} failures`)."]
    store = _open_store(ws)
    if store is not None:
        try:
            passed = store.conn.execute(
                "SELECT ts, key FROM events WHERE role='tool' AND state='live' AND json_extract(meta,'$.command')=? "
                "AND json_extract(meta,'$.exit_code')=0 AND json_extract(meta,'$.exit_basis')='reported' "
                "ORDER BY ts DESC, key DESC LIMIT 1", (clip(command, 2000),)).fetchone()
            if passed is not None:
                changed = [r[0] for r in store.conn.execute(
                    "SELECT DISTINCT path FROM events WHERE role='file' AND state='live' AND ts > ? AND path != '' "
                    "ORDER BY ts DESC LIMIT 3", (passed["ts"],))]
                lines.append(f"The same command last passed {iso(passed['ts'])} (lv:{passed['key'][:10]})"
                             + (f"; files captured since: {', '.join(changed)}." if changed else
                                "; no file change was captured since (the cause may be outside what was captured)."))
        except Exception:
            pass
        finally:
            store.close()
    state.setdefault("followups", []).append(key)
    ws.save_session_state(session, state)
    _metric(ws, "followup.offered", 1, unit="count", session=session, meta={"host": host})
    out = dict(answer)
    specific = dict(out.get("hookSpecificOutput") or {"hookEventName": "PostToolUse"})
    specific["additionalContext"] = "\n".join(lines)
    out["hookSpecificOutput"] = specific
    return out


def _retain_output(ws, record, original: str) -> str | None:
    from lavett.store import HANDLE_PREFIX

    kept = enqueue(ws, record, output_digest=sha256_hex(original))
    if kept is not None and original and record["text"] == original:
        return HANDLE_PREFIX + record["key"]
    return None


def _shell_output(ws, host, event, tool, session, turn, tool_use, pol, config, *,
                  retained: list[str] | None = None) -> dict[str, Any]:
    from lavett.output import reduce, replace_in_response, tool_text

    response = event.get("tool_response")
    text, code, shape = tool_text(response)
    observed = text
    if not text or not pol.capture or not config["capture"].get("tool_outputs", True):
        return {}
    persisted = _persisted_original(response) if host == "claude-code" else None
    if persisted is not None:
        text = persisted + ("\n" + response["stderr"] if isinstance(response.get("stderr"), str) and
                            response["stderr"] else "")
    host_cut = bool(CODEX_TRUNCATED.match(text)) if host == "codex" else False
    if host == "codex" and len(text.encode("utf-8")) >= int(config["output"].get("min_bytes", 2000)):
        found = _codex_command_result(event)
        if found is not None:
            persisted, code = found[0], (code if code is not None else found[1])  # the complete original
            text, host_cut = persisted, False
    tool_input = event.get("tool_input") if isinstance(event.get("tool_input"), dict) else {}
    command = tool_input.get("command", tool_input.get("cmd", ""))
    if isinstance(command, list):
        command = " ".join(map(str, command))
    command = str(command or "")
    size = len(text.encode("utf-8"))
    out_cfg = config["output"]
    from lavett.work import CHECK, infer_exit

    is_check = bool(CHECK.search(command))
    code_basis = "reported" if shape == "object" or persisted is not None else "inferred-from-output"
    if code is None and is_check:
        code, code_basis = infer_exit(text), "inferred-from-output"
    keep = pol.capture and config["capture"].get("tool_outputs", True) and (
        size >= int(out_cfg.get("min_bytes", 2000)) or (code not in (None, 0) and size >= 80) or is_check)
    if not keep:
        return {}
    backlog = ws.queue_size()
    fields: dict[str, str] = {}

    def retain(field_text: str, field: str) -> str | None:
        """Queue the exact original first; only a durably queued original may get a handle."""
        if backlog >= capture.QUEUE_SOFT_LIMIT:
            capture.gap(ws, "soft-limit")
            return None
        record = make_record(host=host, role="tool", kind="tool_output", origin="tool", text=field_text,
                             session=session, turn=turn, path=tool,
                             key_parts=[host, session, tool_use or sha256_hex(field_text), "tool_output", field],
                             meta={"command": clip(command, 2000), "exit_code": code, "exit_basis": code_basis,
                                   "tool_use_id": tool_use, "field": field, "shape": shape,
                                   "duration_ms": event.get("duration_ms"),
                                   **({"host_persisted": True} if persisted is not None and field == "stdout" else {}),
                                   **({"from_rollout": True} if persisted is not None and host == "codex" else {}),
                                   **({"host_truncated": True} if host_cut else {})},
                             redact_secrets=config["capture"].get("redact_secrets", True))
        handle = _retain_output(ws, record, field_text)
        if handle is not None and retained is not None:
            retained.append(handle)
        return handle

    reduce_enabled = out_cfg.get("reduce", True) and pol.recall
    stats = {"original": 0, "reduced": 0, "kinds": [], "recoverable": 0, "tokens": 0, "confirmed": False}

    def reducer(field_text: str, field: str) -> str | None:
        if persisted is not None and field in ("stdout", "output"):
            field_text = persisted  # the exact full output, not the host's cut-down text
        handle = retain(field_text, field)
        if handle is None or not reduce_enabled:
            return None
        result = reduce(field_text, command=command, handle=handle, exit_code=code if field != "stderr" else None,
                        min_bytes=int(out_cfg.get("min_bytes", 2000)), min_saving=float(out_cfg.get("min_saving", 0.3)),
                        max_bytes=CLAUDE_PREVIEW_BYTES if persisted is not None and field == "stdout" and
                        host == "claude-code" else 9_000)
        if result is None:
            return None
        if host_cut:
            # What Lavett keeps is the text the host passed, which it had already cut: say so in the handle line.
            result.text = result.text.replace("Full original:", "As received (the host had already cut it):")
        # The saving is counted against what the model would otherwise have seen: the output itself, or, when
        # Claude Code persisted it, only its 2 KB preview.
        shown = min(result.original_bytes, HOST_PREVIEW_SHOWN) if persisted is not None and field == "stdout" \
            and host == "claude-code" else result.original_bytes
        if host == "codex":
            shown = len(observed.encode())
        if len(result.text.encode()) >= shown:
            return None
        stats["recoverable"] += result.original_bytes
        stats["tokens"] += estimate_tokens(observed if host == "codex" else field_text.encode()[:shown].decode(errors="ignore")) - estimate_tokens(result.text)
        stats["original"] += shown
        stats["reduced"] += result.reduced_bytes
        stats["kinds"].append(result.kind)
        if shown != result.original_bytes:
            stats["host_persisted"] = True
        fields[field] = result.kind
        return result.text

    if size < int(out_cfg.get("min_bytes", 2000)):
        retain(text, "output")  # small check output: kept for work records, never rewritten
        return {}
    if host == "codex":
        flat = reducer(text, "output")
        if flat is None:
            return {}
        prefix = f"Exit code: {code}\n" if code is not None and "exit status:" not in flat else (
            "" if code is not None else "[exit status: not passed to hooks by Codex]\n")
        stats["reduced"] = len((prefix + flat).encode())
        stats["tokens"] -= estimate_tokens(prefix)
        if stats["reduced"] >= stats["original"]:
            return {}
        _output_metrics(ws, session, stats)
        return {"continue": False, "stopReason": prefix + flat}
    replacement = replace_in_response(response, reducer)
    if replacement is None:
        return {}
    _output_metrics(ws, session, stats)
    return {"hookSpecificOutput": {"hookEventName": "PostToolUse", "updatedToolOutput": replacement}}


HOST_TRUNCATED = re.compile(r"\[\d+ characters truncated\]|\[\.\.\. *\d+ (?:lines|characters) truncated")


def on_tool_failure(ws: Workspace, host: str, event: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """A shell command that failed (Claude Code's PostToolUseFailure): keep what the host passed, unchanged.

    The host gives only an error text (``Exit code N`` and the output, already cut to about 10,000 characters of
    at most the first 30,000 when long), and this event cannot replace what the model sees; the record still
    serves work and check history, with the exit status and the host's truncation noted.
    """
    from lavett import hosts

    tool = str(event.get("tool_name") or "")
    error = event.get("error")
    if tool not in hosts.SHELL_TOOLS or not isinstance(error, str) or not error.strip():
        return {}
    session = str(event.get("session_id") or "")
    pol = policy(ws, session=session, config=config)
    if not pol.capture or not config["capture"].get("tool_outputs", True):
        return {}
    match = re.match(r"\s*(?:Exit code|exit code|Process exited with code)[: ]+(-?\d+)", error)
    code = int(match.group(1)) if match else None
    tool_input = event.get("tool_input") if isinstance(event.get("tool_input"), dict) else {}
    command = tool_input.get("command", tool_input.get("cmd", ""))
    if isinstance(command, list):
        command = " ".join(map(str, command))
    tool_use = str(event.get("tool_use_id") or "")
    record = make_record(host=host, role="tool", kind="tool_output", origin="tool", text=error, session=session,
                         turn=str(event.get("turn_id") or event.get("prompt_id") or ""), path=tool,
                         key_parts=[host, session, tool_use or sha256_hex(error), "tool_output", "error"],
                         meta={"command": clip(str(command or ""), 2000), "exit_code": code,
                               "exit_basis": "reported" if code is not None else "unknown", "tool_use_id": tool_use,
                               "field": "error", "shape": "host-error", "failed": True,
                               "interrupted": bool(event.get("is_interrupt")),
                               "host_truncated": bool(HOST_TRUNCATED.search(error)),
                               "duration_ms": event.get("duration_ms")},
                         redact_secrets=config["capture"].get("redact_secrets", True))
    if ws.queue_size() < capture.QUEUE_SOFT_LIMIT:
        enqueue(ws, record, output_digest=sha256_hex(error))
    else:
        capture.gap(ws, "soft-limit", record)
    return {}


def _output_metrics(ws: Workspace, session: str, stats: dict[str, Any]) -> None:
    meta = dict(stats)
    if stats.get("host_persisted"):
        meta["baseline"] = "host preview"
    _metric(ws, "output.bytes_saved", stats["original"] - stats["reduced"], unit="bytes", session=session, meta=meta)
    _metric(ws, "output.tokens_saved", stats["tokens"], unit="tokens",
            basis="estimate", session=session)


def on_stop(ws: Workspace, host: str, event: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    if event.get("stop_hook_active"):
        return {}
    session = str(event.get("session_id") or "")
    turn = str(event.get("turn_id") or event.get("prompt_id") or "")
    message = event.get("last_assistant_message")
    pol = policy(ws, session=session, config=config)
    if pol.capture and config["capture"].get("answers", True) and isinstance(message, str) and message.strip():
        record = make_record(host=host, role="assistant", kind="answer", origin="agent", text=message, session=session,
                             turn=turn, key_parts=[host, session, turn or sha256_hex(message), "answer",
                                                   sha256_hex(message)],
                             redact_secrets=config["capture"].get("redact_secrets", True))
        enqueue(ws, record)
    if pol.capture and session and event.get("transcript_path") and config["capture"].get("usage", True):
        state = _session(ws, session)
        state["transcript"] = capture.redact(str(event["transcript_path"]))[0]
        state['cwd'] = str(ws.cwd or ws.root)
        state["host"] = host
        state["last_stop"] = time.time()
        ws.save_session_state(session, state)
    return {}  # never additionalContext on Stop: it would make the model continue


def on_compact(ws: Workspace, host: str, event: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    session = str(event.get("session_id") or "")
    if session:
        ws.save_session_state(session, _new_epoch(ws.session_state(session, inherit=False), "compact"))
    summary = event.get("compact_summary")
    pol = policy(ws, session=session, config=config)
    if pol.capture and config["capture"].get("summaries", True) and isinstance(summary, str) and summary.strip():
        record = make_record(host=host, role="system", kind="summary", origin="generated", text=summary,
                             session=session, key_parts=[host, session, "summary", sha256_hex(summary)],
                             meta={"trigger": event.get("trigger")},
                             redact_secrets=config["capture"].get("redact_secrets", True))
        enqueue(ws, record)
    return {}


HANDLERS = {
    "UserPromptSubmit": on_prompt, "SessionStart": on_start, "PostToolUse": on_tool,
    "PostToolUseFailure": on_tool_failure, "Stop": on_stop,
    "PostCompact": on_compact, "PreCompact": lambda *a: {}, "SessionEnd": lambda *a: {},
    "SubagentStart": lambda *a: {}, "SubagentStop": lambda *a: {},
}


def handle(event: dict[str, Any], *, host: str, home: Path | None = None, capture_enabled: bool = True,
           legacy_profile: str | None = None) -> dict[str, Any]:
    if os.environ.get('LAVETT_DISABLED') == '1':
        return {}
    name = str(event.get("hook_event_name") or "")
    handler = HANDLERS.get(name)
    if handler is None:
        return {}
    cwd = event.get("cwd") or os.getcwd()
    try:
        ws = Workspace.at(cwd, home=home)
    except (ValueError, OSError):
        return {}
    ws.host = host
    config = capture.limited_profile(ws.config(), legacy_profile)
    if not capture_enabled:
        config = capture.merge(config, {'paused': True})
    session = str(event.get("session_id") or "")
    turn = str(event.get("turn_id") or event.get("prompt_id") or "")
    if session and turn:
        marker = ws.sessions_dir / (identity("excluded-turn", host, session, turn) + ".excluded")
        if name == "UserPromptSubmit" and "[no-memory-turn]" in str(event.get("prompt", "")):
            from lavett.util import atomic_write
            atomic_write(marker, b"")
        if marker.exists():
            return {}
    elif name == "UserPromptSubmit" and "[no-memory-turn]" in str(event.get("prompt", "")):
        return {"systemMessage": "Prompt excluded. This host supplied no turn ID to exclude later events."}
    started = time.perf_counter()
    try:
        response = handler(ws, host, event, config)
    except Exception as exc:  # fail open
        _metric(ws, "hook.error", 1, unit="count", meta={"event": name, "error": type(exc).__name__})
        response = {}
    _metric(ws, "hook.latency", round((time.perf_counter() - started) * 1000, 3), unit="ms",
            session=str(event.get("session_id") or ""), meta={"event": name, "host": host})
    ensure_worker(ws)
    return response


def main(argv: list[str] | None = None, *, legacy: bool = False) -> int:
    parser = argparse.ArgumentParser(prog="lavett hook", add_help=True)
    parser.add_argument("--host", "--client", dest="host", default="claude-code")
    parser.add_argument("--home", "--data-home", dest="home", default=None)
    parser.add_argument('--no-capture', action='store_true', help='retain the installed 0.1 capture opt-out')
    parser.add_argument('--capture-profile', choices=('prompts', 'turns', 'full'), default='prompts' if legacy else None)
    args, _unknown = parser.parse_known_args(argv)  # 0.1 flags (--session-brief, ...) are accepted and ignored
    host = {"claude": "claude-code"}.get(args.host, args.host)
    home = Path(args.home).expanduser() if args.home else data_home()
    try:
        raw = sys.stdin.buffer.read(MAX_INPUT + 1)
        if len(raw) > MAX_INPUT:
            return 0
        event = json.loads(raw.decode("utf-8")) if raw.strip() else {}
        if not isinstance(event, dict):
            return 0
        response = handle(event, host=host, home=home, capture_enabled=not args.no_capture, legacy_profile=args.capture_profile)
        if response:
            # UTF-8 whatever the code page or interpreter flags: hosts read hook output as UTF-8 JSON
            text = json.dumps(response, ensure_ascii=False)
            binary = getattr(sys.stdout, "buffer", None)
            if binary is not None:
                binary.write(text.encode("utf-8"))
                binary.flush()
            else:  # (a replaced text stream, as in tests)
                sys.stdout.write(text)
                sys.stdout.flush()
    except Exception:  # noqa: BLE001 - the host's turn must never fail because of memory
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
