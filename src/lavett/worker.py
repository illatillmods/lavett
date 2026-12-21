"""The detached capture worker: drains the queue, then does bounded background work, then exits.

One worker per workspace (a non-blocking file lock). It commits queued events in
arrival order and in short transactions, so readers (hooks, MCP, the inspector)
never wait. Afterwards it ingests local metrics, reads new model-reported usage
from host transcripts, derives work records, builds optional embeddings in
small batches and, once, imports a 0.1 store. It exits after a short idle
period; there is no resident service.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import time
from pathlib import Path

from lavett import capture, metrics, work
from lavett.capture import Workspace
from lavett.store import Store
from lavett.util import data_home, file_lock, read_json, release_lock, try_lock


def _post_commit(store: Store, event_ids: list[int]) -> None:
    if not event_ids or store.withheld():
        return
    marks = ",".join("?" * len(event_ids))
    with store.write():
        if store.withheld():
            return
        rows = store.conn.execute(f"SELECT * FROM events WHERE id IN ({marks}) AND state='live'", event_ids).fetchall()
        answers = set()
        for row in rows:
            if row["session"]:
                # Also invalidate a previously completed turn when delayed output arrives.
                first = store.conn.execute("SELECT id FROM events WHERE host=? AND session=? AND ts>=? "
                                           "AND role='assistant' AND kind='answer' AND state='live' "
                                           "ORDER BY ts,key LIMIT 1",
                                           (row["host"], row["session"], row["ts"])).fetchone()
                if first:
                    answers.add(first[0])
            if row["kind"] == "tool_output" and '"integration": "hms"' in (row["meta"] or ""):
                work.record_procedure(store, row["id"])
        for answer in sorted(answers):
            work.derive(store, answer)


def _transcripts(ws: Workspace, store: Store, budget: float = 3.0) -> int:
    if store.withheld() or not ws.config()["capture"].get("usage", True):
        return 0
    started = time.monotonic()
    total = 0
    try:
        sessions = sorted(ws.sessions_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:20]
    except OSError:
        return 0
    for path in sessions:
        if time.monotonic() - started > budget:
            break
        state = read_json(path)
        if not isinstance(state, dict):
            continue
        transcript = state.get("transcript")
        host, session_key = state.get("host"), state.get("session_key")
        if (not isinstance(transcript, str) or Path(transcript).suffix != ".jsonl"
                or host not in ("claude-code", "codex") or not isinstance(session_key, str)
                or not re.fullmatch(r"[0-9a-f]{32}", session_key)):
            # Old registrations have only the host-specific hash; wait for a native state write to bind them.
            continue

        def permitted() -> bool:
            config = ws.config()
            current = read_json(path)
            if not config["capture"].get("usage", True) or not isinstance(current, dict):
                return False
            if (current.get("host"), current.get("session_key"), current.get("transcript")) != (host, session_key, transcript):
                return False
            state_with_switches = ws.with_session_switches(session_key, current)
            registered = Workspace(ws.root, ws.home, host, ws.cwd)
            if isinstance(current.get('cwd'), str):
                try:
                    registered = Workspace.at(current['cwd'], home=ws.home)
                except (OSError, ValueError):
                    return False
                if registered.key != ws.key:
                    return False
                registered.host = host
            selected = registered.config()
            return (selected['capture'].get('usage', True) and
                    capture.policy(registered, config=selected, session_state=state_with_switches).capture)

        try:
            total += metrics.parse_transcript(store, transcript, host=host, session=path.stem, permitted=permitted)
        except (OSError, ValueError):
            continue
    return total


def _embeddings(ws: Workspace, store: Store, budget: float = 5.0) -> int:
    config = ws.config()
    if config.get("semantic", "auto") == "off":
        return 0
    try:
        from lavett import models

        stack = models.Models(config, ws.home)
        if not stack.available("embedder"):
            return 0  # nothing is imported or loaded when the optional model is absent
        if store.conn.execute("SELECT 1 FROM chunks LIMIT 1").fetchone() is None:
            return 0
        started = time.perf_counter()
        embedder = stack.embedder
        if embedder is None:
            return 0
        done = models.embed_pending(store, embedder, budget=budget)
        if done:
            with store.write():
                store.metric("embed.ms", round((time.perf_counter() - started) * 1000, 2), unit="ms",
                             basis="measured", meta={"chunks": done, "model": embedder.name})
        return done
    except Exception:
        return 0


def _compression(ws: Workspace, store: Store, budget: float = 5.0) -> int:
    """Experiment: keep-probabilities for long passages, computed here so no prompt ever loads the model."""
    config = ws.config()
    if not (config.get("experiments") or {}).get("learned_compression"):
        return 0
    try:
        from lavett import compress, models

        return compress.fill(store, models.Models(config, ws.home), budget=budget)
    except Exception as exc:  # an experiment must never lose captures
        with store.write():
            store.metric("compress.error", 1, unit="count", basis="measured", meta={"error": type(exc).__name__})
        return 0


def _legacy(ws: Workspace, store: Store) -> None:
    """Import the workspace's 0.1 store once, and again whenever it has changed since (a period spent back on 0.1:
    what it captured, retracted or erased meanwhile is carried over; ``migrate_v1``)."""
    if not ws.legacy_db.exists():
        return
    if ws.settings().get("legacy_migration") == "skip":
        return
    try:
        from lavett import migrate_v1

        if migrate_v1.up_to_date(ws, store):
            return
        report = migrate_v1.migrate(ws, store)
        with store.write():
            store.set_meta("legacy_migrated", json.dumps(report, sort_keys=True))
    except Exception as exc:  # recorded, retried on a later run
        with store.write():
            store.metric("legacy.migration_error", 1, unit="count", basis="measured",
                         meta={"error": type(exc).__name__})


def _rules(store: Store) -> None:
    """A store derived under earlier authority rules is replayed once, before new captures are indexed."""
    from lavett import indexer

    started = time.perf_counter()
    if indexer.ensure_rules(store):
        with store.write():
            store.metric("worker.rules_replay_ms", round((time.perf_counter() - started) * 1000, 2), unit="ms",
                         basis="measured", meta={"rules": store.meta("state_rules")})


def run(root: Path, home: Path, *, idle: float = 1.5, max_seconds: float = 600.0, background: bool = True) -> dict:
    ws = Workspace(root, home)
    summary = {"committed": 0, "duplicates": 0, "refused": 0, "corrupt": 0, "usage_rows": 0, "embedded": 0,
               "compressed": 0}
    metrics_failure: OSError | sqlite3.Error | None = None
    started = time.monotonic()
    while time.monotonic() - started < max_seconds:
        # Serialize startup with read-only liveness probes. A probe must never
        # look like an existing worker and consume a producer's only wake-up.
        # The gate covers just the reservation attempt, never background work.
        with file_lock(ws.dir / "worker.start.lock"):
            lock = try_lock(ws.dir / "worker.lock")
        if lock is None:
            summary["busy"] = True
            break
        try:
            ws.ensure()
            store = Store(ws.db_path)
            try:
                _legacy(ws, store)
                _rules(store)
                quiet = None
                upkeep_done = False  # background upkeep runs once per batch of new work, not on every idle tick
                while time.monotonic() - started < max_seconds:
                    report = capture.drain(ws, store=store)
                    for key in ("committed", "duplicates", "refused", "corrupt"):
                        summary[key] += getattr(report, key)
                    if report.committed or report.corrupt:
                        upkeep_done = False
                        with store.write():
                            store.metric("worker.drain_ms", report.seconds * 1000, unit="ms", basis="measured",
                                         meta={"committed": report.committed, "duplicates": report.duplicates,
                                               "corrupt": report.corrupt, "remaining": report.remaining})
                    if metrics_failure is None:
                        try:
                            metrics.ingest_spool(ws, store)
                        except (OSError, sqlite3.Error) as exc:
                            # Finish the capture queue and report the telemetry error afterwards.
                            if store.conn.in_transaction:
                                raise  # the connection is unsafe for the next capture batch
                            metrics_failure = exc
                    if report.deferred_reason:
                        # A newly published event can arrive after drain's
                        # empty enumeration. Zero progress alone is never a
                        # refusal: the producer saw our reservation and relies
                        # on this worker to consume it without another hook.
                        summary["deferred"] = report.remaining
                        with store.write():
                            store.metric("worker.deferred", report.remaining, unit="count", basis="measured",
                                         meta={"reason": report.deferred_reason})
                        break
                    if ws.queue_size():
                        quiet = None
                        continue
                    if background and not upkeep_done:
                        upkeep_done = True
                        summary["usage_rows"] += _transcripts(ws, store)
                        summary["embedded"] += _embeddings(ws, store)
                        summary["compressed"] += _compression(ws, store)
                        try:
                            from lavett import maintenance

                            summary["maintenance"] = maintenance.run(store, ws.config())
                        except Exception as exc:  # upkeep must never lose captures
                            summary["maintenance"] = {"error": type(exc).__name__}
                    if ws.queue_size():
                        continue
                    if quiet is None:
                        quiet = time.monotonic()
                    elif time.monotonic() - quiet >= idle:
                        break
                    time.sleep(0.1)
            finally:
                store.close()
        finally:
            try:
                (ws.dir / "worker.last").touch()
            except OSError:
                pass
            release_lock(lock)
        if summary.get("deferred") or not ws.queue_size():  # re-check after releasing: no lost wake-up
            break
    if metrics_failure is not None:
        raise metrics_failure
    return summary


def _record_failure(root: Path, home: Path, exc: BaseException | None) -> None:
    """A detached worker has no output anyone reads: a run that fails leaves its exception's type and the place
    it was raised (never its message, which can hold captured text) in ``worker.error``, which ``lavett status``
    shows; a run that completes removes it."""
    import traceback

    try:
        target = Workspace(root, home).dir / "worker.error"
        if exc is None:
            target.unlink(missing_ok=True)
            return
        frames = [f for f in traceback.extract_tb(exc.__traceback__) if "lavett" in f.filename.replace("\\", "/")]
        last = frames[-1] if frames else None
        info = {"at": time.time(), "type": type(exc).__name__,
                "where": f"{Path(last.filename).name}:{last.lineno} {last.name}" if last else ""}
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(info, sort_keys=True), encoding="utf-8")
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lavett worker")
    parser.add_argument("--root", required=True)
    parser.add_argument("--home", default=None)
    parser.add_argument("--idle", type=float, default=1.5)
    parser.add_argument("--foreground", action="store_true", help="print the summary")
    args = parser.parse_args(argv)
    home = Path(args.home) if args.home else data_home()
    try:
        summary = run(Path(args.root), home, idle=args.idle)
    except Exception as exc:  # noqa: BLE001 - recorded where status and diagnostics can read it, then raised
        _record_failure(Path(args.root), home, exc)
        raise
    if not summary.get("busy"):
        _record_failure(Path(args.root), home, None)
    if args.foreground:
        print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
