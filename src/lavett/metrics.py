"""Local, content-free measurement and an honest impact report.

What is recorded, and how it is labelled:

* ``measured``        local timings and counts (hook latency, packets, bypasses);
* ``estimate``        token counts from Lavett's tokenizer-free estimator;
* ``model-reported``  usage the host wrote into its own session transcript
                      (Claude Code ``message.usage``; Codex ``token_count``);
                      the transcript format is not a stable interface;
* ``price-estimate``  list-price arithmetic, only for models with a configured price.

Actual charges and subscription allowance are never visible to Lavett and are
reported as unknown. Savings that would need a counterfactual (reads and tool
calls the model did not make) are not inferred from these numbers.
"""

from __future__ import annotations

import json
import math
import os
import secrets
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lavett.util import LockBusy, file_lock, identity, sha256_hex

if TYPE_CHECKING:
    from lavett.store import Store


SPOOL_NAME = "metrics.jsonl"
SPOOL_LOCK = "metrics.lock"
SPOOL_COMMITTED = "metrics_spool_committed"


def append_spool(ws, line: bytes) -> None:
    # Keep the append handle closed before the ingester rotates the file.
    with file_lock(ws.dir / SPOOL_LOCK, timeout=0.25):
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0)
        fd = os.open(ws.dir / SPOOL_NAME, flags, 0o600)
        with os.fdopen(fd, "ab") as stream:
            stream.write(line)


def staged_spools(ws) -> list[Path]:
    # Older *.ingesting files lacked a commit receipt. Leave their contents alone.
    return sorted(ws.dir.glob("metrics.*.pending"))


def _sharing_violation(exc: PermissionError) -> bool:
    return getattr(exc, "winerror", None) in (32, 33)  # sharing or byte-range lock violation


def _stage_spool(ws, path: Path) -> Path | None:
    working = ws.dir / f"metrics.{secrets.token_hex(12)}.pending"
    try:
        with file_lock(ws.dir / SPOOL_LOCK, timeout=0):
            os.replace(path, working)
    except (LockBusy, FileNotFoundError):
        return None
    except PermissionError as exc:
        if _sharing_violation(exc):
            return None  # an older hook or a status reader can still have the file open
        raise
    return working


def _ingest_rows(store: Store, path: Path) -> int:
    count = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
            name, value = str(row["name"]), float(row["value"])
            timestamp = float(row.get("ts", time.time()))
        except (ValueError, KeyError, TypeError, OverflowError):
            continue
        meta = row.get("meta") or {}
        if not (math.isfinite(value) and math.isfinite(timestamp) and isinstance(meta, dict)):
            continue
        store.metric(name, value, unit=str(row.get("unit", "")), basis=str(row.get("basis", "measured")),
                     session=str(row.get("session", "")), meta=meta, ts=timestamp)
        count += 1
    return count


def ingest_spool(ws, store: Store) -> int:
    """Commit a spool batch and its receipt together, then remove the completed file."""
    path = ws.dir / SPOOL_NAME
    if not staged_spools(ws):
        try:
            path.stat()
        except FileNotFoundError:
            return 0

    count = 0
    with store.lock:
        if store.conn.in_transaction:
            return 0  # an outer transaction could still roll back after this call
        with store.write():
            # The worker and impact CLI serialize here. Finish the previous batch before claiming another.
            staged = staged_spools(ws)
            working = staged[0] if staged else _stage_spool(ws, path)
            if working is None:
                return 0
            if store.meta(SPOOL_COMMITTED) != working.name:
                count = _ingest_rows(store, working)
                store.set_meta(SPOOL_COMMITTED, working.name)
    try:
        working.unlink(missing_ok=True)
    except PermissionError as exc:
        if not _sharing_violation(exc):
            raise
        # A reader still holds the file. The durable receipt makes the next cleanup safe to retry.
    return count


def parse_transcript(store: Store, path: str, *, host: str, session: str, max_bytes: int = 8_000_000,
                     permitted: Callable[[], bool] | None = None) -> int:
    """Read new model-reported usage from a host transcript, from the last stored offset."""
    file = Path(path)
    if (permitted is not None and not permitted()) or store.withheld() or file.is_symlink() or not file.is_file():
        return 0
    file_id = identity("usage", host, session, str(file))
    row = store.conn.execute("SELECT offset FROM transcripts WHERE path=?", (file_id,)).fetchone()
    offset = previous_offset = int(row[0]) if row else 0
    size = file.stat().st_size
    if size < offset:
        offset = 0  # rotated or rewritten
    with file.open("rb") as stream:
        if offset:
            stream.seek(max(0, offset - 512))
            if sha256_hex(stream.read(min(offset, 512))) != store.meta("usage-tail:" + file_id):
                offset = 0
        if size == offset:
            return 0
        stream.seek(offset)
        chunk = stream.read(max_bytes)
    last_newline = chunk.rfind(b"\n")
    if last_newline < 0:
        return 0
    chunk = chunk[: last_newline + 1]
    seen: set[str] = set()
    rows: list[tuple[str, float, dict[str, Any], float]] = []
    session_tag = session[:64]
    for raw in chunk.splitlines():
        try:
            item = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(item, dict):
            continue
        ts = _ts(item.get("timestamp"))
        message = item.get("message") if isinstance(item.get("message"), dict) else None
        if host == "claude-code" and item.get("type") == "assistant" and message and isinstance(message.get("usage"), dict):
            ident = identity(host, session, message.get("id") or item.get("requestId") or item.get("uuid") or sha256_hex(raw))
            if ident in seen or _seen(store, ident):
                continue
            seen.add(ident)
            usage = message["usage"]
            meta = {"model": message.get("model"), "request": ident[:40], "host": host}
            for key, name in (("input_tokens", "usage.input"), ("cache_read_input_tokens", "usage.cache_read"),
                              ("cache_creation_input_tokens", "usage.cache_write"), ("output_tokens", "usage.output")):
                value = usage.get(key)
                if isinstance(value, (int, float)):
                    rows.append((name, float(value), meta, ts))
        payload = item.get("payload") if isinstance(item.get("payload"), dict) else None
        if host == "codex" and payload and payload.get("type") == "token_count" and isinstance(payload.get("info"), dict):
            last = payload["info"].get("last_token_usage")
            if isinstance(last, dict):
                ident = identity(host, session, item.get("id") or payload["info"].get("total_token_usage") or sha256_hex(raw))
                if ident in seen or _seen(store, ident):
                    continue
                seen.add(ident)
                meta = {"model": payload["info"].get("model") or item.get("model"), "host": host}
                # Codex token_count includes both cache categories in total input and reasoning in output.
                meta["schema"] = "codex/token_count:inclusive-input"
                cached = last.get("cached_input_tokens")
                written = last.get("cache_write_input_tokens")
                total = last.get("input_tokens")
                if any(type(x) not in (int, float) or x < 0 for x in (cached, written, total) if x is not None):
                    continue
                for key, name in (("input_tokens", "usage.input_total"), ("cached_input_tokens", "usage.cache_read"),
                                  ("cache_write_input_tokens", "usage.cache_write"), ("output_tokens", "usage.output"),
                                  ("reasoning_output_tokens", "usage.reasoning")):
                    value = last.get(key)
                    if isinstance(value, (int, float)):
                        rows.append((name, float(value), meta, ts))
                if total is not None and cached is not None and written is not None and total >= cached + written:
                    rows.append(("usage.input", total - cached - written, meta, ts))
                else:
                    rows.append(("usage.incomplete", 1, meta, ts))
    with store.write():
        if store.withheld() or (permitted is not None and not permitted()):
            return 0
        current = store.conn.execute("SELECT offset FROM transcripts WHERE path=?", (file_id,)).fetchone()
        if int(current[0] if current else 0) != previous_offset:
            return 0  # another reader advanced this file before the writer reservation
        with file.open("rb") as stream:
            length = min(512, offset + len(chunk))
            stream.seek(offset + len(chunk) - length)
            end = stream.read(length)
            if not end.endswith(chunk[-min(length, len(chunk)):]):
                return 0
        if permitted is not None and not permitted():
            return 0
        store.set_meta("usage-tail:" + file_id, sha256_hex(end))
        for name, value, meta, ts in rows:
            store.metric(name, value, unit="tokens", basis="model-reported", session=session_tag, meta=meta, ts=ts)
        for ident in seen:
            store.conn.execute("INSERT OR IGNORE INTO cache(key,scope,rev,value,ts) VALUES(?,?,?,?,?)",
                               ("usage-seen:" + ident, "usage", 0, "1", time.time()))
        store.conn.execute("INSERT INTO transcripts(path,offset,session,host,ts) VALUES(?,?,?,?,?) "
                           "ON CONFLICT(path) DO UPDATE SET offset=excluded.offset, ts=excluded.ts",
                           (file_id, offset + len(chunk), session_tag, host, time.time()))
    return len(rows)


def _seen(store: Store, ident: str) -> bool:
    return store.conn.execute("SELECT 1 FROM cache WHERE key=?", ("usage-seen:" + ident,)).fetchone() is not None


def _ts(value: Any) -> float:
    from lavett.util import parse_iso

    parsed = parse_iso(value) if isinstance(value, str) else None
    return parsed if parsed is not None else time.time()


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)

    def pct(p: float) -> float:
        index = min(len(ordered) - 1, max(0, int(round(p * (len(ordered) - 1)))))
        return round(ordered[index], 2)

    return {"n": len(ordered), "p50": pct(0.5), "p95": pct(0.95), "p99": pct(0.99), "max": round(ordered[-1], 2)}


def impact(store: Store, *, prices: dict[str, dict[str, float]] | None = None, since: float | None = None) -> dict[str, Any]:
    conn = store.conn
    where = "WHERE ts >= ?" if since else ""
    params: tuple = (since,) if since else ()

    def values(name: str) -> list[float]:
        return [r[0] for r in conn.execute(f"SELECT value FROM metrics {where + (' AND' if where else 'WHERE')} name=?",
                                           (*params, name))]

    hook_latency = values("hook.latency")
    packet_latency = values("packet.latency")
    packets = values("packet.tokens")
    briefs = values("brief.tokens")
    saved_bytes = values("output.bytes_saved")
    bypass: dict[str, int] = {}
    for (meta,) in conn.execute(f"SELECT meta FROM metrics {where + (' AND' if where else 'WHERE')} name='packet.latency'",
                                params):
        reason = (json.loads(meta) or {}).get("bypass") or "injected"
        bypass[reason] = bypass.get(reason, 0) + 1
    usage: dict[str, dict[str, float]] = {}
    for name, value, meta in conn.execute(
            f"SELECT name, value, meta FROM metrics {where + (' AND' if where else 'WHERE')} basis='model-reported'",
            params):
        model = (json.loads(meta) or {}).get("model") or "unknown"
        usage.setdefault(model, {})
        usage[model][name] = usage[model].get(name, 0.0) + value
    priced: dict[str, Any] = {}
    for model, counts in usage.items():
        price = (prices or {}).get(model)
        if not price:
            priced[model] = "unknown: no configured price for this model"
            continue
        if counts.get("usage.incomplete") or "usage.input" not in counts or "usage.output" not in counts or any(
                counts.get("usage." + k, 0) and k not in price for k in ("input", "cache_read", "cache_write", "output")):
            priced[model] = "unknown: incomplete metering or pricing"
            continue
        total = (counts.get("usage.input", 0) * price.get("input", 0) + counts.get("usage.cache_read", 0) *
                 price.get("cache_read", 0) + counts.get("usage.cache_write", 0) * price.get("cache_write", 0) +
                 counts.get("usage.output", 0) * price.get("output", 0)) / 1_000_000
        priced[model] = round(total, 4)
    errors = int(conn.execute(f"SELECT count(*) FROM metrics {where + (' AND' if where else 'WHERE')} name='hook.error'",
                              params).fetchone()[0])
    added = sum(packets) + sum(briefs)
    removed = sum(values("output.tokens_saved"))
    mcp_tokens = 0
    mcp_calls = 0
    for (meta,) in conn.execute(f"SELECT meta FROM metrics {where + (' AND' if where else 'WHERE')} name='mcp.call'",
                                params):
        mcp_calls += 1
        mcp_tokens += int((json.loads(meta) or {}).get("tokens") or 0)
    work_rows = conn.execute("SELECT status, count(*) FROM work WHERE kind='task' AND ts>=? GROUP BY status",
                             (since if since is not None else -1e20,)).fetchall()
    tasks = {r[0]: r[1] for r in work_rows}
    verified = tasks.get("checks-passed", 0)
    background = {name: round(sum(values(name)), 1) for name in ("worker.drain_ms", "embed.ms", "maintenance.ms")}
    return {
        "hook_latency_ms": _percentiles(hook_latency),
        "packet_latency_ms": _percentiles(packet_latency),
        "packets": {"generated": len(packets), "injected": None,
                    "delivery_confirmations": int(sum(values("delivery.confirmed"))),
                    "basis": "generated context, native delivery unconfirmed", "tokens_added_estimate": int(sum(packets)),
                    "briefs": len(briefs), "brief_tokens_estimate": int(sum(briefs)), "decisions": bypass},
        "tool_output": {"reductions": len(saved_bytes), "bytes_removed": int(sum(saved_bytes)),
                        "tokens_removed_estimate": int(removed)},
        "context_delta_tokens_estimate": int(added - removed + mcp_tokens),
        "mcp": {"calls": mcp_calls, "tokens_returned_estimate": mcp_tokens},
        "background_ms": background,
        "tasks": {"by_status": tasks, "reported_checks_passed": verified, "accepted_tasks": None,
                  "model_reported_tokens_per_verified_task": "unknown",
                  "reason": "host usage is not bound to accepted task IDs"},
        "model_reported_usage": usage,
        "estimated_price_usd": priced,
        "actual_charges": "unknown: not visible to Lavett",
        "allowance": "unknown: not visible to Lavett",
        "counterfactual": "A paired comparison is needed to measure avoided reads, tool calls and retries.",
        "hook_errors": errors,
    }


def median(values: list[float]) -> float:
    return statistics.median(values) if values else 0.0
