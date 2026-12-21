"""Selectable experiments. Each is off unless ``config.experiments.<name>`` is true.

* ``routing``         model routing: a calibrated estimate of whether a request needs a
                      strong model, and an integration where the host supports one.
                      Claude Code cannot switch the model of a running turn from a hook, but
                      it can delegate to a subagent pinned to a smaller model: ``lavett route
                      enable`` installs one (``lavett-quick``, Haiku) and the prompt hook then
                      names it on requests the router expects a small model to handle. The
                      main model decides; nothing is switched behind its back. Codex has no
                      per-request switch (the next session can start with ``codex -m``), so
                      there the result is advice only, and the capability matrix says so.
                      Python callers that own their model calls get real control:
                      :class:`Router` tries the cheaper model, escalates when the caller's
                      ``accept`` check rejects the result, and records each outcome (no
                      content) so ``lavett route fit --history`` calibrates on them. The
                      prior is a heuristic until it is fitted (held-out Brier score reported).
* ``learned_compression``  LLMLingua-2 shortening of long evidence excerpts in packets
                      (see :mod:`lavett.compress`; scores computed in the background, never
                      on the prompt path; never presented as verbatim).
* ``skip_redundant_reads`` (Claude Code) replace a re-read of an unchanged file in
                      the same context epoch with a pointer to the earlier read.
                      Off by default: a host may have cleared the earlier tool
                      result from context, which Lavett cannot see.
* ``answer_reuse``    reuse a typed-decision answer only while its evidence is
                      unchanged (see :class:`lavett.decide.ReuseCache`).
"""

from __future__ import annotations

import json
import math
import os
import random
import re
from pathlib import Path
from typing import Any

FEATURES = ("words", "code", "error_log", "multi_step", "design", "question", "files_named", "short_ack", "history")
PRIOR = {"bias": -0.6, "words": 0.9, "code": 0.5, "error_log": 0.6, "multi_step": 0.9, "design": 1.1,
         "question": -0.3, "files_named": 0.4, "short_ack": -2.5, "history": 0.2}


def features(prompt: str, *, history_events: int = 0) -> dict[str, float]:
    words = len(prompt.split())
    return {
        "words": min(1.0, math.log1p(words) / math.log1p(400)),
        "code": 1.0 if re.search(r"```|\bdef |\bclass |function |=>|;\s*$|\{\s*$", prompt, re.M) else 0.0,
        "error_log": 1.0 if re.search(r"Traceback|Error:|error\[|FAILED|panicked|exception", prompt) else 0.0,
        "multi_step": 1.0 if re.search(r"\b(then|after that|step \d|first,|finally|and also|refactor|migrate|"
                                       r"end-to-end|across|every|all of)\b", prompt, re.I) else 0.0,
        "design": 1.0 if re.search(r"\b(design|architecture|plan|trade-?offs?|why|strategy|approach|security|"
                                   r"performance|concurrency|race)\b", prompt, re.I) else 0.0,
        "question": 1.0 if prompt.strip().endswith("?") and words < 25 else 0.0,
        "files_named": min(1.0, len(re.findall(r"[\w/.-]+\.[a-z]{1,5}\b", prompt)) / 5),
        "short_ack": 1.0 if words <= 4 and not prompt.strip().endswith("?") else 0.0,
        "history": min(1.0, math.log1p(history_events) / math.log1p(10_000)),
    }


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


HOST_SUPPORT = {
    "claude-code": "delegation: the lavett-quick subagent (pinned to Haiku) when `lavett route enable` installed it; "
                   "a hook cannot switch the model of a running turn",
    "codex": "advice only: Codex has no per-request model switch; start the next session with `codex -m <model>`",
    "api": "full control: lavett.experiments.Router calls the model you pass for each tier",
    "mcp": "advice only: an MCP tool cannot change the client's model",
}
SMALL_NAMES = re.compile(r"haiku|mini|nano|flash|small|lite|tiny|8b|7b|3b|1b", re.I)
AGENT_NAME = "lavett-quick"
AGENT_MARK = "<!-- written by lavett route enable; removed by lavett route disable -->"
AGENT_TEXT = f"""---
name: {AGENT_NAME}
description: Routine, well-specified requests (a small edit, a lookup, a rename, formatting, running a known command). Lavett's routing experiment names this agent when a request looks routine; use your judgement.
model: haiku
---
{AGENT_MARK}
You handle routine, well-specified tasks quickly and exactly as asked. If the task turns out to need design judgement,
changes across many files, or debugging an unclear failure, stop and say so instead of guessing, so the main
conversation can take it over.
"""


def tier_of(model: str, config: dict[str, Any] | None = None) -> str:
    """'small' or 'strong' for a model name (``routing.tiers`` in the configuration overrides the name rule)."""
    tiers = ((config or {}).get("routing") or {}).get("tiers") or {}
    for tier, names in tiers.items():
        if model in (names or []):
            return str(tier)
    return "small" if SMALL_NAMES.search(model or "") else "strong"


def route(prompt: str, *, weights: dict[str, float] | None = None, history_events: int = 0,
          threshold: float = 0.5, host: str = "api") -> dict[str, Any]:
    w = weights or PRIOR
    f = features(prompt, history_events=history_events)
    score = w.get("bias", 0.0) + sum(w.get(k, 0.0) * v for k, v in f.items())
    p = _sigmoid(score)
    tier = "strong" if p >= threshold else "small"
    return {"tier": tier, "p_strong": round(p, 3), "features": f,
            "basis": "calibrated on your outcomes" if weights else "uncalibrated heuristic prior",
            "host_support": HOST_SUPPORT.get(host, HOST_SUPPORT["mcp"]),
            "note": "an estimate, not a guarantee: keep checking results, and refit as outcomes accumulate"}


def note_for_prompt(prompt: str, *, home: Path, config: dict[str, Any], history_events: int = 0) -> str:
    """The one-line routing note the Claude Code prompt hook adds, or '' (experiment off, no agent, not routine)."""
    settings = (config.get("routing") or {})
    if not (config.get("experiments") or {}).get("routing") or not agent_installed(home):
        return ""
    advice = route(prompt, weights=load_weights(home), history_events=history_events,
                   threshold=float(settings.get("threshold", 0.5)), host="claude-code")
    small_needed = float(settings.get("min_p_small", 0.7))
    if advice["tier"] != "small" or 1 - advice["p_strong"] < small_needed:
        return ""
    return (f"[lavett route (experiment): this request looks routine (p_small {1 - advice['p_strong']:.2f}, "
            f"{advice['basis']}); the {AGENT_NAME} subagent (Haiku) can likely do it. Your call.]")


def fit(rows: list[dict[str, Any]], *, epochs: int = 400, lr: float = 0.5, seed: int = 7) -> dict[str, Any]:
    """Logistic regression on labelled requests: {"prompt" | "features": ..., "needed_strong": true/false}."""
    data = [(r["features"] if isinstance(r.get("features"), dict) else
             features(r["prompt"], history_events=int(r.get("history_events", 0))), 1.0 if r["needed_strong"] else 0.0)
            for r in rows if ("prompt" in r or isinstance(r.get("features"), dict)) and "needed_strong" in r]
    data = [({k: float(f.get(k, 0.0)) for k in FEATURES}, y) for f, y in data]
    if len(data) < 10:
        raise ValueError("need at least 10 labelled requests to fit a router")
    rnd = random.Random(seed)
    rnd.shuffle(data)
    split = max(1, len(data) // 5)
    held, train = data[:split], data[split:]
    w = {k: 0.0 for k in ("bias", *FEATURES)}
    for _ in range(epochs):
        for f, y in train:
            p = _sigmoid(w["bias"] + sum(w[k] * f[k] for k in FEATURES))
            g = p - y
            w["bias"] -= lr * g / len(train)
            for k in FEATURES:
                w[k] -= lr * (g * f[k] + 0.01 * w[k]) / len(train)

    def brier(ws, rows_):
        return sum((_sigmoid(ws["bias"] + sum(ws[k] * f[k] for k in FEATURES)) - y) ** 2 for f, y in rows_) / len(rows_)

    return {"weights": {k: round(v, 5) for k, v in w.items()}, "train": len(train), "held_out": len(held),
            "brier_held_out": round(brier(w, held), 4), "brier_prior_held_out": round(brier(PRIOR, held), 4),
            "base_rate": round(sum(y for _, y in data) / len(data), 3)}


def load_weights(home: Path) -> dict[str, float] | None:
    path = home / "router.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))["weights"]
    except (OSError, ValueError, KeyError):
        return None


def compressor(config: dict[str, Any], store=None, models=None):
    """The packet-time half of learned compression (stored keep-scores only), or None when the experiment is off."""
    if not (config.get("experiments") or {}).get("learned_compression") or store is None:
        return None
    from lavett import compress
    from lavett.models import Models

    return compress.Squeezer(store, models or Models(config), config)


# --------------------------------------------------------------------------- routing: calibration from outcomes
def record_outcome(store, *, prompt: str, tier: str, accepted: bool, model: str = "", history_events: int = 0) -> None:
    """Remember one routed attempt as features and outcome only (never the prompt text)."""
    with store.write():
        store.metric("route.outcome", 1.0 if accepted else 0.0, unit="outcome", basis="measured",
                     meta={"tier": tier, "model": model[:80], "accepted": bool(accepted),
                           "features": features(prompt, history_events=history_events)})


def history_rows(store, config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Labelled requests from local records: Router outcomes, and finished tasks whose checks ran.

    Only attempts by a *small* model teach anything: success means a small model sufficed (not strong);
    failure means it did not. A strong model's success says nothing about whether a small one would have
    done, so those are not labels.
    """
    rows: list[dict[str, Any]] = []
    for (meta,) in store.conn.execute("SELECT meta FROM metrics WHERE name='route.outcome'"):
        data = json.loads(meta or "{}")
        if data.get("tier") == "small" and isinstance(data.get("features"), dict):
            rows.append({"features": data["features"], "needed_strong": not data.get("accepted")})
    from lavett.util import identity

    for work in store.conn.execute("SELECT w.*, e.host, e.blob, e.ts AS pts FROM work w JOIN events e ON e.id=w.event "
                                   "WHERE w.kind='task' AND w.status IN ('checks-passed','checks-failed')").fetchall():
        tag = identity(work["host"], work["session"])[:32] if work["session"] else ""
        models = {json.loads(m[0] or "{}").get("model") or "" for m in store.conn.execute(
            "SELECT meta FROM metrics WHERE basis='model-reported' AND session=? AND ts BETWEEN ? AND ?",
            (tag, work["pts"] - 1, work["ts"] + 1))}
        models.discard("")
        if not models or any(tier_of(m, config) != "small" for m in models):
            continue
        text = store.blob_text(work["blob"]) if work["blob"] else ""
        if text:
            rows.append({"features": features(text), "needed_strong": work["status"] == "checks-failed"})
    return rows


def fit_rows(rows: list[dict[str, Any]], **kwargs) -> dict[str, Any]:
    """Fit on rows carrying either a prompt or precomputed features."""
    prepared = [{"prompt": r["prompt"], "needed_strong": r["needed_strong"]} if "prompt" in r else r for r in rows]
    if sum(1 for r in prepared if r.get("needed_strong")) in (0, len(prepared)):
        raise ValueError("the outcomes are all of one kind; a router needs both successes and failures of the "
                         "small model to calibrate")
    return fit(prepared, **kwargs)


# --------------------------------------------------------------------------- routing: Claude Code integration
def _agents_dir(env: dict | None = None) -> Path:
    from lavett import hosts

    return hosts._claude_dir(dict(env or os.environ)) / "agents"


def agent_installed(home: Path | None = None, env: dict | None = None) -> bool:
    path = _agents_dir(env) / f"{AGENT_NAME}.md"
    try:
        return path.is_file() and AGENT_MARK in path.read_text(encoding="utf-8")
    except OSError:
        return False


def enable(home: Path, env: dict | None = None) -> dict[str, Any]:
    """Install the lavett-quick subagent for Claude Code and turn the routing experiment on."""
    from lavett.capture import set_global
    from lavett.util import atomic_write

    path = _agents_dir(env) / f"{AGENT_NAME}.md"
    if path.exists() and AGENT_MARK not in path.read_text(encoding="utf-8", errors="replace"):
        raise RuntimeError(f"{path} exists and was not written by Lavett; nothing changed")
    atomic_write(path, AGENT_TEXT.encode("utf-8"), mode=0o644)
    set_global(home, "experiments.routing", True)
    return {"agent": str(path), "routing": True, "hosts": HOST_SUPPORT}


def disable(home: Path, env: dict | None = None) -> dict[str, Any]:
    from lavett.capture import set_global

    path = _agents_dir(env) / f"{AGENT_NAME}.md"
    removed = False
    if path.is_file() and AGENT_MARK in path.read_text(encoding="utf-8", errors="replace"):
        path.unlink()
        removed = True
    set_global(home, "experiments.routing", False)
    return {"agent_removed": removed, "routing": False}


class Admission:
    """Pre-dispatch reservation for caller-owned clients. No network or provider is bundled.

    A client must enforce its own hard per-call bound. Units are integer millionths of
    the agreed currency. An interrupted or unreported call consumes its full reservation.
    """

    def __init__(self, *, provider, model_caps, total, max_calls):
        from threading import Lock

        if not isinstance(provider, str) or not provider.strip() or not model_caps:
            raise ValueError("explicit provider and model pins required")
        for model, cap in model_caps.items():
            if not isinstance(model, str) or not model.strip() or any(
                    alias in model.casefold() for alias in ("auto", "latest", "*")):
                raise ValueError("exact model identity required")
            if type(cap) is not int or cap < 0:
                raise ValueError("invalid maximum cost")
        if type(total) is not int or total < 0 or type(max_calls) is not int or max_calls < 1:
            raise ValueError("explicit cost and call limits required")
        self.provider, self.caps = provider, dict(model_caps)
        self.remaining, self.calls = total, max_calls
        self.lock = Lock()
        self.ledger = []

    def dispatch(self, client, model, prompt):
        with self.lock:
            cap = self.caps.get(model)
            if cap is None or self.remaining < cap or self.calls < 1:
                raise RuntimeError("model not authorized or reservation exhausted")
            self.calls -= 1
            self.remaining -= cap
            receipt = {"provider": self.provider, "model": model, "reserved": cap, "charge": None}
            self.ledger.append(receipt)
        response = client(prompt, provider=self.provider, model=model, max_cost=cap)
        if response.get("model") != model or response.get("provider") != self.provider:
            raise ValueError("provider or model differs from reservation")
        cost = response.get("charge")
        if type(cost) is not int or not 0 <= cost <= cap:
            raise ValueError("missing or inconsistent charge")
        with self.lock:
            receipt["charge"] = cost
            self.remaining += cap - cost
        return response["result"]


class Router:
    """Both the first attempt and any fallback must pass the same explicit admission policy."""

    def __init__(self, small, strong, *, admission: Admission, small_model: str, strong_model: str,
                 accept=None, memory=None, threshold: float = 0.5):
        if not isinstance(admission, Admission) or {small_model, strong_model} - set(admission.caps):
            raise ValueError("both tiers require authorized model pins")
        self.admission = admission
        self.small, self.strong, self.accept = small, strong, accept
        self.memory = memory
        self.threshold = threshold
        self.small_model, self.strong_model = small_model, strong_model

    def run(self, prompt: str) -> dict[str, Any]:
        weights = load_weights(self.memory.home) if self.memory is not None else None
        events = self.memory.store.counts()["live"] if self.memory is not None and self.memory.db_path.exists() else 0
        advice = route(prompt, weights=weights, history_events=events, threshold=self.threshold)
        attempts = []
        if advice["tier"] == "small":
            result = self.admission.dispatch(self.small, self.small_model, prompt)
            ok = bool(self.accept(result)) if self.accept is not None else None
            attempts.append({"tier": "small", "accepted": ok})
            if self.accept is not None and self.memory is not None:
                record_outcome(self.memory.store, prompt=prompt, tier="small", accepted=bool(ok),
                               model=self.small_model, history_events=events)
            if ok is not False:
                return {"result": result, "tier": "small", "escalated": False, "advice": advice,
                        "attempts": attempts}
        result = self.admission.dispatch(self.strong, self.strong_model, prompt)
        ok = bool(self.accept(result)) if self.accept is not None else None
        attempts.append({"tier": "strong", "accepted": ok})
        return {"result": result, "tier": "strong", "escalated": advice["tier"] == "small", "advice": advice,
                "attempts": attempts}
