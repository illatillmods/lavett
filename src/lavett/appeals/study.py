"""Packaged, offline tooling for the pre-registered Appeals adviser study."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Iterable, Mapping

from lavett.appeals.stats import paired_bootstrap, williams_balanced, williams_square, wilson


def assignments(*, advisers: int = 8, pairs: int = 6, seed: int = 20260927) -> list[dict]:
    if advisers < 2 or pairs < 1:
        raise ValueError("study needs at least two advisers and one matched pair")
    square = williams_square(2)
    if not williams_balanced(square):
        raise AssertionError("shared Williams design is not balanced")
    rng = random.Random(seed)
    rows = []
    for adviser in range(advisers):
        order = square[adviser % len(square)]
        case_order = list(range(1, pairs + 1))
        rng.shuffle(case_order)
        for position, pair in enumerate(case_order, start=1):
            first = order[(position - 1) % len(order)]
            for sequence, arm in enumerate((first, 1 - first), start=1):
                raw = f"{seed}:{adviser + 1}:{pair}:{arm}:{sequence}"
                rows.append({"blind_id": hashlib.sha256(raw.encode()).hexdigest()[:16],
                             "adviser_id": f"A{adviser + 1:02d}", "pair_id": f"P{pair:02d}",
                             "arm": "lavett" if arm else "raw", "block_position": position,
                             "sequence": sequence})
    return rows


def blind_rows(rows: Iterable[Mapping]) -> tuple[list[dict], dict[str, str]]:
    """The assessors' view and the coordinator's key. A schedule's ``blind_id`` is a digest of the public seed,
    adviser, pair, arm and sequence, so anyone can recompute which arm it names: assessors get a fresh random
    ``assessment_id`` instead (``secrets``), and the mapping back to ``blind_id`` goes to the coordinator only.
    Rows are shuffled with an unseeded generator so their order reveals nothing either."""
    import secrets

    safe = ("pair_id", "packet_path", "rubric_path")
    output, key = [], {}
    for row in rows:
        if not row.get("blind_id") or not row.get("pair_id"):
            raise ValueError("each blinded row needs blind_id and pair_id")
        assessment = secrets.token_hex(8)
        key[assessment] = str(row["blind_id"])
        output.append({"assessment_id": assessment, **{k: row[k] for k in safe if k in row}})
    random.SystemRandom().shuffle(output)
    return output, key


def order_balance(rows: Iterable[Mapping]) -> dict:
    """How often each matched pair (and each adviser) was reviewed raw-first: the order the schedule fixed, to
    report beside any effect (a carry-over from the first review can favour either arm)."""
    by_pair: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_adviser: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        if row.get("sequence") != 1:
            continue
        raw_first = row.get("arm") == "raw"
        by_pair[str(row.get("pair_id"))][0 if raw_first else 1] += 1
        by_adviser[str(row.get("adviser_id"))][0 if raw_first else 1] += 1
    pairs = {k: {"raw_first": v[0], "lavett_first": v[1]} for k, v in sorted(by_pair.items())}
    return {"by_pair": pairs,
            "by_adviser": {k: {"raw_first": v[0], "lavett_first": v[1]} for k, v in sorted(by_adviser.items())},
            "balanced_by_pair": all(v["raw_first"] == v["lavett_first"] for v in pairs.values())}


def schedule_sha256(rows: Iterable[Mapping]) -> str:
    fields = ("blind_id", "adviser_id", "pair_id", "arm", "block_position", "sequence")
    projection = [{key: row[key] for key in fields} for row in rows]
    return hashlib.sha256(json.dumps(sorted(projection, key=lambda row: row["blind_id"]),
                                     sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def analyse(rows: Iterable[Mapping], *, seed: int = 20260927,
            schedule: Iterable[Mapping] | None = None, expected_schedule_sha256: str | None = None) -> dict:
    material = [dict(row) for row in rows]
    if not material:
        raise ValueError("study data is empty")
    pinned = False
    if schedule is not None:
        fixed = [dict(row) for row in schedule]
        if (expected_schedule_sha256 is None or schedule_sha256(fixed) != expected_schedule_sha256
                or len(fixed) != len(material) or len({r["blind_id"] for r in fixed}) != len(fixed)):
            raise ValueError("study schedule not pinned or rows missing")
        fields = ("blind_id", "adviser_id", "pair_id", "arm", "block_position", "sequence")
        expected = {r["blind_id"]: tuple(r[k] for k in fields) for r in fixed}
        if {r.get("blind_id"): tuple(r.get(k) for k in fields) for r in material} != expected:
            raise ValueError("results differ from pinned schedule")
        pinned = True
    elif expected_schedule_sha256 is not None:
        raise ValueError("schedule file required for pin")
    pairs: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for row in material:
        key = (str(row.get("adviser_id", "")), str(row.get("pair_id", "")))
        arm = str(row.get("arm", ""))
        if not all(key) or arm not in {"raw", "lavett"} or arm in pairs[key]:
            raise ValueError("rows need one unique raw and lavett arm per adviser/pair")
        for field in ("minutes", "score", "omissions", "overclaims", "miscitations", "fabrications"):
            value = row.get(field)
            is_count = field in ("omissions", "overclaims", "miscitations", "fabrications")
            if (type(value) not in (int, float) or (is_count and type(value) is not int)
                    or value < 0 or value > 1_000_000_000
                    or (not is_count and not math.isfinite(value))):
                raise ValueError(f"invalid {field} in {key}")
        pairs[key][arm] = row
    incomplete = [key for key, arms in pairs.items() if set(arms) != {"raw", "lavett"}]
    if incomplete:
        raise ValueError(f"incomplete matched pairs: {incomplete[:5]}")
    ordered = [pairs[key] for key in sorted(pairs)]
    error_fields = ("omissions", "overclaims", "miscitations", "fabrications")
    errors = {arm: {field: sum(pair[arm][field] for pair in ordered) for field in error_fields}
              for arm in ("raw", "lavett")}
    errors["lavett"]["fabrication_pair_rate_ci95"] = list(wilson(
        sum(pair["lavett"]["fabrications"] > 0 for pair in ordered), len(ordered)))
    grouped: dict[str, list[dict]] = defaultdict(list)
    for (adviser, _), pair in zip(sorted(pairs), ordered):
        grouped[adviser].append(pair)
    # The pre-registered default is eight advisers and six case pairs each.
    # Smaller local fixtures are descriptive only, even if schedule-pinned.
    clustered = pinned and len(grouped) >= 8 and all(len(group) >= 6 for group in grouped.values())
    def cluster_mean(arm: str, field: str) -> list[float]:
        return [sum(pair[arm][field] for pair in group) / len(group)
                for _, group in sorted(grouped.items())]
    def without(pair_id: str, field: str):
        kept = {a: [p for (adv, pid), p in zip(sorted(pairs), ordered) if adv == a and pid != pair_id]
                for a in grouped}
        raw = [sum(p["raw"][field] for p in g) / len(g) for _, g in sorted(kept.items()) if g]
        lav = [sum(p["lavett"][field] for p in g) / len(g) for _, g in sorted(kept.items()) if g]
        return paired_bootstrap(raw, lav, seed=seed) if raw else None

    case_ids = sorted({pid for _, pid in pairs})
    sensitivity = {pid: {"time": without(pid, "minutes"), "score": without(pid, "score")}
                   for pid in case_ids} if clustered else None
    return {
        "kind": "lavett.appeals.adviser_study/1", "matched_pairs": len(ordered),
        # (pre-declared: adviser means after pairing, resampled by adviser; each case left out in turn as a
        # sensitivity check; the order the schedule fixed is reported, never adjusted away)
        "leave_one_case_out": sensitivity,
        "order_balance": order_balance(material),
        "time_delta_lavett_minus_raw": paired_bootstrap(
            cluster_mean("raw", "minutes"), cluster_mean("lavett", "minutes"), seed=seed) if clustered else None,
        "score_delta_lavett_minus_raw": paired_bootstrap(
            cluster_mean("raw", "score"), cluster_mean("lavett", "score"), seed=seed) if clustered else None,
        "schedule_sha256": expected_schedule_sha256 if pinned else None,
        "tier": "pinned-adviser-clustered" if clustered else "exploratory-reduced-data",
        "errors": errors,
        "acceptance": {"zero_lavett_fabrications": errors["lavett"]["fabrications"] == 0,
                       "pass": clustered and errors["lavett"]["fabrications"] == 0 and
                       all(errors["lavett"][field] <= errors["raw"][field] for field in error_fields)},
        "boundary": "Paired study analysis only; no outcome, legal-accuracy, or population claim.",
    }


def render_study(report: Mapping) -> str:
    """Render local analysis with harms and refusal before any benefit."""
    if report.get("kind") != "lavett.appeals.adviser_study/1":
        raise ValueError("analysed adviser-study report required")
    errors = report.get("errors", {})
    if set(errors) != {"raw", "lavett"}:
        raise ValueError("both matched study arms required")
    fields = ("omissions", "overclaims", "miscitations", "fabrications")
    for arm in ("raw", "lavett"):
        if any(type(errors[arm].get(field)) is not int or errors[arm][field] < 0 for field in fields):
            raise ValueError("missing negative-case counts")
    lines = [
        "# Appeals adviser study — local analysis, not a legal outcome claim",
        "",
        "Appeals remains an adviser-review aid. This report does not establish entitlement, "
        "legal accuracy, benefit outcome, or a win rate.",
        "",
        "## Negative cases and errors first", "",
        "| Error | Raw | Lavett |", "| --- | ---: | ---: |",
    ]
    for field in fields:
        lines.append(f"| {field} | {errors['raw'][field]} | {errors['lavett'][field]} |")
    lines.extend(["", f"Matched adviser/case pairs: {report['matched_pairs']}.",
                  "Individual errors need case-level review.", "",
                  "## Time and rubric score (descriptive)", "",
                  f"Time delta (Lavett minus raw): {report['time_delta_lavett_minus_raw']}",
                  f"Rubric-score delta (Lavett minus raw): {report['score_delta_lavett_minus_raw']}",
                  "", "## Order the schedule fixed", ""])
    balance = report.get("order_balance") or {}
    for pair, counts in (balance.get("by_pair") or {}).items():
        lines.append(f"- {pair}: raw first {counts['raw_first']}, Lavett first {counts['lavett_first']}")
    if balance and not balance.get("balanced_by_pair"):
        lines.append("- Not balanced within every pair: read each effect with its order (carry-over can favour either arm).")
    if report.get("leave_one_case_out"):
        lines.extend(["", "Leave-one-case-out sensitivity is in the JSON report."])
    lines.extend(["", "External adviser study, ethics/consent, and blinded adjudication: pending."])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lavett appeals study")
    sub = parser.add_subparsers(dest="command", required=True)
    assign = sub.add_parser("assign")
    assign.add_argument("--advisers", type=int, default=8)
    assign.add_argument("--pairs", type=int, default=6)
    assign.add_argument("--seed", type=int, default=20260927)
    assign.add_argument("--blinded", action="store_true",
                        help="assessors' view with random assessment ids; needs --key-out for the coordinator's key")
    assign.add_argument("--key-out", help="where to write the coordinator's assessment-id key (created, mode 0600)")
    analysis = sub.add_parser("analyse")
    analysis.add_argument("results")
    analysis.add_argument("--seed", type=int, default=20260927)
    analysis.add_argument("--format", choices=("json", "markdown"), default="json")
    analysis.add_argument("--schedule")
    analysis.add_argument("--schedule-sha256")
    args = parser.parse_args(argv)
    if args.command == "assign":
        rows = assignments(advisers=args.advisers, pairs=args.pairs, seed=args.seed)
        if args.blinded:
            if not args.key_out:
                parser.error("--blinded needs --key-out: the key is the only way back to the schedule")
            view, key = blind_rows(rows)
            import os

            fd = os.open(args.key_out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump({"kind": "lavett.appeals.assessment_key/1", "schedule_sha256": schedule_sha256(rows),
                           "assessment_to_blind_id": key}, stream, indent=2)
            print(json.dumps(view, indent=2))
            return 0
        print(json.dumps(rows, indent=2))
        return 0
    def read_rows(path):
        text = Path(path).read_text(encoding="utf-8")
        return json.loads(text) if text.lstrip().startswith("[") else [
            json.loads(line) for line in text.splitlines() if line.strip()]

    rows = read_rows(args.results)
    schedule = read_rows(args.schedule) if args.schedule else None
    report = analyse(rows, seed=args.seed, schedule=schedule,
                     expected_schedule_sha256=args.schedule_sha256)
    print(render_study(report) if args.format == "markdown" else json.dumps(report, indent=2))
    return 0 if report["acceptance"]["pass"] else 4


__all__ = ["analyse", "assignments", "blind_rows", "main", "order_balance", "render_study", "schedule_sha256"]
