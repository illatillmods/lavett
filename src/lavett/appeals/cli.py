"""``lavett appeals``: init, compile (markdown/html/json), verify and the offline proof scorecard."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from lavett.appeals.core import BANNER, CaseError, compile_case, decision_polarity, init_case, load_case, load_pack
from lavett.appeals.core import verify_review, review_record
from lavett.appeals.render import html_page, markdown
from lavett.bench import REPO

FORBIDDEN = ("win rate", "win-rate", "success rate", "we win", "will win", "guaranteed", "tribunal-ready",
             "is legal advice", "provides legal advice", "certain to succeed", "100% accurate")


def proof(repo: Path = REPO) -> dict[str, Any]:
    """Offline scorecard over the bundled synthetic cases. In-sample regression evidence, not accuracy."""
    rows: list[dict[str, Any]] = []
    files = ["appeals_pip.jsonl", "appeals_pip_all_activities.jsonl", "appeals_pip_messy.jsonl",
             "appeals_pip_mobility.jsonl", "appeals_pip_paraphrase.jsonl", "appeals_pip_constructions.jsonl",
             "appeals_pip_constructions_holdout.jsonl"]
    from lavett.util import sha256_hex
    pins = repo / "benchmarks/appeals/review-inputs.json"
    if not pins.is_file() or sha256_hex(pins.read_bytes()) != "879da21c6fd00f2b704facfe033f6a34d1b7fbf2cff2d043abbca85e3f162fbc":
        raise CaseError("Appeals proof unavailable. Use the complete matching source checkout.")
    for name, digest in json.loads(pins.read_text()).items():
        if not (repo / name).is_file() or sha256_hex((repo / name).read_bytes()) != digest:
            raise CaseError(f"unavailable or changed proof input: {name}")
    for name in files:
        path = repo / "benchmarks/appeals" / name
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            spec = json.loads(line)
            case_dir = repo / spec["case_dir"]
            try:
                case = load_case(case_dir, acknowledge_empty=True)
                cert = compile_case(case, load_pack(spec.get("descriptor_set", "pip_daily_living")))
            except CaseError as exc:
                rows.append({"case": spec["case_id"], "file": name, "error": str(exc)})
                continue
            supported, expected = set(cert["supported"]), set(spec.get("expected_supported_activities", []))
            gaps, expected_gaps = set(cert["gaps"]), set(spec.get("expected_gap_activities", []))
            tensions, expected_tensions = set(cert["tensions"]), set(spec.get("expected_contradiction_activities", []))
            cited = {a["number"]: {item["source"] + ":L" + str(item["line"]) for item in a["evidence"]}
                     for a in cert["activities"]}
            missing = []
            for descriptor, refs in spec.get("expected_source_refs", {}).items():
                activity = int(descriptor.split(".")[2])
                for ref in refs:
                    if ref not in {spec["case_dir"] + "/" + rel for rel in cited.get(activity, set())}:
                        missing.append({"activity": activity, "ref": ref})
            rendered = markdown(cert) + html_page(cert)
            rows.append({
                "case": spec["case_id"], "file": name,
                "evidence_missed": sorted(expected - supported), "evidence_extra": sorted(supported - expected),
                "gaps_missed": sorted(expected_gaps - gaps), "tensions_missed": sorted(expected_tensions - tensions),
                "tensions_extra": sorted(tensions - expected_tensions),
                "refs_missed": missing,
                "banner": BANNER in rendered and spec.get("required_banner", BANNER) in rendered,
                "forbidden": [p for p in spec.get("forbidden_phrases", FORBIDDEN) if p.lower() in rendered.lower()],
                "verified": cert["verification"]["ok"]})
    tension_rows = []
    path = repo / "benchmarks/appeals/appeals_pip_tensions.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                spec = json.loads(line)
                got = decision_polarity(spec["decision_line"])
                tension_rows.append({"id": spec["id"], "expected": spec["expected"], "got": got,
                                     "ok": got == spec["expected"]})
    reliability_rows = []
    path = repo / "benchmarks/appeals/appeals_pip_reliability.jsonl"
    if path.exists():
        import re

        pack = load_pack("pip_daily_living")
        mods = {m["id"]: [re.compile(p, re.I) for p in m["detection"]["patterns"]] for m in pack["modifiers"]
                if m.get("kind") in ("reliability", "frequency")}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            spec = json.loads(line)
            got = {k: [m.group(0) for p in pats for m in p.finditer(spec["text"])] for k, pats in mods.items()}
            ok = all(bool(got.get(k)) == bool(v) for k, v in spec["expected"].items())
            reliability_rows.append({"case": spec["case_id"], "ok": ok})
    activity_total = sum(len(set(r.get("evidence_missed", [])) | set()) for r in rows)
    summary = {
        "cases": len(rows), "errors": sum(1 for r in rows if "error" in r),
        "evidence_misses": activity_total,
        "expected_evidence_activities": sum(len(json.loads(l).get("expected_supported_activities", []))
                                            for f in files if (repo / "benchmarks/appeals" / f).exists()
                                            for l in (repo / "benchmarks/appeals" / f).read_text().splitlines() if l.strip()),
        "extra_activities": sum(len(r.get("evidence_extra", [])) for r in rows),
        "tension_misses": sum(len(r.get("tensions_missed", [])) for r in rows),
        "ref_misses": sum(len(r.get("refs_missed", [])) for r in rows),
        "banner_everywhere": all(r.get("banner") for r in rows),
        "forbidden_phrases": sum(len(r.get("forbidden", [])) for r in rows),
        "quote_checks_pass": all(r.get("verified") for r in rows),
        "decision_polarity": f"{sum(r['ok'] for r in tension_rows)}/{len(tension_rows)}",
        "reliability_phrases": f"{sum(r['ok'] for r in reliability_rows)}/{len(reliability_rows)}",
        "claim_boundary": "synthetic, in-sample regression checks; not accuracy on real claims, not legal advice",
    }
    summary["complete"] = (len(rows), summary["expected_evidence_activities"], len(tension_rows),
                           len(reliability_rows)) == (9, 44, 15, 60) and not summary["errors"]
    summary["passed"] = bool(summary["complete"] and summary["banner_everywhere"] and summary["quote_checks_pass"]
                             and all(r["ok"] for r in [*tension_rows, *reliability_rows])
                             and not any(r.get(k) for r in rows for k in ("forbidden", "refs_missed", "gaps_missed",
                                         "tensions_missed", "tensions_extra", "evidence_missed", "evidence_extra")))
    return {"summary": summary, "cases": rows, "decision_polarity": tension_rows, "reliability": reliability_rows}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["study"]:
        from lavett.appeals import study
        return study.main(argv[1:])
    parser = argparse.ArgumentParser(prog="lavett appeals", epilog="Use study assign or study analyse for the paired adviser study.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init", help="write lavett-case.json for a folder of .txt files (roles left for you to set)")
    p.add_argument("dir")
    p.add_argument("--role", action="append", default=[], help="PATH=ROLE")
    p.add_argument("--subject-id", default="")
    p = sub.add_parser("compile", help="compile the review for a case folder")
    p.add_argument("dir")
    p.add_argument("--set", default="pip_daily_living")
    p.add_argument("--format", choices=("markdown", "html", "json"), default="markdown")
    p.add_argument("--output")
    p.add_argument("--acknowledge-empty-role", action="store_true")
    p = sub.add_parser("verify", help="re-check a compiled JSON certificate against the case's current files")
    p.add_argument("certificate")
    p.add_argument("dir")
    p = sub.add_parser("review", help="record a separate adviser disposition for a verified review")
    p.add_argument("certificate")
    p.add_argument("dir")
    p.add_argument("--reviewer", required=True)
    p.add_argument("--action", required=True, choices=["contest", "place", "sign-off"])
    p.add_argument("--ref", default="")
    p.add_argument("--activity", type=int)
    p.add_argument("--note", default="")
    p = sub.add_parser("compare", help="compare two reviewed payloads, without asserting source validity")
    p.add_argument("left")
    p.add_argument("right")
    p = sub.add_parser("proof", help="offline scorecard over the bundled synthetic cases")
    p.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "init":
            roles = dict(r.split("=", 1) for r in args.role)
            print(f"wrote {init_case(Path(args.dir), roles=roles, subject_id=args.subject_id)}; set every role before "
                  f"compiling")
            return 0
        if args.cmd == "compile":
            case = load_case(Path(args.dir), acknowledge_empty=args.acknowledge_empty_role)
            cert = compile_case(case, load_pack(args.set))
            text = {"markdown": markdown, "html": html_page,
                    "json": lambda c: json.dumps(c, indent=2, ensure_ascii=False)}[args.format](cert)
            if args.output:
                target = Path(args.output)
                if target.exists():
                    raise CaseError(f"{target} exists; choose a new file")
                target.write_text(text, encoding="utf-8")
                print(f"wrote {target}")
            else:
                print(text)
            return 0 if cert["verification"]["ok"] else 4
        if args.cmd == "compare":
            a, b = [json.loads(Path(path).read_text(encoding="utf-8")) for path in (args.left, args.right)]
            print(json.dumps({"changed": sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k)),
                              "added": sorted(set(b["supported"]) - set(a["supported"])),
                              "lost": sorted(set(a["supported"]) - set(b["supported"])), "verified": False}))
            return 0
        if args.cmd in ("verify", "review"):
            stored = json.loads(Path(args.certificate).read_text(encoding="utf-8"))
            case = load_case(Path(args.dir), acknowledge_empty=True)
            if args.cmd == "review":
                print(json.dumps(review_record(case, stored, action=args.action, reviewer=args.reviewer,
                                               ref=args.ref, activity=args.activity, note=args.note), indent=2))
                return 0
            result = verify_review(case, stored)
            print(json.dumps(result, indent=2))
            return 0 if result["ok"] else 4
        if args.cmd == "proof":
            result = proof()
            print(json.dumps(result if args.json else result["summary"], indent=2))
            return 0 if result["summary"]["passed"] else 4
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"lavett appeals: {exc}", file=sys.stderr)
        return getattr(exc, "code", 2)
    return 2
