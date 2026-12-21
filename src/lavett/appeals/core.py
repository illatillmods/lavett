"""Appeals: an offline evidence-review bundle for an adviser. Not legal advice.

Given a case folder with a ``lavett-case.json`` manifest (roles are declared,
never inferred from file names), the compiler:

* reads the declared ``.txt`` sources exactly (SHA-256, bytes, lines) and lists
  every other input as *not read*;
* refuses a case that names more than one person (NI numbers, labelled claim
  references, declared subjects), and a declared role with no readable lines
  unless the adviser acknowledges it;
* finds claimant-side lines (``claimant``/``supporting``) that may be relevant
  to each activity of the descriptor set (activity words plus limitation
  words from the set's own statutory vocabulary);
* compares each activity with the decision's own lines and flags a *tension*
  where the decision asserts capability or rejects the claimed limitation;
* reports reliability-phrase presence (safely, acceptable standard,
  repeatedly, reasonable time, majority of days) as review prompts;
* lists evidence gaps and claimant lines read but not placed.

An independent check then re-verifies every admitted finding: the cited line
exists in a claimant-side source and the quote is exactly that line. A decision
source can never support the claimant's case. Descriptor choice, points and
award rate are left to the adviser and are never computed in the product.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path, PurePosixPath
from typing import Any

from lavett.util import canonical_json, sha256_hex

BANNER = "For adviser review. Not legal advice. Do not submit without human review."
ROLES = ("decision", "claimant", "supporting")
CLAIMANT_SIDE = ("claimant", "supporting")
NINO = re.compile(r"\b(?!BG|GB|NK|KN|TN|NT|ZZ)[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z]\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b", re.I)
CLAIM_REF = re.compile(r"\bclaim (?:reference|ref\.?|number)[:\s#]*([A-Z0-9][A-Z0-9/-]{4,})", re.I)
SETS = {"pip_daily_living": "uk_pip_daily_living.json", "pip_mobility": "uk_pip_mobility.json"}

CONCESSION = re.compile(r"\b(we accept|we are satisfied|we agree|we acknowledge|accepts? that|accepted that|"
                        r"(?:assessor|we) (?:noted|recorded|found) (?:that )?(?:you|the claimant) (?:cannot|can't|"
                        r"need|needs|is unable|are unable|is not able|are not able))\b", re.I)
DENIAL = re.compile(r"\b(do not accept|don't accept|did not accept|not satisfied|disagree|rejected your|reject your|"
                    r"not the case that|did not find that you need|no evidence that you need|do not agree)\b", re.I)
CAPABILITY = re.compile(r"\b(you can|you could|can (?:prepare|cook|wash|dress|manage|move|walk|stand|eat|plan|"
                        r"communicate|read|engage|make)|(?:are|is|were|was) able to|may be able|might be able|"
                        r"unaided|independently|without (?:help|assistance|support|aids?|prompting|supervision)|"
                        r"no difficulty|no difficulties|awarded (?:0|no|zero) points|not entitled)\b", re.I)
LIMITATION = re.compile(r"\b(cannot|can't|unable|not able|need(?:s)? (?:help|assistance|support|prompting)|"
                        r"requires? (?:help|assistance|support))\b", re.I)


class CaseError(ValueError):
    code = 2


class SubjectConflict(CaseError):
    code = 3


class EmptyRole(CaseError):
    code = 3


@dataclass
class Source:
    path: str
    role: str
    label: str
    text: str
    sha256: str
    size: int
    subject: str = ""

    @property
    def lines(self) -> list[str]:
        return self.text.splitlines()

    def locations(self) -> list[tuple[int | None, int]]:
        """(page, paragraph) of each line: a page only where the text marks page breaks (form feeds, as text
        extraction from a paged document leaves them), else None, never guessed; paragraphs are blank-line
        separated blocks. A line number alone is not a page reference."""
        paged = "\f" in self.text
        out, page, paragraph, blank = [], 1, 1, False
        for raw in self.text.splitlines(keepends=True):
            body = raw.rstrip("\r\n\f")
            if not body.strip():
                blank = True
            elif blank and out:
                paragraph, blank = paragraph + 1, False
            out.append((page if paged else None, paragraph))
            if "\f" in raw:
                page += raw.count("\f")
                blank = True  # (a new page starts a new paragraph at its first line)
        return out


@dataclass
class Case:
    root: Path
    case_id: str
    version: int
    subject_id: str
    sources: list[Source]
    not_read: list[dict[str, str]] = field(default_factory=list)
    manifest_sha256: str = ""

    def ref(self, source: Source, line: int) -> str:
        return f"{self.display_root}/{source.path}:L{line}"

    @property
    def display_root(self) -> str:
        try:
            return self.root.resolve().relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            return self.root.name


def load_pack(name: str = "pip_daily_living") -> dict[str, Any]:
    if name.endswith(".json") and Path(name).exists():
        return json.loads(Path(name).read_text(encoding="utf-8"))
    filename = SETS.get(name)
    if filename is None:
        raise CaseError(f"unknown descriptor set {name!r}; bundled: {', '.join(SETS)}")
    return json.loads(resources.files("lavett").joinpath("packs", filename).read_text(encoding="utf-8"))


def load_case(root: Path, *, acknowledge_empty: bool = False, allow_multiple_subjects: bool = False) -> Case:
    root = Path(root)
    manifest_path = root / "lavett-case.json"
    if not manifest_path.is_file():
        raise CaseError(f"{root} has no lavett-case.json (create one with `lavett appeals init {root}`)")
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw.decode("utf-8"))
    version = int(manifest.get("version", 0))
    if version not in (1, 2):
        raise CaseError(f"unsupported manifest version {version}")
    subject_id = str(manifest.get("subject_id", "")) if version == 2 else ""
    if version == 2 and (not subject_id or subject_id == "unassigned"):
        raise CaseError("manifest version 2 needs a pseudonymous subject_id (e.g. S-0001)")
    seen: set[str] = set()
    physical: set[tuple[int, int]] = set()
    targets: set[Path] = set()
    sources: list[Source] = []
    if not manifest.get("sources"):
        raise CaseError("empty source manifest")
    for entry in manifest.get("sources", []):
        rel = str(entry.get("path", ""))
        role = str(entry.get("role", ""))
        pure = PurePosixPath(rel)
        if not rel or pure.is_absolute() or ".." in pure.parts or "\\" in rel:
            raise CaseError(f"source path {rel!r} must be a relative path inside the case folder")
        if pure.suffix.lower() != ".txt":
            raise CaseError(f"source {rel!r} is not a .txt file (derive text first; originals are listed as not read)")
        if rel in seen:
            raise CaseError(f"source {rel!r} is declared twice")
        seen.add(rel)
        if role == "unassigned":
            raise CaseError(f"source {rel!r} has no role yet; set decision, claimant or supporting")
        if role not in ROLES:
            raise CaseError(f"source {rel!r} has unknown role {role!r}")
        path = (root / rel)
        try:
            resolved = path.resolve(strict=True)
        except FileNotFoundError:
            raise CaseError(f"source {rel!r} is missing") from None
        if not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
            raise CaseError(f"source {rel!r} escapes the case folder or is not a regular file")
        info = resolved.stat()
        coordinate = (info.st_dev, info.st_ino)
        if resolved in targets or (info.st_ino and coordinate in physical):
            raise CaseError(f"source {rel!r} declares the same physical file twice")
        targets.add(resolved)
        physical.add(coordinate)
        data = resolved.read_bytes()
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            raise CaseError(f"source {rel!r} is not UTF-8 text") from None
        sources.append(Source(rel, role, str(entry.get("label", rel)), text, sha256_hex(data), len(data),
                              str(entry.get("subject", ""))))
    declared = {s.path for s in sources}
    not_read = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        if rel == "lavett-case.json" or rel in declared or rel.startswith(".") or rel.endswith(".md"):
            continue
        if path.suffix.lower() == ".txt":
            raise CaseError(f"{rel} is a .txt file the manifest does not declare; declare it or move it out")
        not_read.append({"path": rel, "reason": "not a declared .txt source"})
    for empty in [s for s in sources if not any(l.strip() for l in s.lines)]:
        not_read.append({"path": empty.path, "reason": "no non-empty lines"})
    roles_present = {s.role for s in sources if any(l.strip() for l in s.lines)}
    for role in sorted({s.role for s in sources}):
        if role not in roles_present and not acknowledge_empty:
            raise EmptyRole(f"every {role} source is empty; add text or acknowledge with --acknowledge-empty-role")
    case = Case(root, str(manifest.get("case_id", root.name)), version, subject_id, sources, not_read,
                sha256_hex(raw))
    if not allow_multiple_subjects:
        check_subjects(case)
    return case


def check_subjects(case: Case) -> None:
    found: dict[str, set[str]] = {}
    for source in case.sources:
        for match in NINO.finditer(source.text):
            found.setdefault("NI number", set()).add(re.sub(r"\s", "", match.group(0)).upper())
        for match in CLAIM_REF.finditer(source.text):
            found.setdefault("claim reference", set()).add(match.group(1).upper())
        if source.subject:
            found.setdefault("declared subject", set()).add(source.subject)
    if case.subject_id:
        found.setdefault("declared subject", set()).add(case.subject_id)
    conflicts = {kind: values for kind, values in found.items() if len(values) > 1}
    if conflicts:
        masked = {kind: sorted(v[:2] + "…" + v[-1:] for v in values) for kind, values in conflicts.items()}
        raise SubjectConflict(f"this case appears to concern more than one person ({masked}); split it into one "
                              f"case per person")


# General English limitation constructions ("beyond me", "can no longer", "too weak to"): claimants rarely use the
# statutory words. These widen what is *proposed*; the same exact-line check admits it.
CONSTRUCTIONS = re.compile(
    r"\b(beyond me|can no longer|can(?:not|'t) (?:manage|cope|do|get|face|keep)|unable|can (?:barely|hardly|only just)|"
    r"too (?:weak|unsteady|painful|anxious|tired|exhausted|dizzy|breathless|confused|frail|ill|scared|frightened|"
    r"shaky|slow)|struggle|struggles|struggling|need (?:help|support|someone|my|another)|depend(?:s)? on|rely on|"
    r"relies on|without (?:help|my|someone|support)|have to (?:sit|rest|stop|lie)|not safe|unsafe|is (?:impossible|"
    r"too hard|very hard|difficult)|has to come with me|help me|help with|get to grips|lose track|forget to|can't remember)\b", re.I)
EVERYDAY = {
    "preparing food": {"dinner", "lunch", "breakfast", "supper", "snack", "oven", "microwave", "kettle", "peel", "vegetables"},
    "taking nutrition": {"nourishment", "mouthful", "bites", "fork", "cutlery", "mealtimes", "swallow", "chew", "eat", "eating", "drink", "cutlery"},
    "managing therapy": {"physio", "therapy", "tablets", "pills", "medication", "medicine", "injections", "insulin", "inhaler"},
    "washing and bathing": {"wash", "shower", "bath", "clean", "hair", "hygiene"},
    "managing toilet": {"toilet", "loo", "bladder", "bowel", "incontinence", "pads"},
    "dressing": {"trousers", "coat", "jumper", "dress", "dressed", "dressing", "clothes", "buttons", "zips", "shoes", "socks", "undress"},
    "communicating": {"aloud", "sentence", "speak", "voice", "talk", "conversation", "hearing"},
    "reading": {"leaflet", "printed", "notice", "read", "reading", "form", "forms", "letters", "signs"},
    "engaging": {"people", "crowds", "social", "strangers", "folk", "company"},
    "budgeting": {"money", "bills", "budget", "budgeting", "change", "finances"},
    "planning and following journeys": {"journey", "journeys", "route", "bus", "train", "travel", "lost"},
    "moving around": {"walk", "walking", "metres", "meters", "stand", "standing", "stick", "wheelchair"},
}


def _everyday(group_name: str) -> set[str]:
    name = group_name.lower()
    return set().union(*[words for key, words in EVERYDAY.items() if key in name]) if name else set()


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower()))


def _limitation_words(pack: dict[str, Any]) -> set[str]:
    vocab = pack["vocabularies"]
    markers = vocab.get("limitation_markers", {})
    words = set(markers.get("extra", []))
    for tier in markers.get("include_severity", []):
        words |= set(vocab.get("severity_markers", {}).get(tier, []))
    return words


def decision_polarity(line: str) -> str:
    """'agreement', 'tension' or 'none' for one decision line about an activity."""
    if DENIAL.search(line):
        return "tension"
    if CONCESSION.search(line):
        return "agreement"
    if CAPABILITY.search(line) and not (LIMITATION.search(line) and not re.search(r"\bwithout\b", line, re.I)):
        return "tension"
    if CAPABILITY.search(line) and re.search(r"\bnot (?:the case|true)\b", line, re.I):
        return "tension"
    return "none"


def _supports(line, cues, limitation):
    """Require the limitation and the activity in one clause. A quote alone does not establish support."""
    for clause in re.split(r"[;.!?]|\b(?:but|whereas|although|while)\b|,\s+(?:and\s+)?(?=I |my )", line, flags=re.I):
        words = _words(clause)
        if not words & cues:
            continue
        if re.search(r"\b(?:do not|don't|never|no longer)\s+(?:need|require|struggle)|\bno (?:help|difficulty)", clause, re.I):
            continue
        if re.search(r"^(?:my (?:mother|father|brother|sister|friend) (?:cannot|needs)|they need)", clause.strip(), re.I):
            continue
        if words & limitation or CONSTRUCTIONS.search(clause):
            return True
    return False


def compile_case(case: Case, pack: dict[str, Any]) -> dict[str, Any]:
    limitation = _limitation_words(pack)
    severity = pack["vocabularies"].get("severity_markers", {})
    groups = pack["groups"]
    modifiers = [m for m in pack.get("modifiers", []) if m.get("kind") in ("reliability", "frequency")]
    compiled_mods = [(m, [re.compile(p, re.I if "ignorecase" in m["detection"].get("flags", []) else 0)
                          for p in m["detection"].get("patterns", [])]) for m in modifiers]
    activities: dict[int, dict[str, Any]] = {int(g["number"]): {"number": int(g["number"]), "name": g["name"],
                                                               "evidence": [], "decision": [], "tension": None}
                                             for g in groups}
    placed: set[tuple[str, int]] = set()
    claimant_lines: list[tuple[Source, int, str]] = []
    for source in case.sources:
        places = source.locations()
        for number, line in enumerate(source.lines, 1):
            if not line.strip():
                continue
            words = _words(line)
            for group in groups:
                cues = set(group["cues"]) | _everyday(group["name"])
                if not words & cues:
                    continue
                activity = activities[int(group["number"])]
                if source.role in CLAIMANT_SIDE:
                    if _supports(line, cues, limitation):
                        tiers = sorted(t for t, markers in severity.items() if words & set(markers))
                        activity["evidence"].append({"ref": case.ref(source, number), "source": source.path,
                                                     "subject": source.subject or case.subject_id or None,
                                                     "review_attribution": not bool(source.subject) or source.role == "supporting",
                                                     "paragraph": places[number - 1][1], "page": places[number - 1][0],
                                                     "role": source.role, "line": number, "quote": line,
                                                     "severity_words": tiers})
                        placed.add((source.path, number))
                else:
                    activity["decision"].append({"ref": case.ref(source, number), "quote": line,
                                                 "polarity": decision_polarity(line)})
            if source.role in CLAIMANT_SIDE:
                claimant_lines.append((source, number, line))
    for activity in activities.values():
        polarities = {d["polarity"] for d in activity["decision"]}
        if activity["evidence"] and "tension" in polarities:
            activity["tension"] = "tension"
        elif activity["evidence"] and "agreement" in polarities:
            activity["tension"] = "agreement"
        cited = activity["evidence"]
        activity["reliability"] = {}
        for modifier, patterns in compiled_mods:
            hits = []
            for item in cited:
                for pattern in patterns:
                    for match in pattern.finditer(item["quote"]):
                        hits.append({"text": match.group(0), "ref": item["ref"]})
            activity["reliability"][modifier["id"]] = hits
    unplaced = [{"ref": case.ref(s, n), "quote": l} for s, n, l in claimant_lines if (s.path, n) not in placed]
    certificate = {
        "kind": "lavett.appeals.review/4", "pack_sha256": sha256_hex(canonical_json(pack)), "banner": BANNER, "case_id": case.case_id, "descriptor_set": pack["name"],
        "manifest_sha256": case.manifest_sha256, "subject_id": case.subject_id,
        "sources": [{"path": s.path, "role": s.role, "label": s.label, "sha256": s.sha256, "bytes": s.size,
                     "lines": len(s.lines)} for s in case.sources],
        "activities": [activities[k] for k in sorted(activities)],
        "supported": sorted(k for k, a in activities.items() if a["evidence"]),
        "gaps": sorted(k for k, a in activities.items() if not a["evidence"]),
        "tensions": sorted(k for k, a in activities.items() if a["tension"] == "tension"),
        "unplaced": unplaced, "not_read": case.not_read,
        "missing_roles": sorted({"claimant", "decision"} - {s.role for s in case.sources if s.text.strip()}),
        "decision_text": [{"ref": case.ref(s, n), "quote": line} for s in case.sources if s.role == "decision"
                          for n, line in enumerate(s.lines, 1) if line.strip()],
        "not_assessed": ["descriptor selection", "points", "award rate", "legal sufficiency", "outcome"],
    }
    certificate["verification"] = verify_findings(case, certificate)
    certificate["certificate_sha256"] = sha256_hex(canonical_json({k: v for k, v in certificate.items()
                                                                   if k != "certificate_sha256"}))
    return certificate


def verify_findings(case: Case, certificate: dict[str, Any]) -> dict[str, Any]:
    """Independent re-check: every finding is an exact claimant-side line; no decision line supports a claim."""
    by_path = {s.path: s for s in case.sources}
    problems = []
    checked = 0
    for activity in certificate["activities"]:
        for item in activity["evidence"]:
            checked += 1
            source = by_path.get(item["source"])
            if source is None or source.role not in CLAIMANT_SIDE:
                problems.append(f"{item['ref']}: not a claimant-side source")
                continue
            lines = source.lines
            if (not (1 <= item["line"] <= len(lines)) or lines[item["line"] - 1] != item["quote"]
                    or source.role != item["role"] or item["ref"] != case.ref(source, item["line"])):
                problems.append(f"{item['ref']}: quote does not match the cited line")
    return {"checked": checked, "passed": checked - len(problems), "problems": problems, "ok": not problems}


def verify_review(case, stored, pack=None):
    """Check the supplied bytes' canonical representation, then independently derive the reviewed findings."""
    if not isinstance(stored, dict) or stored.get("kind") != "lavett.appeals.review/4":
        return {"ok": False, "status": "uncheckable"}
    if pack is None:
        if stored.get("descriptor_set") not in SETS:
            return {"ok": False, "status": "uncheckable"}
        pack = load_pack(stored["descriptor_set"])
    fresh = compile_case(case, pack)
    supplied = {key: value for key, value in stored.items() if key != "certificate_sha256"}
    changed = sorted(k for k in set(fresh) | set(stored)
                     if k not in fresh or k not in stored or canonical_json(fresh[k]) != canonical_json(stored[k]))
    valid = sha256_hex(canonical_json(supplied)) == stored.get("certificate_sha256")
    partial = bool(fresh["not_read"] or fresh["missing_roles"] or not fresh["verification"]["checked"])
    status = "mismatched" if changed or not valid or not fresh["verification"]["ok"] else "partial" if partial else "verified"
    return {"ok": status == "verified", "status": status, "changed": changed, "digest_matches_payload": valid,
            "matches_current_files": not changed, "quote_check": fresh["verification"]}


def review_record(case, cert, *, action, reviewer, ref="", activity=None, note=""):
    """Human disposition is a separate, digest-bound annotation. It never rewrites source evidence."""
    checked = verify_review(case, cert)
    if not checked["ok"] or not reviewer.strip():
        raise CaseError("review requires a complete verified certificate and a reviewer")
    if action not in {"contest", "place", "sign-off"}:
        raise CaseError("unknown review action")
    if action != "sign-off":
        source_refs = {case.ref(s,n) for s in case.sources if s.role in CLAIMANT_SIDE
                       for n,line in enumerate(s.lines,1) if line.strip()}
        if ref not in source_refs or activity not in {a["number"] for a in cert["activities"]} or not note.strip():
            raise CaseError("supply a claimant-side reference, activity and review note")
    record = {"review": cert["certificate_sha256"], "action": action, "reviewer": reviewer, "ref": ref,
              "activity": activity, "note": note, "scope": "human review record, no identity authentication"}
    return {**record, "sha256": sha256_hex(canonical_json(record))}


def init_case(root: Path, *, roles: dict[str, str] | None = None, labels: dict[str, str] | None = None,
              subject_id: str = "") -> Path:
    manifest = root / "lavett-case.json"
    if manifest.exists():
        raise CaseError(f"{manifest} already exists; edit it instead")
    roles, labels = roles or {}, labels or {}
    sources = [{"path": p.relative_to(root).as_posix(), "role": roles.get(p.relative_to(root).as_posix(), "unassigned"),
                "label": labels.get(p.relative_to(root).as_posix(), p.stem.replace("_", " "))}
               for p in sorted(root.rglob("*.txt"))]
    body = {"version": 2, "case_id": root.name, "subject_id": subject_id or "unassigned", "sources": sources}
    manifest.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return manifest
