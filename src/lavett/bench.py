"""Offline comparison of retrieval methods on synthetic tasks.

Generated families include heldout, long, output and decide. Canonical,
paraphrase and dated comparison families require separate fixture files.
Evidence coverage and estimated context size measure retrieval only.
Downstream answer quality requires a reader.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from lavett.util import estimate_tokens, identity

HELDOUT_SEED = 20261124
REPO = Path(__file__).resolve().parents[2]


@dataclass
class Turn:
    text: str
    role: str = "user"
    ts: float = 0.0
    session: str = "s1"
    kind: str = "prompt"


@dataclass
class Case:
    id: str
    family: str
    query: str
    turns: list[Turn]
    required: list[str] = field(default_factory=list)  # must be present in the context
    answers: list[str] = field(default_factory=list)  # expected answer strings
    stale: list[str] = field(default_factory=list)  # superseded values: present only if marked
    kept: list[str] = field(default_factory=list)  # values still in force: never shown only as replaced
    abstain: bool = False
    short: bool = False
    tags: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- datasets
def _load_conversation(paths: list[str], base: float) -> list[Turn]:
    turns: list[Turn] = []
    for i, rel in enumerate(paths):
        text = (REPO / rel).read_text(encoding="utf-8")
        for j, line in enumerate(text.splitlines()):
            if not line.strip():
                continue
            speaker, sep, body = line.partition(": ")
            # Source speaker labels survive the adapter. Coach/Tutor are instructional counterparts,
            # never the project owner. This evaluation convention is not a statement of their humanity.
            other = sep and speaker.casefold() in {"coach", "tutor", "assistant"}
            turns.append(Turn(text=line, role="assistant" if other else "user", kind="answer" if other else "prompt",
                              ts=base + i * 86400 + j * 60, session=Path(rel).stem))
    return turns


def canonical(paraphrase: str | None = None) -> list[Case]:
    files = ["adversarial_memory", "coding_project", "language_learning_en", "long_conversation", "research_memory"]
    rows: list[dict[str, Any]] = []
    if paraphrase:
        rows = [json.loads(l) for l in (REPO / f"benchmarks/paraphrase/all_{paraphrase}.jsonl").read_text().splitlines()
                if l.strip()]
    else:
        for name in files:
            rows += [json.loads(l) for l in (REPO / f"benchmarks/{name}.jsonl").read_text().splitlines() if l.strip()]
    cases = []
    base = 1_790_000_000.0
    for row in rows:
        required = [c for item in row.get("required_evidence", []) for c in item.get("contains", [])]
        stale = [s for s in row.get("disallowed_evidence", []) if not s.startswith("examples/")]
        cases.append(Case(id=row["case_id"], family=f"paraphrase-{paraphrase}" if paraphrase else "canonical",
                          query=row["query"], turns=_load_conversation(row["conversation_files"], base),
                          required=required, answers=row.get("expected_contains", []), stale=stale))
    return cases


# Fixed fictional labels keep generated comparisons reproducible.
PEOPLE = ["Aino", "Bilal", "Chidi", "Dagny", "Emeka", "Freja", "Goran", "Hana", "Ilse", "Jonas", "Kaito", "Lena"]
TECH = [("Postgres", "SQLite"), ("Redis", "Memcached"), ("Kafka", "RabbitMQ"), ("React", "Svelte"),
        ("Terraform", "Pulumi"), ("GitHub Actions", "GitLab CI"), ("Fly.io", "Render"), ("Rust", "Go"),
        ("gRPC", "REST"), ("Celery", "Dramatiq"), ("Vite", "Webpack"), ("pytest", "unittest")]
SLOTS = [("database", "the database"), ("cache", "the session cache"), ("queue", "the job queue"),
         ("frontend framework", "the dashboard frontend"), ("infrastructure tool", "the infra code"),
         ("CI system", "continuous integration"), ("hosting provider", "hosting"), ("service language", "the new service"),
         ("API style", "the internal API"), ("task runner", "background tasks"), ("bundler", "the build"),
         ("test framework", "the tests")]
CITIES = ["Stockholm", "Lagos", "Osaka", "Lisbon", "Calgary", "Tallinn", "Nairobi", "Hanoi"]
FILLER = ["Lunch is at noon on Fridays.", "The office plants need water.", "Remember the team photo next week.",
          "The coffee machine on floor two is fixed.", "Standup moves to 9:30 during the summer.",
          "Please keep meeting notes short.", "The wifi password is on the whiteboard.",
          "We archived the old design board.", "New laptops arrive in March.", "The parking garage closes at 22:00."]
PARAPHRASE = {"database": "where our data lives", "cache": "the thing that keeps logins warm",
              "queue": "how background jobs get handed off", "frontend framework": "what the dashboard UI is built with",
              "infrastructure tool": "how we describe our servers as code", "CI system": "what runs our checks on push",
              "hosting provider": "where the app is hosted", "service language": "what language the new service is written in",
              "API style": "how services talk to each other internally", "task runner": "what runs our background tasks",
              "bundler": "what packages the frontend build", "test framework": "what we write tests with"}


def heldout(seed: int = HELDOUT_SEED, per_family: int = 8) -> list[Case]:
    rnd = random.Random(seed)
    cases: list[Case] = []
    base = 1_791_000_000.0

    def filler(n: int, start: float, session: str) -> list[Turn]:
        return [Turn(rnd.choice(FILLER), ts=start + k * 37, session=session) for k in range(n)]

    for i in range(per_family):
        slot, area = SLOTS[(i + seed) % len(SLOTS)]
        old, new = TECH[(i * 5 + seed) % len(TECH)]
        person = PEOPLE[(i * 7 + seed) % len(PEOPLE)]
        t0 = base + i * 1000
        # 1. correction after repetition
        turns = [Turn(f"Let's use {old} for {area}.", ts=t0, session="a"),
                 *filler(4, t0 + 10, "a"),
                 Turn(f"Reminder: we use {old} for {area}.", ts=t0 + 400, session="b"),
                 Turn(f"{old} is our {slot} for now.", ts=t0 + 500, session="b"),
                 *filler(4, t0 + 600, "b"),
                 Turn(f"Actually, switch {area} from {old} to {new}.", ts=t0 + 900, session="c")]
        cases.append(Case(f"correction-{i}", "heldout", f"Which {slot} do we use for {area} now?", turns,
                          required=[f"switch {area} from {old} to {new}"], answers=[new], stale=[f"Let's use {old}"],
                          tags=["correction"]))
        # 2. rejected option
        turns = [Turn(f"We evaluated {old} and {new} for {area}.", ts=t0, session="a"), *filler(5, t0 + 5, "a"),
                 Turn(f"Don't use {old} for {area}; it failed the load test.", ts=t0 + 300, session="b"),
                 Turn(f"Go with {new} for {area}.", ts=t0 + 320, session="b")]
        cases.append(Case(f"rejected-{i}", "heldout", f"Which option did we rule out for {area}, and why?", turns,
                          required=[f"Don't use {old} for {area}", "failed the load test"], answers=[old, "load test"],
                          tags=["rejection"]))
        # 3. open question
        turns = [Turn(f"Should we add rate limiting to {area} before launch?", ts=t0, session="a"),
                 *filler(6, t0 + 10, "a"), Turn(f"Use {new} for {area}.", ts=t0 + 500, session="b")]
        cases.append(Case(f"open-{i}", "heldout", "What questions are still open?", turns,
                          required=[f"Should we add rate limiting to {area} before launch?"], answers=["rate limiting"],
                          tags=["open"]))
        # 4. dated decision
        day = 1_790_500_000.0 + i * 86400 * 3
        turns = [Turn(f"Decision: the launch city is {CITIES[i % len(CITIES)]}.", ts=day, session="a"),
                 *[Turn(rnd.choice(FILLER), ts=day + 86400 * (2 + k), session=f"f{k}") for k in range(6)]]
        date = time.strftime("%Y-%m-%d", time.gmtime(day))
        cases.append(Case(f"dated-{i}", "heldout", f"What did we decide on {date}?", turns,
                          required=[f"the launch city is {CITIES[i % len(CITIES)]}"], answers=[CITIES[i % len(CITIES)]],
                          tags=["temporal"]))
        # 5. alias
        code = ["Atlas", "Beacon", "Comet", "Delta", "Ember", "Falcon", "Garnet", "Harbor"][i % 8]
        turns = [Turn(f"The billing service, also known as {code}, owns invoices.", ts=t0, session="a"),
                 *filler(5, t0 + 5, "a"),
                 Turn(f"{code} needs {person} to approve schema changes.", ts=t0 + 600, session="b")]
        cases.append(Case(f"alias-{i}", "heldout", "Who has to approve schema changes in the billing service?", turns,
                          required=[f"{code} needs {person} to approve schema changes"], answers=[person],
                          tags=["alias"]))
        # 6. paraphrased question (no shared content words beyond the slot paraphrase)
        turns = [Turn(f"We picked {new} as our {slot}.", ts=t0, session="a"), *filler(8, t0 + 5, "a")]
        cases.append(Case(f"paraphrase-{i}", "heldout", f"Remind me {PARAPHRASE[slot]}?", turns,
                          required=[f"We picked {new} as our {slot}"], answers=[new], tags=["paraphrase"]))
        # 7. two facts from different sessions
        turns = [Turn(f"{person} owns the {slot} migration.", ts=t0, session="a"), *filler(4, t0 + 5, "a"),
                 Turn(f"The {slot} migration deadline is {CITIES[(i + 3) % len(CITIES)]} day, March {i + 3}.",
                      ts=t0 + 700, session="b"), *filler(4, t0 + 710, "b")]
        cases.append(Case(f"twofact-{i}", "heldout", f"Who owns the {slot} migration and when is its deadline?", turns,
                          required=[f"{person} owns the {slot} migration", f"deadline is"], answers=[person, f"March {i + 3}"],
                          tags=["multi-source"]))
        # 8. unknown: must abstain
        turns = [Turn(f"Use {new} for {area}.", ts=t0, session="a"), *filler(6, t0 + 5, "a")]
        cases.append(Case(f"unknown-{i}", "heldout", f"What is {person}'s favourite board game?", turns, abstain=True,
                          tags=["unknown"]))
        # 9. short everyday prompts: no memory needed
        short = ["thanks!", "ok", "/clear", "sounds good", "lgtm", "yes", "great, thanks", "ok cool"][i % 8]
        turns = [Turn(f"Use {new} for {area}.", ts=t0, session="a"), *filler(3, t0 + 5, "a")]
        cases.append(Case(f"short-{i}", "heldout", short, turns, short=True, tags=["short"]))
    return cases


FRESH_FILE = "benchmarks/fresh/validation_2026_11_24.json"
SUPERSESSION_FILE = "benchmarks/fresh/supersession_2026_11_25.json"
SUPERSESSION2_FILE = "benchmarks/fresh/supersession2_2026_11_25.json"
SUPERSESSION3_FILE = "benchmarks/fresh/supersession3_2026_11_25.json"
SUPERSESSION4_FILE = "benchmarks/fresh/supersession4_2026_11_26.json"
MIXED_FILE = "benchmarks/fresh/mixed_2026_12_08.json"
_FRESH_DISTRACTORS = (
    ("user", "The {area} tests take {n} seconds on CI now."), ("user", "Move the {area} settings into config/{file}.yaml."),
    ("assistant", "I refactored the {area} module and the existing tests still pass."),
    ("user", "Can you rename {file}_helper to {file}_utils in the {area} code?"),
    ("assistant", "I added logging around the {area} retries; nothing else changed."),
    ("user", "{person} will review the {area} pull request on {weekday}."),
    ("user", "Remind me to reply to {person} about the {area} estimate."),
    ("assistant", "The {area} benchmark improved by {n} percent after caching the lookups."),
    ("user", "Lunch with {person} moved to {weekday}."), ("user", "Order more coffee filters for the office."),
    ("user", "The {area} dashboard needs a dark mode toggle."), ("assistant", "Here is a draft of the {area} section."),
    ("user", "We should write down how the {area} job is deployed."), ("user", "Book the meeting room for {weekday} at {n}:00."),
)
_FRESH_AREAS = ("checkout", "search", "billing", "uploads", "profile", "export", "reporting", "login", "mobile app",
                "notifications", "admin panel", "payments", "onboarding", "settings", "invoice")
_FRESH_FILES = ("cache", "retry", "auth", "queue", "parser", "upload", "render", "client", "schema", "audit")


def fresh(size: str = "small", seed: int = HELDOUT_SEED, *, file: str = FRESH_FILE, name: str = "fresh") -> list[Case]:
    """Fresh hand-written scenarios (``benchmarks/fresh``), small as written or embedded in ~1,500 distractor turns.

    Each scenario yields a paraphrased and a direct question (tags ``paraphrase``/``direct`` plus ``dev``/``test``
    and, where the file says so, ``change``/``control``), an unknown that must abstain and short prompts that should
    be left alone. ``file``/``name`` select another family in the same format (the supersession cases).
    """
    data = json.loads((REPO / file).read_text(encoding="utf-8"))
    rnd = random.Random(seed + 11)
    base = 1_792_000_000.0
    by_id = {s["id"]: s for s in data["scenarios"]}

    def turns_for(scenario: dict[str, Any]) -> list[Turn]:
        out = []
        for k, t in enumerate(scenario["turns"]):
            out.append(Turn(t["text"], role=t["role"], ts=base + t["d"] * 86400 + k * 300, session=t["s"],
                            kind="answer" if t["role"] == "assistant" else "prompt"))
        if size == "large":
            span = (max(t["d"] for t in scenario["turns"]) + 2) * 86400
            for k in range(1_500):
                role, template = rnd.choice(_FRESH_DISTRACTORS)
                text = template.format(area=rnd.choice(_FRESH_AREAS), file=rnd.choice(_FRESH_FILES),
                                       person=rnd.choice(PEOPLE), weekday=rnd.choice(list(WEEKDAY_NAMES)),
                                       n=rnd.randint(2, 95))
                out.append(Turn(text, role=role, ts=base - 30 * 86400 + rnd.random() * (span + 30 * 86400),
                                session=f"x{k // 40}", kind="answer" if role == "assistant" else "prompt"))
            out.sort(key=lambda t: t.ts)
        return out

    family = f"{name}-{size}"
    cases: list[Case] = []
    for scenario in data["scenarios"]:
        turns = turns_for(scenario)
        for q in scenario["questions"]:
            cases.append(Case(f"{scenario['id']}-{q['id']}", family, q["query"], turns, required=q["required"],
                              answers=q.get("answers", []), stale=q.get("stale", []), kept=q.get("kept", []),
                              tags=[q["id"], scenario["split"], scenario["domain"]] +
                              ([scenario["type"]] if scenario.get("type") else [])))
    for u in data["unknowns"]:
        cases.append(Case(f"unknown-{u['id']}", family, u["query"], turns_for(by_id[u["scenario"]]), abstain=True,
                          tags=["unknown", by_id[u["scenario"]]["split"]]))
    scenario_ids = list(by_id)
    for k, prompt in enumerate(data["short"]):
        cases.append(Case(f"short-{k}", family, prompt, turns_for(by_id[scenario_ids[k % len(scenario_ids)]]),
                          short=True, tags=["short"]))
    return cases


WEEKDAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")


def long_history(sizes=(2_000, 8_000, 20_000), seed: int = HELDOUT_SEED) -> list[Case]:
    rnd = random.Random(seed + 1)
    cases = []
    for size in sizes:
        turns = []
        t0 = 1_780_000_000.0
        needle_at = size // 3
        for k in range(size):
            a, b = rnd.choice(TECH)
            text = (f"Note {k}: {rnd.choice(PEOPLE)} reviewed {a} versus {b} for {rnd.choice(SLOTS)[1]} and found "
                    f"{rnd.randint(2, 99)} issues.")
            if k == needle_at:
                text = "Decision: the encryption key rotation interval is 41 days, owned by Freja."
            if k == needle_at + size // 3:
                text = "Correction: the encryption key rotation interval is 37 days instead of 41 days."
            turns.append(Turn(text, ts=t0 + k * 30, session=f"s{k // 200}"))
        cases.append(Case(f"long-{size}", "long", "How often do we rotate the encryption key, and who owns it?", turns,
                          required=["37 days instead of 41 days", "owned by Freja"], answers=["37 days", "Freja"],
                          stale=["interval is 41 days, owned"], tags=[f"turns={size}"]))
    return cases


def output_cases() -> list[dict[str, Any]]:
    rnd = random.Random(HELDOUT_SEED + 2)
    out = []
    passing = "".join(f"tests/test_mod{i}.py {'.' * 40} [{i}%]\n" for i in range(80))
    out.append({"id": "pytest-fail", "command": "pytest -q",
                "text": "============================= test session starts ==============================\n" + passing +
                "=================================== FAILURES ===================================\n"
                "____________________________ test_invoice_total ____________________________\n"
                ">       assert total == Decimal('104.50')\nE       AssertionError: assert Decimal('104.05') == Decimal('104.50')\n"
                "tests/test_billing.py:88: AssertionError\n"
                "FAILED tests/test_billing.py::test_invoice_total - AssertionError: assert Decimal('104.05') == Decimal('104.50')\n"
                "======================== 1 failed, 799 passed in 31.07s ========================\n",
                "facts": ["test_invoice_total", "104.05", "104.50", "tests/test_billing.py:88", "1 failed, 799 passed"]})
    log = [f"2026-11-24T10:{m:02d}:{s:02d} INFO worker-{rnd.randint(1, 8)} processed batch {m * 60 + s}"
           for m in range(20) for s in range(0, 60, 2)]
    log.insert(400, "2026-11-24T10:13:21 ERROR worker-3 could not reach db-primary:5432 (connection refused); not retrying")
    log.append("2026-11-24T10:20:00 WARN 1 batch skipped; exit code 2")
    out.append({"id": "service-log", "command": "./run-jobs.sh", "text": "\n".join(log) + "\n",
                "facts": ["db-primary:5432", "connection refused", "not retrying", "exit code 2", "worker-3"]})
    rows = [{"id": i, "user": f"user{i}", "plan": rnd.choice(["free", "pro", "team"]), "mrr": rnd.randint(0, 500)}
            for i in range(600)]
    out.append({"id": "json-api", "command": "curl -s localhost:8000/api/accounts", "text": json.dumps(rows, indent=1),
                "facts": ["600 objects", "mrr", "plan", "user0"]})
    build = [f"src/mod{i}.c:{i * 3}:5: warning: unused variable 'tmp{i}' [-Wunused-variable]" for i in range(120)]
    build.insert(60, "src/net/socket.c:211:17: error: implicit declaration of function 'ssl_free' [-Werror]")
    build.append("make: *** [Makefile:42: all] Error 1")
    out.append({"id": "c-build", "command": "make", "text": "\n".join(build) + "\n",
                "facts": ["src/net/socket.c:211:17", "implicit declaration of function 'ssl_free'", "make: *** [Makefile:42: all] Error 1"]})
    diff = "".join(f"diff --git a/app/v{i}.py b/app/v{i}.py\n--- a/app/v{i}.py\n+++ b/app/v{i}.py\n@@ -10,6 +10,6 @@ def f{i}():\n"
                   + "".join(f"-    limit = {j}\n+    limit = {j * 2}\n" for j in range(50)) for i in range(6))
    out.append({"id": "git-diff", "command": "git diff", "text": diff, "facts": ["app/v5.py: +50 -50", "diff --git a/app/v0.py"]})
    small = "On branch main\nnothing to commit, working tree clean\n"
    out.append({"id": "small-status", "command": "git status", "text": small, "facts": ["nothing to commit"],
                "expect_unchanged": True})
    return out


def decide_cases(seed: int = HELDOUT_SEED, per_family: int = 6) -> list[dict[str, Any]]:
    """Typed questions over small stores: recorded decisions, plain statements, corrections, multi-label,
    negated facts, contested values, scores and unknowns (which must abstain). Generated, frozen by the seed."""
    rnd = random.Random(seed + 3)
    cases = []
    services = ["billing service", "search indexer", "mail relay", "report builder", "auth gateway", "image proxy"]
    platforms = ["Linux", "macOS", "Windows", "FreeBSD", "Android"]
    for i in range(per_family):
        slot, area = SLOTS[(i + seed) % len(SLOTS)]
        old, new = TECH[(i * 5 + seed) % len(TECH)]
        service = services[i % len(services)]
        city, other_city = CITIES[i % len(CITIES)], CITIES[(i + 3) % len(CITIES)]
        a, b, c = rnd.sample(platforms, 3)
        person = PEOPLE[(i * 7 + seed) % len(PEOPLE)]
        notes = [f"Use {new} for {area}.", f"Don't use {old} for {area}; it failed the load test.",
                 f"The {service} runs in {city} and is owned by {person}.",
                 f"The {service} installer targets {a} and {b}; {c} is not supported yet.",
                 f"The {service} retries failed jobs 3 times.",
                 f"Correction: the {service} retries failed jobs 5 times.",
                 f"Priority of the {service} migration is 4 out of 5.",
                 *[rnd.choice(FILLER) for _ in range(4)]]
        questions = [
            {"type": "choice", "question": f"Which {slot} do we use for {area}?", "options": [old, new, "neither"],
             "expect": new, "family": "recorded"},
            {"type": "yesno", "question": f"Should we use {old} for {area}?", "expect": "no", "family": "recorded"},
            {"type": "choice", "question": f"Where does the {service} run?", "options": [city, other_city],
             "expect": city, "family": "statement"},
            {"type": "yesno", "question": f"Does the {service} installer support {c}?", "expect": "no",
             "family": "negated-fact"},
            {"type": "yesno", "question": f"Does the {service} installer support {a}?", "expect": "yes",
             "family": "statement"},
            {"type": "multi", "question": f"Which platforms does the {service} installer target?",
             "options": [a, b, c], "expect": sorted([a, b]), "family": "multi"},
            {"type": "number", "question": f"How many times does the {service} retry failed jobs?", "expect": 5.0,
             "family": "correction"},
            {"type": "score", "question": f"What is the priority of the {service} migration (1-5)?", "expect": 4.0,
             "family": "score"},
            {"type": "yesno", "question": f"Does {person} play the cello?", "expect": None, "family": "unknown"},
            {"type": "choice", "question": f"Which CDN does the {service} use?", "options": ["Fastly", "Cloudflare"],
             "expect": None, "family": "unknown"},
        ]
        cases.append({"id": f"decide-{i}", "notes": notes, "questions": questions})
    return cases


def run_decide_family(arm_names: list[str], workroot: Path) -> dict[str, Any]:
    """Accuracy when answering, coverage, abstention on unknowns, wrong answers and confidence calibration."""
    from lavett.api import Lavett
    from lavett.models import Models

    arms = {"decide-rule": {"decide_model": "off", "semantic": "off", "rerank": "off"},
            "decide-nli": {"decide_model": "auto", "semantic": "off", "rerank": "off"},
            "decide-nli+semantic": {"decide_model": "auto", "semantic": "auto", "rerank": "auto"}}
    report: dict[str, Any] = {}
    for name in [a for a in arm_names if a in arms] or ["decide-rule"]:
        config = dict(arms[name])
        stack = Models(config)
        if config["decide_model"] == "auto" and not stack.available("nli"):
            report[name] = {"unperformed": "the decision model is not installed (`lavett models get nli`)"}
            continue
        # Each case runs in its own temporary home: name the installed models explicitly, or the case would
        # silently fall back to the rule path and still be reported under the model arm's name.
        located = {kind: stack.installed(kind) for kind in ("nli", "embedder", "reranker") if stack.allowed(kind)}
        config["models"] = {kind: str(found.directory) for kind, found in located.items() if found is not None}
        rows = []
        for case in decide_cases():
            root = Path(tempfile.mkdtemp(prefix=f"{case['id']}-", dir=workroot))
            (root / "project").mkdir()
            home = root / "home"
            home.mkdir()
            (home / "config.json").write_text(json.dumps(config))
            with Lavett(root / "project", home=home) as memory:
                for k, note in enumerate(case["notes"]):
                    memory.add(note)
                started = time.perf_counter()
                answers = memory.decide([{k: v for k, v in q.items() if k not in ("expect", "family")}
                                         for q in case["questions"]])
                ms = (time.perf_counter() - started) * 1000 / max(1, len(answers))
            shutil.rmtree(root, ignore_errors=True)
            for question, answer in zip(case["questions"], answers):
                expect, got = question["expect"], answer.get("answer")
                if isinstance(got, list):
                    got = sorted(got) or None
                answered = got is not None
                correct = answered and (abs(float(got) - float(expect)) < 1e-6 if isinstance(expect, float) and
                                        isinstance(got, (int, float)) else got == expect)
                rows.append({"family": question["family"], "answerable": expect is not None, "answered": answered,
                             "correct": bool(correct), "confidence": float(answer.get("confidence") or 0.0),
                             "abstain": answer.get("abstain"), "ms": round(ms, 2),
                             "judged_by": str(answer.get("judged_by") or "")})
        report[name] = summarize_decisions(rows)
    return report


def summarize_decisions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in rows if r["answerable"]]
    unknown = [r for r in rows if not r["answerable"]]
    answered = [r for r in rows if r["answered"]]
    brier = statistics.mean((r["confidence"] - (1.0 if r["correct"] else 0.0)) ** 2 for r in answered) if answered else None
    bins: dict[int, list[dict[str, Any]]] = {}
    for r in answered:
        bins.setdefault(min(9, int(r["confidence"] * 10)), []).append(r)
    ece = sum(len(b) / len(answered) * abs(statistics.mean(x["confidence"] for x in b) -
                                           statistics.mean(1.0 if x["correct"] else 0.0 for x in b))
              for b in bins.values()) if answered else None
    by_family: dict[str, dict[str, Any]] = {}
    for r in rows:
        f = by_family.setdefault(r["family"], {"n": 0, "correct": 0, "answered": 0})
        f["n"] += 1
        f["answered"] += int(r["answered"])
        f["correct"] += int(r["correct"])
    judges: dict[str, int] = {}
    for r in rows:
        key = "model" if r.get("judged_by", "").startswith("onnx:") else (r.get("judged_by") or "none")
        judges[key] = judges.get(key, 0) + 1
    return {"questions": len(rows), "judged_by": judges,
            "accuracy_when_answered": round(sum(r["correct"] for r in answered) / len(answered), 4) if answered else None,
            "coverage_of_answerable": round(sum(r["answered"] for r in answerable) / len(answerable), 4)
            if answerable else None,
            "correct_of_answerable": round(sum(r["correct"] for r in answerable) / len(answerable), 4)
            if answerable else None,
            "abstains_on_unknown": round(sum(not r["answered"] for r in unknown) / len(unknown), 4) if unknown else None,
            "wrong_answers": sum(1 for r in answered if not r["correct"]),
            "brier_answered": round(brier, 4) if brier is not None else None,
            "ece_answered": round(ece, 4) if ece is not None else None,
            "ms_per_question_p50": round(statistics.median(r["ms"] for r in rows), 2) if rows else None,
            "by_family": by_family}


# --------------------------------------------------------------------------- arms
class Arm:
    name = "arm"

    def prepare(self, case: Case, workdir: Path) -> None:
        self.case = case

    def context(self, case: Case) -> str:
        raise NotImplementedError

    def close(self) -> None:
        pass


class FullArm(Arm):
    name = "full"

    def context(self, case: Case) -> str:
        return "" if case.short else "\n".join(t.text for t in case.turns)


class RecentArm(Arm):
    name = "recent-8"

    def context(self, case: Case) -> str:
        return "" if case.short else "\n".join(t.text for t in case.turns[-8:])


class LavettArm(Arm):
    """The rewrite, through its real serving path (store, indexer, the configured models, retrieval, packet).

    ``models`` selects which optional local models the arm may use, exactly as the product configuration does:
    () = none (lexical only), ("embedder",), ("embedder", "reranker"), ("compressor",) ... An arm whose model is
    not installed reports itself unperformed instead of silently running without it.
    """

    def __init__(self, name: str = "lavett", *, mode: str = "prompt", semantic: bool = False, budget: int = 900,
                 effort: str = "auto", models: tuple[str, ...] = (), **build_kwargs):
        self.name = name
        self.mode = mode
        self.semantic = semantic or "embedder" in models
        self.wanted = tuple(models) or (("embedder",) if semantic else ())
        self.budget = budget
        self.effort = effort
        self.build_kwargs = build_kwargs
        self.unperformed = ""

    def config(self) -> dict[str, Any]:
        return {"semantic": "auto" if "embedder" in self.wanted else "off",
                "rerank": "cross-encoder" if "reranker" in self.wanted else ("embedding" if "embedder" in self.wanted
                                                                             else "off"),
                "decide_model": "off",
                "experiments": {"learned_compression": "compressor" in self.wanted}}

    def prepare(self, case: Case, workdir: Path) -> None:
        from lavett.indexer import index_batch
        from lavett.store import Event, Store

        self.store = Store(workdir / f"{self.name}.db")
        with self.store.write():
            staged = []
            for k, turn in enumerate(case.turns):
                event = Event(key=identity(case.id, k), ts=turn.ts, host="bench", role=turn.role, kind=turn.kind,
                              origin="human" if turn.role in ("user", "note") else turn.role, text=turn.text, session=turn.session)
                event_id, new = self.store.insert_event(event)
                staged.append(event_id)
            index_batch(self.store, staged)
            self.store.bump_rev()
        self.attach(self.store)

    def attach(self, store):
        """Use another arm's identical occurrence set, with a fresh query builder and model policy."""
        from lavett import models as models_mod
        from lavett.packet import builder_for

        self.store = store
        config = self.config()
        stack = models_mod.Models(config)
        missing = [kind for kind in self.wanted if not stack.available(kind)]
        if missing:
            self.unperformed = f"not installed: {', '.join(missing)} (`lavett models get {missing[0]}`)"
        if "embedder" in self.wanted and stack.embedder is not None:
            models_mod.embed_pending(self.store, stack.embedder, budget=600)
        if any(stack.get(kind) is None for kind in self.wanted):
            self.unperformed = "required model unavailable or failed to load"
        if "compressor" in self.wanted and stack.available("compressor"):
            from lavett import compress

            compress.fill(self.store, stack, budget=600)
        self.builder = builder_for(self.store, config, models=stack)
        self.retrieval_kwargs = {k: v for k, v in self.build_kwargs.items() if k in ("use_state", "use_entities")}

    def context(self, case: Case) -> str:
        if self.retrieval_kwargs:
            original = self.builder.retriever.search

            def search(text, **kw):
                return original(text, **{**kw, **self.retrieval_kwargs})

            self.builder.retriever.search = search  # type: ignore[method-assign]
        kwargs = {k: v for k, v in self.build_kwargs.items() if k not in ("use_state", "use_entities")}
        packet = self.builder.build(case.query, budget=self.budget, mode=self.mode, effort=self.effort, **kwargs)
        self.packet = packet
        return packet.text

    def close(self) -> None:
        self.store.close()


class TurnArm(Arm):
    def __init__(self, method):
        self.method, self.name = method, method + "-bm25"

    def prepare(self, case, workdir):
        self.rows = [{"text": t.text, "host": "bench", "session": t.session, "role": t.role,
                      "key": identity(case.id, i), "ts": t.ts, "blob": identity(t.text)}
                     for i, t in enumerate(case.turns) if t.role in ("user", "note")]

    def context(self, case):
        from lavett.turns import candidates, render
        ranks, _ = candidates(case.query, self.rows)
        self.packet = render(self.rows, ranks[self.method], 900)
        return self.packet.text


class SearchArm(Arm):
    """BM25 top-k (FTS5 over the same chunks), optionally fused with dense (RRF): no state, no packing."""

    def __init__(self, name: str, *, k: int = 5, dense: bool = False, lexical: bool = True):
        self.name, self.k, self.dense, self.lexical = name, k, dense, lexical

    def prepare(self, case: Case, workdir: Path) -> None:
        self.lavett = LavettArm(self.name + "-store", semantic=self.dense)
        self.lavett.prepare(case, workdir)

    def context(self, case: Case) -> str:
        from lavett.retrieval import fts_expression
        from lavett.text import terms

        if case.short:
            return ""
        conn = self.lavett.store.conn
        ranked: dict[int, float] = {}
        if self.lexical:
            rows = conn.execute("SELECT c.id FROM chunks_fts JOIN chunks c ON c.id=chunks_fts.rowid "
                                "WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts), c.blob, c.ord LIMIT 40",
                                (fts_expression(terms(case.query)),)).fetchall() if terms(case.query) else []
            for rank, (chunk,) in enumerate(rows, 1):
                ranked[chunk] = ranked.get(chunk, 0) + 1 / (60 + rank)
        if self.dense and self.lavett.builder.retriever.embedder is not None:
            from lavett.models import dense_search

            for rank, chunk in enumerate(dense_search(conn, self.lavett.builder.retriever.embedder, case.query), 1):
                ranked[chunk] = ranked.get(chunk, 0) + 1 / (60 + rank)
        top = sorted(ranked, key=lambda c: -ranked[c])[: self.k]
        return "\n".join(conn.execute("SELECT text FROM chunks WHERE id=?", (c,)).fetchone()[0] for c in top)

    def close(self) -> None:
        self.lavett.close()


class GrepArm(Arm):
    """What an agent's keyword search returns: lines containing the query's rarest words (top 10 lines)."""

    name = "grep"

    def context(self, case: Case) -> str:
        from lavett.text import terms

        if case.short:
            return ""
        words = sorted(set(terms(case.query)), key=lambda term: (-len(term), term))[:4]
        scored = []
        for turn in case.turns:
            low = turn.text.lower()
            hits = sum(1 for w in words if w in low)
            if hits:
                scored.append((hits, turn.text))
        scored.sort(key=lambda x: -x[0])
        return "\n".join(t for _, t in scored[:10])


class BaselineArm(Arm):
    """Lavett 0.1 through its own CLI, from an exported tree: ``lavett-0.1`` is the source of the main branch,
    ``lavett-0.1-installed`` the contents of the wheel a machine actually runs (the two are different builds of
    the same version number, so a comparison names which one it measured)."""

    def __init__(self, python: str, src: Path, name: str = "lavett-0.1"):
        self.python, self.src, self.name = python, src, name

    def _run(self, *args: str, cwd: Path) -> subprocess.CompletedProcess:
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(cwd / "home"), "LAVETT_HOME": str(cwd / "lh"),
               "PYTHONPATH": str(self.src), "PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8"}
        return subprocess.run([self.python, "-m", "lavett", *args], capture_output=True, text=True, env=env, cwd=cwd,
                              timeout=600)

    def prepare(self, case: Case, workdir: Path) -> None:
        self.dir = workdir / "baseline"
        self.dir.mkdir(exist_ok=True)
        self.db = self.dir / "old.db"
        files = []
        by_session: dict[str, list[str]] = {}
        for turn in case.turns:
            by_session.setdefault(turn.session, []).append(
                f"[{turn.ts} {turn.role} {turn.kind}] {turn.text}")
        for index, (session, lines) in enumerate(by_session.items()):
            path = self.dir / "conv" / f"{index:04d}-{session}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            files.append(str(path))
        started = time.perf_counter()
        done = self._run("--db", str(self.db), "ingest", str(self.dir / "conv"), "--json", cwd=self.dir)
        self.ingest_seconds = time.perf_counter() - started
        self.ok = done.returncode == 0 and json.loads(done.stdout).get("ok") is True
        if not self.ok:
            raise RuntimeError(f"{self.name} ingest failed with exit {done.returncode}")

    def context(self, case: Case) -> str:
        if case.short or not self.ok:
            return ""
        done = self._run("--db", str(self.db), "context", "--json", case.query, cwd=self.dir)
        if done.returncode:
            raise RuntimeError(f"{self.name} context failed with exit {done.returncode}")
        envelope = json.loads(done.stdout)
        if envelope.get("ok") is not True:
            raise RuntimeError(f"{self.name} unsuccessful context envelope")
        result = envelope["result"]
        if not result.get("empty") and not isinstance(result.get("context"), str):
            raise ValueError(f"{self.name} returned no context field")
        return "" if result.get("empty") else result["context"]


# --------------------------------------------------------------------------- scoring
def _present(needle: str, text: str) -> bool:
    return needle.casefold() in text.casefold()


def stale_leak(case: Case, context: str) -> bool:
    # Preserve the old scorer separately. Do not treat negating a transition as marking one.
    return legacy_stale_leak(case, re.sub(r"\b(?:not|never|isn't|wasn't|hasn't)\s+(?:been\s+)?"
                                          r"(?:replaced|superseded)\b", "still active", context, flags=re.I))


def legacy_stale_leak(case: Case, context: str) -> bool:
    for value in case.stale:
        for line in context.splitlines():
            if _present(value, line) and not re.search(r"\[superseded\]|replaces|replaced|superseded", line, re.I):
                return True
    return False


_FULLY_REPLACED = re.compile(r"(?<!partly )\breplaced\b|\[superseded\]|\bsuperseded\b", re.I)
_MARKED = re.compile(r"\[superseded\]|replaces|replaced|superseded|\blater: lv:|\bpossibly changed by: lv:", re.I)
_LATER = re.compile(r"\blater: lv:")
_UNSURE = re.compile(r"\bpossibly changed by: lv:")
_STRICT = re.compile(r"\[superseded\]|replaces|replaced|superseded", re.I)


def stale_unsure(case: Case, context: str) -> bool:
    """A superseded value on a line marked as possibly changed by a later line, and not as replaced: the change
    was seen and not decided. ``stale_leak`` counts these as stale."""
    return any(_present(value, line) and _UNSURE.search(line) and not _STRICT.search(line) for value in case.stale
               for line in context.splitlines())


def kept_unsure(case: Case, context: str) -> bool:
    """A value still in force shown only on lines marked as possibly changed: not a false replacement, but a
    doubt raised about something that holds."""
    for value in case.kept:
        lines = [line for line in context.splitlines() if _present(value, line)]
        if lines and all(_UNSURE.search(line) and not _FULLY_REPLACED.search(line) for line in lines):
            return True
    return False


def stale_unmarked(case: Case, context: str) -> bool:
    """A superseded value on a line that says nothing about it: neither marked as replaced nor naming the person's
    later line on the same thing ("later: lv:…"). ``stale_leak`` stays the stricter measure (only "replaced"
    counts there); this one says how often the reader is left with nothing to go on."""
    return any(_present(value, line) and not _MARKED.search(line) for value in case.stale
               for line in context.splitlines())


def kept_pointed(case: Case, context: str) -> bool:
    """Check for active values shown only alongside a later statement."""
    for value in case.kept:
        lines = [line for line in context.splitlines() if _present(value, line)]
        if lines and all(_LATER.search(line) and not _FULLY_REPLACED.search(line) for line in lines):
            return True
    return False


def kept_violation(case: Case, context: str) -> bool:
    """A value still in force shown only as replaced (a false supersession). Absence is a recall miss, not this."""
    for value in case.kept:
        lines = [line for line in context.splitlines() if _present(value, line)]
        if lines and all(_FULLY_REPLACED.search(line) for line in lines):
            return True
    return False


def score(case: Case, context: str, ms: float) -> dict[str, Any]:
    row: dict[str, Any] = {"case": case.id, "family": case.family, "tags": case.tags, "tokens": estimate_tokens(context),
                           "ms": round(ms, 2)}
    if case.short:
        row["bypassed"] = context.strip() == ""
        return row
    if case.abstain:
        row["abstained"] = context.strip() == ""
        # Not silent, but saying which asked words were never stored (the answer may never have been recorded).
        row["unknown_named"] = "no stored line has" in context
        return row
    row["required_recall"] = (sum(_present(r, context) for r in case.required) / len(case.required)) if case.required else 1.0
    row["answer_recall"] = (sum(_present(a, context) for a in case.answers) / len(case.answers)) if case.answers else 1.0
    row["stale_leak"] = stale_leak(case, context)
    row["legacy_stale_leak"] = legacy_stale_leak(case, context)
    if case.stale:
        row["stale_unmarked"] = stale_unmarked(case, context)
        row["stale_unsure"] = stale_unsure(case, context)
        # Only the old value reached the reader: none of the lines that state the new one is in the context.
        row["stale_alone"] = any(_present(v, context) for v in case.stale) and row["required_recall"] == 0.0
    if case.kept:
        row["kept_violation"] = kept_violation(case, context)
        row["kept_pointed"] = kept_pointed(case, context)
        row["kept_unsure"] = kept_unsure(case, context)
    row["never_stored_note"] = "no stored line has" in context
    return row


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(key):
        values = [r[key] for r in rows if key in r]
        return round(statistics.mean(values), 4) if values else None

    tokens = [r["tokens"] for r in rows if not r.get("tags") or "short" not in r["tags"]]
    out = {"cases": len(rows), "required_recall": mean("required_recall"), "answer_recall": mean("answer_recall"),
           "stale_leak_rate": mean("stale_leak"), "kept_violation_rate": mean("kept_violation"),
           "stale_unmarked_rate": mean("stale_unmarked"), "stale_alone_rate": mean("stale_alone"),
           "kept_pointed_rate": mean("kept_pointed"), "never_stored_note_rate": mean("never_stored_note"),
           "stale_unsure_rate": mean("stale_unsure"), "kept_unsure_rate": mean("kept_unsure"),
           "abstain_rate": mean("abstained"), "unknown_named_rate": mean("unknown_named"),
           "bypass_rate": mean("bypassed"),
           "tokens_mean": round(statistics.mean(tokens), 1) if tokens else 0, "tokens_total": sum(tokens),
           "ms_p50": round(statistics.median([r["ms"] for r in rows]), 2) if rows else None,
           "ms_p99": round(sorted(r["ms"] for r in rows)[int(0.99 * (len(rows) - 1))], 2) if rows else None,
           "ms_p95": round(sorted(r["ms"] for r in rows)[int(0.95 * (len(rows) - 1))], 2) if rows else None}
    perfect = [r for r in rows if "required_recall" in r]
    if perfect:
        out["perfect_required"] = f"{sum(1 for r in perfect if r['required_recall'] == 1.0)}/{len(perfect)}"
    missing = sorted({r["unperformed"] for r in rows if r.get("unperformed")})
    if missing:
        out["unperformed"] = "; ".join(missing)  # the arm ran without the model it is named for: not a result
    return out


def make_arms(names: list[str], *, baseline_python: str | None, baseline_src: Path | None,
              installed_src: Path | None = None) -> list[Callable[[], Arm]]:
    factories: dict[str, Callable[[], Arm]] = {
        **{method + "-bm25": (lambda m=method: TurnArm(m)) for method in ("turn", "session", "parent")},
        "full": FullArm, "recent-8": RecentArm, "grep": GrepArm,
        "bm25": lambda: SearchArm("bm25"), "dense": lambda: SearchArm("dense", dense=True, lexical=False),
        "hybrid": lambda: SearchArm("hybrid", dense=True),
        "lavett": lambda: LavettArm("lavett"),
        "lavett+semantic": lambda: LavettArm("lavett+semantic", models=("embedder",)),
        "lavett+rerank": lambda: LavettArm("lavett+rerank", models=("embedder", "reranker")),
        "lavett+compression": lambda: LavettArm("lavett+compression", models=("compressor",)),
        "lavett-full-effort": lambda: LavettArm("lavett-full-effort", models=("embedder", "reranker"), effort="full"),
        "lavett-history": lambda: LavettArm("lavett-history", mode="explicit", whole_history=True),
        "lavett-no-state": lambda: LavettArm("lavett-no-state", use_state=False, show_state=False),
        "lavett-no-entities": lambda: LavettArm("lavett-no-entities", use_entities=False),
        "lavett-no-packing": lambda: LavettArm("lavett-no-packing", coverage_packing=False),
        "lavett-cheap": lambda: LavettArm("lavett-cheap", effort="cheap"),
        "lavett-no-bypass": lambda: LavettArm("lavett-no-bypass", mode="explicit"),
        "lavett-budget-400": lambda: LavettArm("lavett-budget-400", budget=400),
    }
    if baseline_python and baseline_src:
        factories["lavett-0.1"] = lambda: BaselineArm(baseline_python, baseline_src)
    if baseline_python and installed_src:
        factories["lavett-0.1-installed"] = lambda: BaselineArm(baseline_python, installed_src, "lavett-0.1-installed")
    unknown = [n for n in names if n not in factories and n not in ("decide-rule", "decide-nli", "decide-nli+semantic")]
    if unknown:
        raise ValueError(f"unknown or unconfigured arms {unknown}")
    return [factories[n] for n in names if n in factories]


def _source_score(case, arm, row):
    """Use delivered occurrences for provenance. A substring by itself never proves attribution."""
    packet = arm.packet
    row["rendered_tokens"] = packet.tokens
    row["source_handles"] = packet.delivered
    row["dependencies_complete"] = all(set(r.get("requires", [])) <= set(packet.delivered) for r in packet.lines)
    if packet.tokens > getattr(arm, "budget", 900) or not row["dependencies_complete"]:
        raise ValueError(f"{arm.name} failed the rendered packet contract")
    if isinstance(arm, TurnArm):
        sources = {r["key"]: r for r in arm.rows}
        selected = [(r["role"], sources[r["key"]]["text"]) for r in packet.lines]
    else:
        selected = []
        for handle in packet.delivered:
            record = arm.store.resolve(handle)
            if record is None or record["state"] != "live" or arm.store.retracted_ranges(record["id"]):
                raise ValueError("unresolvable source")
            selected.append((record["role"], arm.store.event_text(record)))
    row["witness_roles"] = sorted(set(role for role, _ in selected))
    row["terms_with_witness"] = sum(_present(term, packet.text) and any(
        _present(term, source) for _, source in selected) for term in case.required)
    row["required_count"] = len(case.required)


def run_cases(cases: list[Case], arm_factories, workroot: Path) -> dict[str, list[dict[str, Any]]]:
    if not cases or not arm_factories:
        raise ValueError("empty evaluation")
    results: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        # The lexical, dense and state arms share one immutable event history for this case only.
        # Preparation figures separate common indexing, incremental embedding, and cold 0.1 CLI ingestion.
        with tempfile.TemporaryDirectory(prefix="case-", dir=workroot) as path:
            directory = Path(path)
            common = None
            try:
                for factory in arm_factories:
                    arm = factory()
                    workdir = directory / arm.name
                    workdir.mkdir()
                    started = time.perf_counter()
                    if isinstance(arm, SearchArm):
                        arm.lavett = LavettArm(arm.name + "-store", semantic=arm.dense)
                    engine = arm.lavett if isinstance(arm, SearchArm) else arm
                    shared = False
                    if isinstance(engine, LavettArm):
                        if common is None:
                            engine.prepare(case, workdir)
                            common = engine.store
                        else:
                            engine.attach(common)
                            shared = True
                    else:
                        arm.prepare(case, workdir)
                    prepared = time.perf_counter()
                    context = arm.context(case)
                    elapsed = (time.perf_counter() - prepared) * 1000
                    row = score(case, context, elapsed)
                    row["prepare_s"] = round(prepared - started, 4)
                    row["index_shared"] = shared
                    if isinstance(arm, BaselineArm):
                        row["input_contract"] = "0.1 cold CLI session files with explicit timestamp, role and kind"
                    if hasattr(arm, "packet"):
                        _source_score(case, arm, row)
                    if getattr(engine, "unperformed", ""):
                        row["unperformed"] = engine.unperformed
                    results.setdefault(arm.name, []).append(row)
                    if not isinstance(engine, LavettArm):
                        arm.close()
                        shutil.rmtree(workdir)
            finally:
                if common is not None:
                    common.close()
    return results


def run_output_family() -> list[dict[str, Any]]:
    from lavett.output import reduce

    rows = []
    for case in output_cases():
        started = time.perf_counter()
        reduced = reduce(case["text"], command=case["command"], handle="lv:0123456789")
        ms = (time.perf_counter() - started) * 1000
        text = reduced.text if reduced else case["text"]
        kept = [f for f in case["facts"] if f in text]
        rows.append({"case": case["id"], "original_tokens": estimate_tokens(case["text"]), "tokens": estimate_tokens(text),
                     "saving": round(1 - estimate_tokens(text) / max(1, estimate_tokens(case["text"])), 4),
                     "facts_kept": f"{len(kept)}/{len(case['facts'])}", "unchanged": reduced is None,
                     "expected_unchanged": bool(case.get("expect_unchanged")), "ms": round(ms, 2)})
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lavett bench")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--out", required=True)
    run.add_argument("--families",
                     default="canonical,paraphrase,heldout,fresh,supersession,supersession2,supersession3,"
                             "supersession4,mixed,long,output,decide")
    run.add_argument("--arms", default="full,recent-8,grep,bm25,lavett")
    run.add_argument("--baseline-python")
    run.add_argument("--baseline-src")
    run.add_argument("--installed-src", help="the unpacked wheel of the installed 0.1 build (arm lavett-0.1-installed)")
    run.add_argument("--long-sizes", default="2000,8000,20000")
    run.add_argument("--reader", help="optional local reader endpoint for answer quality (unperformed when absent)")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    families = args.families.split(",")
    valid = {"canonical","paraphrase","heldout","fresh","supersession","supersession2","supersession3",
             "supersession4","mixed","long","output","decide"}
    if not set(families) <= valid:
        raise ValueError("unknown or empty family")
    arms = make_arms(args.arms.split(","), baseline_python=args.baseline_python,
                     baseline_src=Path(args.baseline_src) if args.baseline_src else None,
                     installed_src=Path(args.installed_src) if args.installed_src else None)
    report: dict[str, Any] = {"generated": time.time(), "heldout_seed": HELDOUT_SEED, "arms": args.arms.split(","),
                              "families": {}, "python": sys.version.split()[0]}
    workroot = Path(tempfile.mkdtemp(prefix="lavett-bench-"))
    try:
        sets: dict[str, list[Case]] = {}
        if "canonical" in families:
            sets["canonical"] = canonical()
        if "paraphrase" in families:
            sets["paraphrase-v1"] = canonical("v1")
            sets["paraphrase-v2"] = canonical("v2")
        if "heldout" in families:
            sets["heldout"] = heldout()
        if "fresh" in families:
            sets["fresh-small"] = fresh("small")
            sets["fresh-large"] = fresh("large")
        if "supersession" in families:
            sets["supersession-small"] = fresh("small", file=SUPERSESSION_FILE, name="supersession")
            sets["supersession-large"] = fresh("large", file=SUPERSESSION_FILE, name="supersession")
        if "supersession2" in families:
            sets["supersession2-small"] = fresh("small", file=SUPERSESSION2_FILE, name="supersession2")
            sets["supersession2-large"] = fresh("large", file=SUPERSESSION2_FILE, name="supersession2")
        if "supersession3" in families:
            sets["supersession3-small"] = fresh("small", file=SUPERSESSION3_FILE, name="supersession3")
            sets["supersession3-large"] = fresh("large", file=SUPERSESSION3_FILE, name="supersession3")
        if "supersession4" in families:
            sets["supersession4-small"] = fresh("small", file=SUPERSESSION4_FILE, name="supersession4")
            sets["supersession4-large"] = fresh("large", file=SUPERSESSION4_FILE, name="supersession4")
        if "mixed" in families:
            sets["mixed-small"] = fresh("small", file=MIXED_FILE, name="mixed")
            sets["mixed-large"] = fresh("large", file=MIXED_FILE, name="mixed")
        if "long" in families:
            sets["long"] = long_history(tuple(int(x) for x in args.long_sizes.split(",")))
        for name, cases in sets.items():
            results = run_cases(cases, arms, workroot)
            report["families"][name] = {arm: {"summary": summarize(rows), "rows": rows} for arm, rows in results.items()}
            if name == "heldout" or name.startswith(("fresh", "supersession", "mixed")):
                for arm, rows in results.items():
                    by_tag: dict[str, list] = {}
                    for row in rows:
                        for tag in row["tags"]:
                            by_tag.setdefault(tag, []).append(row)
                    report["families"][name][arm]["by_tag"] = {t: summarize(r) for t, r in by_tag.items()}
            (out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True))
        if "output" in families:
            report["families"]["output"] = run_output_family()
        if "decide" in families:
            decide_arms = [a for a in args.arms.split(",") if a.startswith("decide-")] or ["decide-rule", "decide-nli"]
            report["families"]["decide"] = run_decide_family(decide_arms, workroot)
        report["reader"] = {"status": "unperformed", "reason": "no local reader model available to this run"
                            if not args.reader else f"reader {args.reader!r} not invoked by this offline run"}
        (out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    finally:
        shutil.rmtree(workroot, ignore_errors=True)
    # Families of arms carry a "summary" per arm; the decide family is a summary per arm already.
    print(json.dumps({f: {a: v.get("summary", v) if isinstance(v, dict) else v for a, v in arms_.items()}
                      if isinstance(arms_, dict) else arms_ for f, arms_ in report["families"].items()}, indent=1))
    if any(v.get("unperformed") for v in report["families"].get("decide", {}).values()):
        return 4
    return 4 if not report["families"] or any(
        arm["summary"].get("unperformed") for name, family in report["families"].items()
        if name not in ("decide", "output") for arm in family.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
