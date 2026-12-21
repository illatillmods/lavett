"""Shrink large tool output without hiding what matters.

The reduced text is a *selection of exact original lines* plus markers that
name the omitted line ranges; nothing inside a kept line is rewritten, so
numbers, names, dates, negations and error text survive verbatim. Each format
has its own selection:

* test runs (pytest, jest/vitest, go, cargo, unittest): failures with their
  assertion and traceback lines, and the summary line;
* builds and linters: ``file:line: error/warning`` lines (repeats counted),
  ``make: ***`` and the tail;
* git: status/log kept compact, diffs as file headers, hunk headers and the
  first changed lines of each file plus per-file counts;
* JSON: structure, lengths, key types and the first items;
* tables/CSV: header, first and last rows, row count;
* search results (``path:line:``): grouped by file;
* anything else: head, tail, every error-like line with context, runs of
  near-identical lines collapsed with a count.

Output is reduced only when it is large (``min_bytes``) and the saving is real
(``min_saving``); already-small or non-redundant output is returned unchanged.
The full original is kept first, so the recovery handle in the marker always
resolves.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

ERROR_LINE = re.compile(r"(?i)(\berror\b|\berrors\b|\bfail(?:ed|ure|ing)?\b|\bexception\b|traceback|\bfatal\b|"
                        r"\bpanic(?:ked)?\b|assert(?:ion)?(?:error)?\b|\bdenied\b|not found|no such file|"
                        r"segmentation fault|\bcannot\b|\bcan't\b|undefined|unresolved|\bE\s{2,}|^E\s|"
                        r"\bwarning\b|\bdeprecat|exit (?:code|status)|\bkilled\b|timed? ?out|\bFAIL\b)")
SUMMARY_LINE = re.compile(r"(?i)(\b\d+\s+(?:passed|failed|errors?|skipped|warnings?|xfailed|xpassed|deselected|tests?)\b|"
                          r"test result:|^Tests?:|^Test Suites:|^(?:ok|FAIL)\s+\S+\s+[\d.]+s|^=+ .* =+$|"
                          r"\bBUILD (?:SUCCESSFUL|FAILED)\b|\bfinished in\b|\bcompiled\b|\bdone in\b|"
                          r"\b\d+ (?:files? changed|insertions?|deletions?)\b|^Ran \d+ tests?)")
LOCATED = re.compile(r"^(?P<file>[^\s:]+?\.[A-Za-z0-9]{1,8}):(?P<line>\d+)(?::(?P<col>\d+))?:?\s")
GREP_LINE = re.compile(r"^(?P<file>[^\s:]{1,300}\.[A-Za-z0-9]{1,8}|[^\s:]*/[^\s:]+):(?P<line>\d+)[:-]")
DIAGNOSTIC = re.compile(r":\s*(?:fatal\s+)?(?:error|warning|note|info|hint)\b|\b(?:error|warning)\s+[A-Z]+\d+\b", re.I)
PROGRESS = re.compile(r"(\r|\x1b\[[0-9;]*[A-Za-z]|\d{1,3}%\s*[|█▏▎▍▌▋▊▉#=>-]{3,}|[█▏▎▍▌▋▊▉]{5,})")
TEMPLATE_NUM = re.compile(r"0x[0-9a-fA-F]+|\b\d+(?:\.\d+)?\b|[0-9a-f]{7,40}")


@dataclass
class Reduced:
    text: str
    kind: str
    original_bytes: int
    reduced_bytes: int
    original_lines: int
    kept_lines: int
    notes: list[str] = field(default_factory=list)

    @property
    def saving(self) -> float:
        return 1.0 - self.reduced_bytes / self.original_bytes if self.original_bytes else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "original_bytes": self.original_bytes, "reduced_bytes": self.reduced_bytes,
                "original_lines": self.original_lines, "kept_lines": self.kept_lines,
                "saving": round(self.saving, 4), "notes": self.notes}


def detect(text: str, command: str = "") -> str:
    cmd = command.strip()
    head = text[:4000]
    if re.search(r"\b(?:pytest|py\.test)\b", cmd) or re.search(r"=+ test session starts =+|^collected \d+ items", head, re.M):
        return "pytest"
    if re.search(r"\b(?:jest|vitest|mocha)\b", cmd) or re.search(r"^Tests?:\s+\d+", text, re.M) and "Test Suites" in text:
        return "jstest"
    if re.search(r"\bgo test\b", cmd) or re.search(r"^--- (?:FAIL|PASS): ", text, re.M):
        return "gotest"
    if re.search(r"\bcargo (?:test|nextest)\b", cmd) or re.search(r"^test result: ", text, re.M):
        return "cargotest"
    if re.search(r"\bpython3? -m unittest\b", cmd) or re.search(r"^Ran \d+ tests? in ", text, re.M):
        return "unittest"
    if re.match(r"git\s+(?:-C\s+\S+\s+)?diff\b|git\s+show\b", cmd) or text.startswith("diff --git"):
        return "diff"
    if re.match(r"git\s+(?:-C\s+\S+\s+)?log\b", cmd):
        return "gitlog"
    if re.match(r"git\s+(?:-C\s+\S+\s+)?status\b", cmd):
        return "gitstatus"
    stripped = text.lstrip()
    if stripped[:1] in "[{":
        try:
            json.loads(stripped)
            return "json"
        except ValueError:
            pass
    lines = text.splitlines()
    sample = [l for l in lines[:200] if l.strip()]
    # Compiler and linter diagnostics ("src/a.c:12:5: warning: ...") look like search hits; the command and the
    # diagnostic word decide first.
    diagnostics = sum(1 for l in sample if LOCATED.match(l) and DIAGNOSTIC.search(l))
    if re.search(r"\b(?:make|gcc|g\+\+|clang|tsc|eslint|ruff|mypy|cargo build|npm run|yarn|webpack|vite build|cmake|"
                 r"gradle|mvn|dotnet build)\b", cmd) or diagnostics >= 3:
        return "build"
    if sample and sum(1 for l in sample if GREP_LINE.match(l)) >= 0.7 * len(sample) and len(sample) >= 5:
        return "grep"
    if sum(1 for l in sample if LOCATED.match(l)) >= 3:
        return "build"
    if len(sample) >= 6:
        for delim in (",", "\t", "|"):
            counts = [l.count(delim) for l in sample[:50]]
            if counts and min(counts) >= 1 and max(counts) - min(counts) <= 1 and sum(counts) / len(counts) >= 1:
                return "table"
    return "log"


def _template(line: str) -> str:
    return TEMPLATE_NUM.sub("#", line.strip())


def _select(lines: list[str], keep: set[int], *, collapse: bool = True) -> tuple[list[str], int]:
    """Emit kept lines in order with exact omission markers; returns (output lines, kept count)."""
    out: list[str] = []
    kept = 0
    index = 0
    total = len(lines)
    while index < total:
        if index in keep:
            line = lines[index]
            if collapse:
                run = index + 1
                template = _template(line)
                while run < total and run in keep and _template(lines[run]) == template and lines[run].strip():
                    run += 1
                if run - index >= 4:
                    out.append(line)
                    out.append(f"[… {run - index - 1} similar lines L{index + 2}–L{run} …]")
                    kept += 1
                    index = run
                    continue
            out.append(line)
            kept += 1
            index += 1
        else:
            start = index
            while index < total and index not in keep:
                index += 1
            out.append(f"[… {index - start} lines omitted (L{start + 1}–L{index}) …]")
    return out, kept


def _context(keep: set[int], index: int, before: int, after: int, total: int) -> None:
    for i in range(max(0, index - before), min(total, index + after + 1)):
        keep.add(i)


def _generic(lines: list[str], *, head: int = 12, tail: int = 15, budget_lines: int = 160) -> set[int]:
    total = len(lines)
    keep = set(range(min(head, total))) | set(range(max(0, total - tail), total))
    seen_templates: dict[str, int] = {}
    for i, line in enumerate(lines):
        if PROGRESS.search(line) and not ERROR_LINE.search(line):
            continue
        if ERROR_LINE.search(line) or SUMMARY_LINE.search(line):
            template = _template(line)
            seen_templates[template] = seen_templates.get(template, 0) + 1
            if seen_templates[template] <= 3:
                _context(keep, i, 1, 2, total)
    if len(keep) > budget_lines:
        ordered = sorted(keep)
        important = [i for i in ordered if ERROR_LINE.search(lines[i]) or SUMMARY_LINE.search(lines[i])]
        keep = set(ordered[:head]) | set(ordered[-tail:]) | set(important[: budget_lines - head - tail])
    return keep


def _tests(lines: list[str], kind: str) -> set[int]:
    total = len(lines)
    keep: set[int] = set()
    in_block = False
    block_lines = 0
    start_markers = {
        "pytest": re.compile(r"^(?:_{3,} .* _{3,}|={3,} (?:FAILURES|ERRORS|short test summary info) ={3,})"),
        "jstest": re.compile(r"^\s*(?:FAIL\s|●\s)"),
        "gotest": re.compile(r"^(?:--- FAIL:|panic:|FAIL\s)"),
        "cargotest": re.compile(r"^(?:---- .* stdout ----|failures:|thread '.*' panicked)"),
        "unittest": re.compile(r"^(?:={5,}|FAIL:|ERROR:)"),
    }[kind]
    for i, line in enumerate(lines):
        if start_markers.match(line):
            in_block = True
            block_lines = 0
        if in_block:
            keep.add(i)
            block_lines += 1
            if block_lines > 60 and not ERROR_LINE.search(line):
                keep.discard(i)
            if kind == "pytest" and re.match(r"^={3,} .*(?:passed|failed|error).* ={3,}$", line):
                in_block = False
        if SUMMARY_LINE.search(line) or re.search(r"(?i)\b(?:FAILED|ERROR)\b", line):
            keep.add(i)
    keep |= set(range(min(3, total))) | set(range(max(0, total - 6), total))
    return keep


QUOTED = re.compile(r"'[^'\n]{0,200}'|\"[^\"\n]{0,200}\"|‘[^’\n]{0,200}’|“[^”\n]{0,200}”|`[^`\n]{0,200}`")


def diagnostic_class(line: str) -> str:
    """What kind of diagnostic a build/lint line is, without where and about which name: "src/a.c:12:5: warning:
    unused variable 'tmp12' [-Wunused-variable]" and the same warning for 'buf' are one class."""
    body = LOCATED.sub("", line.strip())
    body = QUOTED.sub("'…'", body)
    return re.sub(r"\d+", "#", body)


def _build(lines: list[str], notes: list[str] | None = None) -> set[int]:
    total = len(lines)
    keep = set(range(min(5, total))) | set(range(max(0, total - 10), total))
    counts: dict[str, int] = {}
    for i, line in enumerate(lines):
        if LOCATED.match(line) or ERROR_LINE.search(line) or line.startswith("make: ***"):
            template = diagnostic_class(line)
            counts[template] = counts.get(template, 0) + 1
            if counts[template] <= 2:
                _context(keep, i, 0, 2, total)
    if notes is not None:
        repeated = sorted(((n, t) for t, n in counts.items() if n > 2), reverse=True)[:6]
        if repeated:
            notes.append("repeated diagnostics (first two of each shown): " +
                         "; ".join(f"{n} × {t[:120]}" for n, t in repeated))
    return keep


def _diff(lines: list[str], per_file: int = 40) -> tuple[set[int], list[str]]:
    keep: set[int] = set()
    stats: list[str] = []
    changed_in_file = 0
    current = ""
    added = removed = 0

    def flush():
        if current:
            stats.append(f"{current}: +{added} -{removed}")

    for i, line in enumerate(lines):
        if line.startswith("diff --git"):
            flush()
            current = line.split(" b/", 1)[-1] if " b/" in line else line
            added = removed = 0
            changed_in_file = 0
            keep.add(i)
        elif line.startswith(("index ", "--- ", "+++ ", "new file", "deleted file", "rename ", "similarity ",
                              "Binary files")):
            keep.add(i)
        elif line.startswith("@@"):
            if changed_in_file < per_file:
                keep.add(i)
        elif line.startswith(("+", "-")):
            added += line.startswith("+")
            removed += line.startswith("-")
            changed_in_file += 1
            if changed_in_file <= per_file:
                keep.add(i)
        elif line.startswith(("commit ", "Author:", "Date:")):
            keep.add(i)
    flush()
    return keep, stats


def _json(text: str, *, items: int = 3, depth: int = 3) -> str:
    data = json.loads(text)

    def shape(value: Any, level: int) -> Any:
        if isinstance(value, dict):
            if level >= depth:
                return f"{{… {len(value)} keys}}"
            return {k: shape(v, level + 1) for k, v in list(value.items())[:40]} | (
                {"…": f"{len(value) - 40} more keys"} if len(value) > 40 else {})
        if isinstance(value, list):
            if level >= depth:
                return f"[… {len(value)} items]"
            head = [shape(v, level + 1) for v in value[:items]]
            if len(value) > items:
                head.append(f"… {len(value) - items} more items (total {len(value)})")
            return head
        if isinstance(value, str) and len(value) > 200:
            return value[:200] + f"… (+{len(value) - 200} chars)"
        return value

    summary: list[str] = []
    if isinstance(data, list) and data and all(isinstance(x, dict) for x in data[:50]):
        keys: dict[str, set[str]] = {}
        numeric: dict[str, list[float]] = {}
        for row in data:
            if not isinstance(row, dict):
                continue
            for k, v in row.items():
                keys.setdefault(k, set()).add(type(v).__name__)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    numeric.setdefault(k, []).append(float(v))
        summary.append(f"JSON array of {len(data)} objects; keys: " +
                       ", ".join(f"{k}:{'|'.join(sorted(t))}" for k, t in list(keys.items())[:30]))
        for k, values in list(numeric.items())[:10]:
            summary.append(f"  {k}: min {min(values):g}, max {max(values):g}")
    elif isinstance(data, dict):
        summary.append(f"JSON object with {len(data)} keys: " + ", ".join(list(map(str, data))[:30]))
    body = json.dumps(shape(data, 0), ensure_ascii=False, indent=1)
    return "\n".join(summary + [body])


def _safety_net(lines: list[str], cap: int = 80) -> set[int]:
    """Every reducer keeps error-like and summary lines (one diagnostic class at most three times)."""
    keep: set[int] = set()
    seen: dict[str, int] = {}
    for i, line in enumerate(lines):
        if ERROR_LINE.search(line) or SUMMARY_LINE.search(line):
            template = diagnostic_class(line)
            seen[template] = seen.get(template, 0) + 1
            if seen[template] <= 3:
                keep.add(i)
                if len(keep) >= cap:
                    break
    return keep


def _table(lines: list[str], head: int = 12, tail: int = 4) -> set[int]:
    total = len(lines)
    return set(range(min(head, total))) | set(range(max(0, total - tail), total))


def _grep(lines: list[str], per_file: int = 3, total_cap: int = 60) -> tuple[set[int], dict[str, int]]:
    keep: set[int] = set()
    per: dict[str, int] = {}
    for i, line in enumerate(lines):
        match = GREP_LINE.match(line)
        name = match.group("file") if match else ""
        per[name] = per.get(name, 0) + 1
        if len(keep) < total_cap and per[name] <= per_file:
            keep.add(i)
    return keep, per


def _grep_note(per: dict[str, int]) -> str:
    dirs: dict[str, int] = {}
    for name, count in per.items():
        top = name.split("/", 1)[0] if "/" in name else (name or "?")
        dirs[top] = dirs.get(top, 0) + count
    busiest = ", ".join(f"{k} ({v})" for k, v in sorted(per.items(), key=lambda x: -x[1])[:8])
    return (f"{sum(per.values())} matches in {len(per)} files; by top directory: " +
            ", ".join(f"{k} ({v})" for k, v in sorted(dirs.items(), key=lambda x: -x[1])[:8]) +
            f"; most matches: {busiest}")


def reduce(text: str, *, command: str = "", handle: str = "", exit_code: int | None = None,
           min_bytes: int = 2_000, min_saving: float = 0.30, max_bytes: int = 9_000) -> Reduced | None:
    """A smaller, faithful view of ``text``, or None when reducing would not pay."""
    size = len(text.encode("utf-8"))
    if size < min_bytes or "\x00" in text:
        return None
    kind = detect(text, command)
    lines = text.splitlines()
    notes: list[str] = []
    body: list[str]
    kept = 0
    if kind == "json":
        try:
            rendered = _json(text)
        except (ValueError, RecursionError):
            rendered = ""
        if not rendered:
            kind = "log"
        else:
            body = rendered.splitlines()
            kept = 0
            notes.append("json structure summary; values beyond the first items are in the original")
    if kind != "json":
        if kind in ("pytest", "jstest", "gotest", "cargotest", "unittest"):
            keep = _tests(lines, kind)
        elif kind == "build":
            keep = _build(lines, notes)
        elif kind == "diff":
            keep, stats = _diff(lines)
            if stats:
                notes.append("per-file changes: " + "; ".join(stats[:40]))
        elif kind == "gitlog":
            keep = set(i for i, l in enumerate(lines) if l.startswith(("commit ", "Date:", "    ", "Merge:"))
                       and i < 400) | _generic(lines, head=0, tail=4)
        elif kind == "grep":
            keep, per = _grep(lines)
            notes.append(_grep_note(per))
        elif kind == "table":
            keep = _table(lines)
            notes.append(f"table with {len(lines)} lines")
        else:
            keep = _generic(lines)
        keep |= _safety_net(lines)
        body, kept = _select(lines, keep)
    header: list[str] = []
    if exit_code is not None:
        header.append(f"exit status: {exit_code}")
    marker = (f"[lavett: shortened {kind} output — {len(lines)} lines, {size:,} bytes; every kept line is exact. "
              f"Full original: {handle} (lavett_output \"{handle}\", or `lavett output {handle} --lines A-B`)]"
              if handle else f"[lavett: shortened {kind} output — {len(lines)} lines, {size:,} bytes]")
    if kind == "json":
        marker = marker.replace("every kept line is exact", "derived structure summary")
    note_lines = [f"[lavett note: {n}]" for n in notes]
    reduced = "\n".join(header + body + note_lines + [marker])
    if len(reduced.encode("utf-8")) > max_bytes and kind != "json":
        # A small budget (a host that previews only the first ~2 KB): the first lines, every distinct error or
        # summary line and the last lines, before anything is cut from the middle.
        total = len(lines)
        compact = set(range(min(3, total))) | set(range(max(0, total - 5), total)) | _safety_net(lines, cap=12)
        body, kept = _select(lines, compact)
        reduced = "\n".join(header + body + note_lines[:1] + [marker])
    if len(reduced.encode("utf-8")) > max_bytes:
        # Never cut a rendered line, which could split the handle or a diagnostic.
        if kind == "json":
            return None
        keep = set()
        for i in [*sorted(_safety_net(lines, cap=32)), 0, len(lines) - 1]:
            if i in keep:
                continue
            trial, _ = _select(lines, keep | {i})
            if len("\n".join(header + trial + [marker]).encode()) <= max_bytes:
                keep.add(i)
        if keep:
            body, kept = _select(lines, keep)
        else:
            # One giant line. Offsets refer to the original UTF-8 bytes.
            prefix = lines[0].encode()[:max(0, max_bytes - len(marker.encode()) - 140)].decode(errors="ignore")
            if not prefix or not handle:
                return None
            body, kept = [f"[L1 byte range [0,{len(prefix.encode())})]", prefix], 0
            marker = marker.replace("every kept line is exact", "partial UTF-8 fragment")
        reduced = "\n".join(header + body + [marker])
        if len(reduced.encode()) > max_bytes:
            return None
    reduced_size = len(reduced.encode("utf-8"))
    if reduced_size > size * (1.0 - min_saving):
        return None
    return Reduced(reduced, kind, size, reduced_size, len(lines), kept, notes)


def tool_text(response: Any) -> tuple[str, int | None, str]:
    """(text, exit status, shape) from a host's tool_response (string or object)."""
    if isinstance(response, str):
        return response, None, "string"  # output text is not a trusted status field
    if isinstance(response, dict):
        parts = []
        for key in ("stdout", "output", "aggregated_output", "formatted_output"):
            if isinstance(response.get(key), str) and response[key]:
                parts.append(response[key])
                break
        if isinstance(response.get("stderr"), str) and response["stderr"]:
            parts.append(response["stderr"])
        code = None
        for key in ("exit_code", "exitCode", "returncode", "return_code", "code", "status"):
            value = response.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                code = value
                break
        return "\n".join(parts), code, "object"
    if isinstance(response, list):
        texts = [p.get("text", "") for p in response if isinstance(p, dict) and p.get("type") == "text"]
        return "\n".join(texts), None, "content"
    return "", None, "unknown"


def replace_in_response(response: Any, reduce_fn) -> Any:
    """The same response shape with its text fields reduced; None when nothing changed."""
    if isinstance(response, str):
        new = reduce_fn(response, "output")
        return None if new is None else new
    if isinstance(response, dict):
        out = dict(response)
        changed = False
        for key in ("stdout", "output", "aggregated_output", "formatted_output", "stderr"):
            value = response.get(key)
            if isinstance(value, str) and value:
                new = reduce_fn(value, key)
                if new is not None:
                    out[key] = new
                    changed = True
        return out if changed else None
    return None
