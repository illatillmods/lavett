"""Read-only operators over an eligible stored result. Never rerun its command."""
from __future__ import annotations

import csv
import io
import json
import re
from decimal import Decimal, InvalidOperation


def query(memory, handle, *, operation="find", field="", value="", start=0, limit=20):
    record = memory.source(handle, raw=True)
    if not record.get("found") or record.get("text") is None:
        return {"available": False, "reason": record.get("reason", "withdrawn")}
    row = memory.store.resolve(handle)
    if row is None or row["state"] != "live" or memory.store.retracted_ranges(row["id"]):
        return {"available": False, "reason": "requires an intact committed source"}
    if "#" in handle or start < 0 or not 1 <= limit <= 1000:
        raise ValueError("use a whole handle, non-negative offset and limit 1–1000")
    text = record["text"]
    meta = json.loads(row["meta"])
    result = {"available": True, "handle": handle, "sha256": record["sha256"], "operation": operation,
              "representation": record["representation"], "exit": meta.get("exit_code"),
              "exit_basis": meta.get("exit_basis", "unknown"), "completeness": record["completeness"]}
    lines = text.splitlines()
    if operation == "bytes":
        raw = text.encode()
        if start > len(raw) or start < len(raw) and raw[start] & 0xC0 == 0x80:
            raise ValueError("outside source or not a UTF-8 character boundary")
        part = raw[start:start + limit].decode(errors="ignore")
        if not part and start < len(raw):
            raise ValueError("limit cannot fit one UTF-8 character")
        return {**result, "start": start, "end": start + len(part.encode()), "total": len(raw), "text": part}
    if operation in ("max", "min", "count", "rows"):
        if not lines or meta.get("host_truncated") or meta.get("redactions") or meta.get("stripped_lavett_context"):
            raise ValueError("aggregation requires complete, unredacted input")
        if text.lstrip().startswith("["):
            def unique(pairs):
                if len({k for k, _ in pairs}) != len(pairs):
                    raise ValueError("duplicate object key")
                return dict(pairs)
            rows = json.loads(text, parse_float=str, object_pairs_hook=unique)
            if not all(isinstance(item, dict) for item in rows):
                raise ValueError("expected an array of objects")
            schema = sorted(set().union(*(row.keys() for row in rows)))
        else:
            reader = csv.DictReader(io.StringIO(text), strict=True, delimiter="\t" if "\t" in lines[0] else ",")
            schema = reader.fieldnames or []
            try:
                rows = list(reader)
            except csv.Error as exc:
                raise ValueError("invalid CSV") from exc
            if len(set(schema)) != len(schema) or any(None in r or None in r.values() for r in rows):
                raise ValueError("ambiguous columns or incomplete row")
        result["columns"] = schema
        if field and field not in schema:
            raise ValueError("unknown field")
        if operation in ("max", "min"):
            try:
                numbers = [Decimal(str(r[field])) for r in rows]
            except (KeyError, InvalidOperation) as exc:
                raise ValueError("every row must contain a numeric value") from exc
            if not numbers or not all(n.is_finite() for n in numbers):
                raise ValueError("empty or non-finite column")
            target = (max if operation == "max" else min)(numbers)
            result.update(value=str(target), ties="all in source order")
            selected = [i for i, x in enumerate(numbers) if x == target]
        else:
            selected = [i for i, r in enumerate(rows) if not field or field in r and str(r[field]) == value]
        result["count"] = len(selected)
        result["rows"] = [{"index": n, "row": rows[n]} for n in selected[start:start+limit]] if operation != "count" else []
        return result
    if operation == "failures":
        positions = [n for n, line in enumerate(lines) if re.search(
            r"\b(?:FAILED|ERROR|FAIL|Traceback|AssertionError|panic)\b|^E +|^> +|^\S+:\d+:", line)]
        result["failing_tests"] = list(dict.fromkeys(lines[i].split(" - ")[0] for i in positions
                                                   if lines[i].startswith(("FAILED ", "ERROR "))))[:limit]
    elif operation == "diff":
        files = [line for line in lines if line.startswith("diff --git ")]
        positions = [n for n, line in enumerate(lines) if line.startswith(("diff --git ", "@@", "-", "+")) and
                     (not value or value in line)]
        symbols = []
        for line in lines:
            match = re.match(r"[+-]\s*(?:(?:async|export|public|private|static)\s+)*(?:def|class|function|fn|func)\s+([A-Za-z_]\w*)", line)
            if match:
                symbols.append({"kind": "added" if line[0] == "+" else "removed", "name": match[1]})
        result.update(symbols=symbols[:limit], symbols_omitted=max(0,len(symbols)-limit), files=files[:limit], files_omitted=max(0, len(files)-limit),
                      deletions=sum(l.startswith("-") and not l.startswith("---") for l in lines))
    elif operation == "find":
        positions = [n for n, line in enumerate(lines) if value in line]
    else:
        raise ValueError("unknown output operation")
    return {**result, "matches": len(positions),
            "lines": [{"line": n + 1, "text": lines[n]} for n in positions[start:start+limit]]}
