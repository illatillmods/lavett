"""An independent, deterministic verifier for quotes and citations.

``verify_quote`` checks that a quote is an exact substring of a stored source
(optionally inside the cited line range). Canonically equal Unicode (NFC) also
counts; whitespace-only differences are reported as a near match, not a pass.
``check_answer`` finds every ``lv:`` handle in a piece of text, pairs it with
the quote in front of it and verifies each pair. A verified quote proves where
words came from; it does not prove they are true, relevant or current.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from lavett.store import Store, parse_lines

HANDLE = re.compile(r"lv:[0-9a-f]{6,64}(?:#[a-zA-Z0-9_-]+)?(?![a-zA-Z0-9#])")
QUOTE = re.compile(r"[“\"]([^”\"]{3,2000})[”\"]")
NOTE = "A verified quote proves provenance only; it is not evidence that the statement is true or still current."


def verify_quote(store: Store, handle: str, quote: str) -> dict[str, Any]:
    """'verified' has one narrow meaning, a visible matching quotation at a valid address."""
    from lavett.indexer import current_withheld
    from lavett.state import authority_for
    from lavett.store import StoreError

    result = {"handle": handle, "verified": False, "identity_resolved": False, "valid_address": False,
              "visible": False, "match": None, "actor": None, "qualifiers_complete": None, "current": None,
              "proposition_supported": None, "note": NOTE}
    try:
        row = store.resolve(handle)
        start, end = parse_lines(handle)
    except (ValueError, StoreError) as exc:
        return {**result, "reason": str(exc)}
    if row is None:
        return {**result, "reason": "unknown handle"}
    result["identity_resolved"] = True
    if row["state"] != "live":
        return {**result, "reason": f"source is {row['state']}"}
    text = store.event_text(row) or ""
    lines = text.splitlines(keepends=True)
    first, last = start or 1, end or len(lines)
    if not 1 <= first <= last <= len(lines):
        return {**result, "reason": "invalid line address"}
    actor = authority_for(row["role"], row["kind"], row["origin"])
    result.update(valid_address=True, sha256=row["blob"], lines=[first, last], actor=actor,
                  user_authority=actor in ("user", "user-reply"))
    lo = sum(map(len, lines[:first - 1]))
    hi = lo + sum(map(len, lines[first - 1:last]))
    regions = []
    pos = lo
    for a, b in store.retracted_ranges(row["id"]):
        if b <= lo or a >= hi:
            continue
        if a > pos:
            regions.append((pos, text[pos:a]))
        pos = max(pos, b)
    if pos < hi:
        regions.append((pos, text[pos:hi]))
    result["visible"] = bool(regions)
    if not regions:
        return {**result, "reason": "cited lines withdrawn"}
    if not quote.strip():
        return {**result, "reason": "address only, no quote"}
    nfc = lambda s: unicodedata.normalize("NFC", s)
    for transform, name in ((str, "exact"), (nfc, "canonical-unicode")):
        for pos, part in regions:
            body, needle = transform(part), transform(quote)
            at = body.find(needle)
            if at < 0:
                continue
            line = len(text[:pos].splitlines()) + 1 + body[:at].count("\n")
            result.update(verified=True, match=name, line=line,
                          occurrences=sum(transform(section).count(needle) for _, section in regions))
            whole = transform("".join(lines[line - 1:line + quote.count("\n")]).strip()) == needle.strip()
            result["whole_line"] = whole
            result["qualifiers_complete"] = None  # cross-line conditions are not proven by a line match
            if not whole:
                result["warning"] = "partial quotation, check surrounding qualifiers and negation"
            status = [r[0] for r in store.conn.execute(
                "SELECT status FROM items WHERE event=? AND line BETWEEN ? AND ?",
                (row["id"], line, line + quote.count("\n")))]
            if status and not current_withheld(store):
                if any(v in ("superseded", "rejected", "historical", "scheduled", "conditional") for v in status):
                    result["current"] = False
                elif whole and result["user_authority"] and set(status) <= {"current", "accepted"}:
                    result["standing"] = "active item, applicability must be checked"
            return result
    squash = lambda s: " ".join(nfc(s).split())
    near = any(squash(quote) in squash(body) for _, body in regions)
    return {**result, "near": near, "reason": "whitespace differs" if near else "no visible match at this address"}


def check_answer(store: Store, answer: str) -> dict[str, Any]:
    """Verify every (quote, handle) pair in ``answer``; list sentences with no citation."""
    checks: list[dict[str, Any]] = []
    previous = 0
    for match in HANDLE.finditer(answer):
        handle = match.group(0)
        before = answer[max(previous, match.start() - 2200):match.start()]
        previous = match.end()
        quotes = list(QUOTE.finditer(before))
        quote = quotes[-1][1] if quotes and not before[quotes[-1].end():].strip(" \t([,") else ""
        result = verify_quote(store, handle, quote)
        result["quote"] = quote[:300]
        superseded = _superseded(store, handle) if result["verified"] else ""
        if superseded:
            result["warning"] = superseded
        checks.append(result)
    uncited = []
    for sentence in re.split(r"(?<=[.!?])\s+", answer):
        if len(sentence.split()) >= 6 and not HANDLE.search(sentence) and not sentence.strip().startswith(("#", "-", ">")):
            uncited.append(sentence.strip()[:200])
    verified = sum(1 for c in checks if c.get("verified"))
    return {"citations": len(checks), "verified": verified, "failed": len(checks) - verified, "checks": checks,
            "uncited_sentences": uncited[:30], "note": NOTE}


def _superseded(store: Store, handle: str) -> str:
    row = store.resolve(handle)
    if row is None:
        return ""
    start, _ = parse_lines(handle)
    params: list[Any] = [row["id"]]
    sql = "SELECT i.text, i.status, i.superseded_by FROM items i WHERE i.event=? AND i.status IN ('superseded','rejected')"
    if start:
        sql += " AND i.line=?"
        params.append(start)
    found = store.conn.execute(sql, params).fetchone()
    if found is None:
        return ""
    successor = store.conn.execute("SELECT i.text, e.key, i.line FROM items i JOIN events e ON e.id=i.event WHERE i.id=?",
                                   (found["superseded_by"],)).fetchone()
    if successor is None:
        return "cites an item that was later superseded"
    from lavett.store import handle_for

    return f"cites a superseded item, see {handle_for(successor['key'], successor['line'])}"
