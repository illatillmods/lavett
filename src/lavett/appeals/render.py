"""Markdown and self-contained offline HTML for an Appeals review (no external assets)."""

from __future__ import annotations

import html
from typing import Any

from lavett.appeals.core import BANNER

LABELS = {"safely": "Safely", "acceptable_standard": "Acceptable standard", "repeatedly": "Repeatedly",
          "reasonable_time": "Reasonable time", "majority_days": "Majority of days"}


def markdown(cert: dict[str, Any]) -> str:
    out = [f"# Appeals evidence review — {cert['descriptor_set']}", "", "**DRAFT — NOT SIGNED OFF**", "",
           f"> **{BANNER}**", ">",
           "> Every finding is an exact claimant-side source line; gaps stay visible. Lavett does not choose a "
           "descriptor, calculate points or an award, judge legal sufficiency or predict an outcome.", "",
           "## At a glance", "", "| | |", "|---|---|",
           f"| Activities with potentially relevant evidence | **{len(cert['supported'])}** of {len(cert['activities'])} |",
           f"| Decision/evidence tensions to review | {len(cert['tensions'])} |",
           f"| Evidence gaps | {len(cert['gaps'])} |",
           f"| Claimant-side lines read but not placed | {len(cert['unplaced'])} |",
           f"| Inputs not read | {len(cert['not_read'])} |",
           f"| Independent quote check | {'Pass' if cert['verification']['ok'] else 'FAIL'} "
           f"({cert['verification']['passed']}/{cert['verification']['checked']}) |",
           "| Descriptor, points and award | not assessed — the adviser decides |", ""]
    out += ["## Potentially relevant activity evidence", ""]
    for activity in cert["activities"]:
        if not activity["evidence"]:
            continue
        out.append(f"### Activity {activity['number']} — {activity['name']}")
        for item in activity["evidence"]:
            out.append(f"- “{item['quote']}” — `{item['ref']}`{_where(item)} [QUOTE CHECKED] [NOT ASSESSED]")
        if activity["tension"] == "tension":
            for d in activity["decision"]:
                if d["polarity"] == "tension":
                    out.append(f"- **Tension with the decision:** “{d['quote']}” — `{d['ref']}`")
        elif activity["tension"] == "agreement":
            out.append("- The decision appears to accept a limitation here; check the wording.")
        out.append("- Reliability phrases in these lines (review prompts, not findings):")
        for key, label in LABELS.items():
            hits = activity["reliability"].get(key, [])
            out.append(f"  - {label}: " + ("**mentioned** — " + ", ".join(f"“{h['text']}”" for h in hits) if hits
                                            else "not found (review prompt only; not an absence finding)"))
        out.append("- Descriptor, points and award rate: **adviser review required**")
        out.append("")
    out += ["## Evidence gaps", ""]
    for activity in cert["activities"]:
        if not activity["evidence"]:
            out.append(f"- Activity {activity['number']} — {activity['name']}: no claimant-side line found")
    out += ["", "## Lines read but not placed", ""]
    out += [f"- “{u['quote']}” — `{u['ref']}`" for u in cert["unplaced"]] or ["- none"]
    out += ["", "## Decision text for comparison", ""]
    out += [f"- “{u['quote']}” — `{u['ref']}`" for u in cert["decision_text"]] or ["- none"]
    out += ["", "## Missing roles", "", ", ".join(cert["missing_roles"]) or "None", "",
            "Check speaker and subject for each line. These inputs expose text lines only. Page numbers are unknown.", "",
            "## Inputs not read", ""]
    out += [f"- {n['path']}: {n['reason']}" for n in cert["not_read"]] or ["- none"]
    out += ["", "## Sources", "", "| Source | Role | SHA-256 | Lines |", "|---|---|---|---|"]
    out += [f"| {s['label']} (`{s['path']}`) | {s['role']} | `{s['sha256'][:16]}…` | {s['lines']} |"
            for s in cert["sources"]]
    out += ["", f"Manifest SHA-256 `{cert['manifest_sha256']}` · certificate `{cert['certificate_sha256']}`", "",
            f"**{BANNER}**", ""]
    return "\n".join(out)


def html_page(cert: dict[str, Any]) -> str:
    e = html.escape
    rows = []
    for activity in cert["activities"]:
        items = "".join(f"<li><q>{e(i['quote'])}</q> <code>{e(i['ref'])}</code>{e(_where(i))} <span class=b>quote checked</span> "
                        f"<span class=b>not assessed</span></li>" for i in activity["evidence"])
        tension = "".join(f"<li class=t>Tension: <q>{e(d['quote'])}</q> <code>{e(d['ref'])}</code></li>"
                          for d in activity["decision"] if d["polarity"] == "tension" and activity["evidence"])
        rel = "".join(f"<li>{e(LABELS[k])}: {'mentioned — ' + e(', '.join(h['text'] for h in v)) if v else 'not found'}"
                      f"</li>" for k, v in activity["reliability"].items() if k in LABELS) if activity["evidence"] else ""
        body = (f"<ul>{items}{tension}</ul><details><summary>Reliability phrases (review prompts)</summary><ul>{rel}</ul>"
                f"</details>" if activity["evidence"] else "<p class=gap>No claimant-side line found (gap).</p>")
        rows.append(f"<section><h3>Activity {activity['number']} — {e(activity['name'])}</h3>{body}</section>")
    sources = "".join(f"<tr><td>{e(s['label'])}</td><td>{e(s['role'])}</td><td><code>{e(s['sha256'][:16])}…</code></td>"
                      f"<td>{s['lines']}</td></tr>" for s in cert["sources"])
    def details(title, values):
        items = "".join("<li>" + e(v) + "</li>" for v in values) or "<li>None</li>"
        return f"<section><h2>{e(title)}</h2><ul>{items}</ul></section>"

    appendix = (details("Lines read but not placed", [r["ref"] + " " + r["quote"] for r in cert["unplaced"]])
                + details("Decision text", [r["ref"] + " " + r["quote"] for r in cert["decision_text"]])
                + details("Inputs not read", [r["path"] + " " + r["reason"] for r in cert["not_read"]])
                + details("Missing roles", cert["missing_roles"]))
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Appeals Evidence Review</title><style>
:root{{--bg:#fbfbf9;--ink:#1d1d1b;--muted:#666;--line:#e3e2dd;--warn:#8a4b00;--accent:#2f6f5e}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151514;--ink:#ecebe6;--muted:#a3a29b;--line:#34332f;--warn:#e0a85a;--accent:#7fc4ad}}}}
body{{overflow-wrap:anywhere;font-family:system-ui,sans-serif;max-width:860px;margin:0 auto;padding:16px;background:var(--bg);color:var(--ink);line-height:1.5}}
.banner{{border:2px solid var(--warn);padding:10px 14px;border-radius:8px;font-weight:600}}section{{border-top:1px solid var(--line);padding:8px 0}}
code{{font-size:12px;color:var(--muted)}}.b{{font-size:11px;border:1px solid var(--line);border-radius:6px;padding:0 5px;margin-left:4px}}
.t{{color:var(--warn)}}.gap{{color:var(--muted)}}table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid var(--line);padding:6px;text-align:left}}
</style><h1>Appeals evidence review</h1><p class=banner>{e(BANNER)}</p>
<p>Draft — not signed off. {len(cert['supported'])} of {len(cert['activities'])} activities have potentially relevant
claimant-side evidence; {len(cert['tensions'])} decision/evidence tensions; {len(cert['gaps'])} gaps. Independent quote
check: {'pass' if cert['verification']['ok'] else 'FAIL'}. Descriptor, points and award are not assessed: the adviser decides.</p>
<p>Check speaker and subject for each line. Page numbers are unknown for these text inputs.</p>
{''.join(rows)}{appendix}<h2>Sources</h2><table><tr><th scope="col">Source</th><th scope="col">Role</th><th scope="col">SHA-256</th><th scope="col">Lines</th></tr>{sources}</table>
<p><code>manifest {e(cert['manifest_sha256'])}</code></p><p class=banner>{e(BANNER)}</p></html>
"""


def _where(item) -> str:
    """Page and paragraph where the source text marks them (a line number alone is not a page reference)."""
    page, paragraph = item.get("page"), item.get("paragraph")
    if page is not None:
        return f" (page {page}, paragraph {paragraph})"
    return f" (paragraph {paragraph}; the source text marks no pages)" if paragraph is not None else ""
