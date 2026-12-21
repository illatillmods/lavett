"""Learned compression (selectable experiment): LLMLingua-2 keep-scores, computed in the background.

The compressor model (``lavett models get compressor``) scores how likely each word of a
passage is to be needed. The background worker stores those scores per chunk (derived
data in the ``keep`` table, deleted with its chunk and rebuilt on demand); a packet then
shortens a long excerpt by dropping its least-needed words, with no model call on the
prompt path. Protected words are never dropped: numbers, dates, identifiers, names,
negations, quoted text and handles.

A shortened excerpt is never presented as a quote: packets show it in ⟨angle brackets⟩,
marked "compressed, not verbatim", with the handle of the exact source. Whether this helps
the total outcome is for the evaluation (``lavett bench run --arms lavett+compression``);
it stays off unless ``experiments.learned_compression`` is set.
"""

from __future__ import annotations

import re
import struct
import time
from typing import Any

from lavett.store import Store

MIN_CHARS = 400  # passages shorter than this are left alone
DEFAULT_RATE = 0.55  # share of words kept
PROTECT = re.compile(r"\d|[_./:#@`\"'“”‘’()\[\]{}<>=+*%$€£]|^lv:")
PROTECT_WORDS = re.compile(r"^(?:not?|never|none|nothing|nobody|neither|nor|without|cannot|can't|don't|doesn't|didn't|"
                           r"won't|isn't|aren't|wasn't|weren't|shouldn't|mustn't|instead|except|only|unless|but)$", re.I)
NAME = re.compile(r"^[A-ZÅÄÖ]")  # case-sensitive on purpose: names and code identifiers keep their capitals


def protected(word: str, first_in_sentence: bool) -> bool:
    """Words never dropped: numbers, code, names, negations and quoted text."""
    bare = word.strip(".,;:!?")
    return bool(PROTECT.search(bare) or PROTECT_WORDS.match(bare) or (NAME.match(bare) and not first_in_sentence))
_PACK = struct.Struct("<IIB")


def _ensure(store: Store) -> None:
    store.conn.execute("CREATE TABLE IF NOT EXISTS keep(chunk INTEGER PRIMARY KEY, model TEXT NOT NULL, "
                       "data BLOB NOT NULL)")


def encode(scores: list[tuple[int, int, float]]) -> bytes:
    return b"".join(_PACK.pack(s, e, max(0, min(255, round(p * 255)))) for s, e, p in scores)


def decode(data: bytes) -> list[tuple[int, int, float]]:
    return [(s, e, p / 255) for s, e, p in _PACK.iter_unpack(data)]


def fill(store: Store, models, *, budget: float = 5.0, batch: int = 8) -> int:
    """Score long passages that have no keep-scores yet for the installed compressor (bounded by ``budget``)."""
    if not models.available("compressor"):
        return 0
    model = models.compressor
    if model is None:
        return 0
    if not store.readonly:
        with store.write():
            _ensure(store)
    started = time.monotonic()
    done = 0
    while time.monotonic() - started < budget:
        rows = store.conn.execute(
            "SELECT c.id, c.text FROM chunks c WHERE length(c.text) >= ? AND c.id NOT IN "
            "(SELECT chunk FROM keep WHERE model=?) AND EXISTS (SELECT 1 FROM events e WHERE e.blob=c.blob AND "
            "e.state='live' AND e.role IN ('user','note','file','assistant')) ORDER BY c.id DESC LIMIT ?",
            (MIN_CHARS, model.name, batch)).fetchall()
        if not rows:
            break
        scored = [(row["id"], encode(model.keep_probabilities(row["text"]))) for row in rows]
        with store.write():
            store.conn.executemany("INSERT OR REPLACE INTO keep(chunk, model, data) VALUES(?,?,?)",
                                   [(chunk, model.name, data) for chunk, data in scored])
        done += len(rows)
    if done:
        with store.write():
            store.metric("compress.ms", round((time.monotonic() - started) * 1000, 2), unit="ms", basis="measured",
                         meta={"chunks": done, "model": model.name})
    return done


def squeeze(text: str, scores: list[tuple[int, int, float]], start: int, end: int, *,
            rate: float = DEFAULT_RATE) -> str | None:
    """The words of ``text[start:end]`` worth keeping, in order; None when nothing would be saved."""
    words = [(s, e, p) for s, e, p in scores if s >= start and e <= end]
    if len(words) < 12:
        return None
    guarded = set()
    for i, (s, e, _) in enumerate(words):
        first = i == 0 or text[words[i - 1][0]:words[i - 1][1]].endswith((".", "!", "?", ":"))
        if protected(text[s:e], first):
            guarded.add(i)
    room = max(len(guarded), int(round(len(words) * rate)))
    ranked = sorted((i for i in range(len(words)) if i not in guarded), key=lambda i: -words[i][2])
    keep = guarded | set(ranked[: max(0, room - len(guarded))])
    if len(keep) >= len(words) * 0.9:
        return None
    return " ".join(text[words[i][0]:words[i][1]] for i in sorted(keep))


class Squeezer:
    """The packet-time half: look up stored keep-scores for an excerpt's chunk (never loads a model)."""

    def __init__(self, store: Store, models, config: dict[str, Any]):
        self.store = store
        self.models = models
        self.rate = float((config.get("experiments") or {}).get("compression_rate", DEFAULT_RATE))
        located = models.installed("compressor") if models is not None else None
        self.model_name = located.name if located is not None else ""

    def __call__(self, shown: str, *, chunk: int | None = None, start: int = 0, end: int = 0,
                 text: str = "") -> str | None:
        if not self.model_name or chunk is None or not text:
            return None
        try:
            row = self.store.conn.execute("SELECT data FROM keep WHERE chunk=? AND model=?",
                                          (chunk, self.model_name)).fetchone()
        except Exception:  # an old store without the table, or a read-only snapshot taken before it existed
            return None
        if row is None:
            return None
        return squeeze(text, decode(row["data"]), start, end, rate=self.rate)
