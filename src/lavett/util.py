"""Small shared helpers: locations, identities, atomic files, locks and estimates.

Standard library only. The hook path imports this module on every event, so it
stays cheap to import.
"""

from __future__ import annotations

import contextlib
import errno
import functools
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Iterator

DB_NAME = "lavett.db"
LEGACY_DB_NAME = "memory.sqlite"
QUEUE_DIR = "queue"
SESSIONS_DIR = "sessions"
WORKSPACES_DIR = "workspaces"
IDENTITY_FILE = "workspace.json"


# --------------------------------------------------------------------------- locations
def data_home() -> Path:
    """Where Lavett keeps its local state (the same location the 0.1 builds used)."""
    override = os.environ.get("LAVETT_HOME")
    if override:
        return Path(override).expanduser().absolute()
    return default_home()


def default_home() -> Path:
    """The platform's standard data directory, whatever LAVETT_HOME says (clients that start Lavett with a minimal
    environment, such as Codex's MCP servers, only find a different directory when it is written down)."""
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "Lavett"
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/Lavett"
    return Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "lavett"


def workspace_root(value: str | os.PathLike[str]) -> Path:
    """The nearest Git root (worktrees included) of an existing directory, else the directory.

    Worktrees of one repository stay separate workspaces, exactly as before.
    """
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = path.absolute()
    if path.is_file():
        path = path.parent
    if not path.is_dir():
        raise ValueError(f"workspace must be an existing directory: {value}")
    path = path.resolve()
    for candidate in (path, *path.parents):
        marker = candidate / ".git"
        try:
            if marker.is_symlink():
                continue
            if marker.is_dir():
                if not any(marker.iterdir()) or (marker / "HEAD").is_file():
                    return candidate
            elif marker.is_file():
                text = marker.read_text(encoding="utf-8", errors="strict").strip()
                if text.startswith("gitdir: "):
                    git_dir = Path(text[8:])
                    git_dir = git_dir if git_dir.is_absolute() else candidate / git_dir
                    if git_dir.is_dir() and (git_dir / "HEAD").is_file():
                        return candidate
        except (OSError, UnicodeError):
            continue
    return path


def workspace_key(root: str | os.PathLike[str]) -> str:
    """The workspace directory name: sha256 of the normalized absolute root (0.1-compatible)."""
    return sha256_hex(os.path.normcase(str(Path(root))))


def workspace_dir(root: str | os.PathLike[str], home: Path | None = None) -> Path:
    return (home or data_home()) / WORKSPACES_DIR / workspace_key(root)


# --------------------------------------------------------------------------- identities
def sha256_hex(value: str | bytes) -> str:
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def identity(*parts: Any) -> str:
    """A deterministic identity for a tuple of JSON-able parts."""
    return sha256_hex(canonical_json(list(parts)))


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


_ERASURES = [0]  # how many times this process has emptied its text-derived memos (see ``forget_cached_text``)


def erasures_seen() -> int:
    """A lookup that reads stored text or vectors and then caches what it built takes this number before it reads
    and caches only if it is unchanged afterwards: what was read before an erasure is not cached after it."""
    return _ERASURES[0]


_MISSING = object()
_REQUEST = threading.local()  # .began: the erasure count when this thread's request against stored text began


@contextlib.contextmanager
def request() -> Iterator[None]:
    """One request against stored text (a call of the API). A request may still hold rows it read before
    something was erased, and go on to pass them to other helpers afterwards; so nothing it computes after an
    erasure that happened while it ran is memoized (``memo``), to its end."""
    outermost = getattr(_REQUEST, "began", None) is None
    if outermost:
        _REQUEST.began = _ERASURES[0]
    try:
        yield
    finally:
        if outermost:
            _REQUEST.began = None


def memo(maxsize: int = 16384):
    """A memo for pure functions of source text that an erasure can empty for good.

    ``forget_cached_text`` raises the erasure count before it empties the memos, and a call here stores its result
    and then checks the count it began under: the count when the request it belongs to began (``request``), or
    without one when the call itself began. A call, and a whole request, that was under way while something was
    erased leaves nothing behind, whichever finishes first. (``functools.lru_cache`` keeps whatever returns after
    it was cleared.) A full memo starts over, which costs these functions little."""
    def wrap(fn):
        cache: dict = {}

        @functools.wraps(fn)
        def inner(*args, **kwargs):
            key = (args, tuple(sorted(kwargs.items()))) if kwargs else args
            value = cache.get(key, _MISSING)
            if value is not _MISSING:
                return value
            began = getattr(_REQUEST, "began", None)
            if began is None:
                began = _ERASURES[0]
            value = fn(*args, **kwargs)
            if began != _ERASURES[0]:
                return value  # something was erased meanwhile: computed for this caller, kept nowhere
            if len(cache) >= maxsize:
                cache.clear()
            cache[key] = value
            if began != _ERASURES[0]:
                cache.pop(key, None)
            return value

        inner.cache_clear = cache.clear
        inner.cache_size = cache.__len__
        return inner
    return wrap


def forget_cached_text() -> None:
    """After an erasure: empty every in-process memo that is keyed by, or derived from, source text. The authority
    rules and the text helpers memoize by sentence (``memo``), and a matrix of stored vectors is kept between
    searches. None of them may outlive the text, and none may be refilled by a call that was under way: the count
    is raised first, and such a call stores nothing (``memo``, ``erasures_seen``)."""
    _ERASURES[0] += 1
    for name, module in list(sys.modules.items()):
        if name != "lavett" and not name.startswith("lavett."):
            continue
        for value in list(vars(module).values()):
            clear = getattr(value, "cache_clear", None)
            if callable(clear):
                clear()
        cache = vars(module).get("_CACHE") if name == "lavett.models" else None
        if isinstance(cache, dict):
            for key in [k for k in cache if isinstance(k, tuple) and k and k[0] == "matrix"]:
                del cache[key]
    re.purge()


def now() -> float:
    return time.time()


def iso(ts: float | None, *, date_only: bool = False) -> str:
    if ts is None:
        return ""
    value = time.strftime("%Y-%m-%d" if date_only else "%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))
    return value


def parse_iso(value: str) -> float | None:
    """Seconds since the epoch for ISO-8601-ish strings; None when unparseable."""
    from datetime import datetime, timezone

    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        try:
            parsed = datetime.strptime(text[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


# --------------------------------------------------------------------------- files
def private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def fsync_dir(path: Path) -> None:
    if sys.platform == "win32":
        return
    with contextlib.suppress(OSError):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic_write(path: Path, content: bytes, *, mode: int = 0o600, durable: bool = True) -> None:
    """Replace ``path`` without ever exposing a partial file."""
    private_dir(path.parent)
    fd, name = tempfile.mkstemp(prefix=f".tmp-{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            if durable:
                os.fsync(stream.fileno())
        os.chmod(name, mode)
        os.replace(name, path)
        if durable:
            fsync_dir(path.parent)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path: Path, value: Any, *, durable: bool = True) -> None:
    atomic_write(path, (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"),
                 durable=durable)


# --------------------------------------------------------------------------- locks
BUSY = {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK}


class LockBusy(TimeoutError):
    pass


@contextlib.contextmanager
def file_lock(path: Path, *, timeout: float = 5.0, shared: bool = False) -> Iterator[None]:
    """An advisory inter-process lock that dies with its process."""
    private_dir(path.parent)
    with open(path, "a+b") as stream:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            try:
                _lock(stream, shared=shared)
                break
            except OSError as exc:
                if exc.errno not in BUSY:
                    raise
                if time.monotonic() >= deadline:
                    raise LockBusy(f"busy: {path.name}") from None
                time.sleep(0.02)
        try:
            yield
        finally:
            _unlock(stream)


def try_lock(path: Path):
    """Non-blocking exclusive lock: an open stream holding it, or None when busy."""
    private_dir(path.parent)
    stream = open(path, "a+b")
    try:
        _lock(stream, shared=False)
        return stream
    except OSError as exc:
        stream.close()
        if exc.errno in BUSY:
            return None
        raise


def release_lock(stream) -> None:
    if stream is None:
        return
    with contextlib.suppress(OSError):
        _unlock(stream)
    stream.close()


def _lock(stream, *, shared: bool) -> None:
    if sys.platform == "win32":
        import msvcrt

        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(stream, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)


def _unlock(stream) -> None:
    if sys.platform == "win32":
        import msvcrt

        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(stream, fcntl.LOCK_UN)


# --------------------------------------------------------------------------- estimates
_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]", re.UNICODE)
_CJK_RE = re.compile(r"[぀-ヿ㐀-鿿가-힯]")


def estimate_tokens(text: str) -> int:
    """A tokenizer-free estimate of LLM tokens (labelled an estimate wherever it is shown).

    Words count roughly one token per four letters, digits one per three, each
    punctuation mark one, each CJK character one. This tracks BPE tokenizers
    within about 15% on English prose, code and logs; it is never billing.
    """
    if not text:
        return 0
    total = 0
    for match in _TOKEN_RE.finditer(text):
        piece = match.group(0)
        if piece.isalpha():
            if _CJK_RE.search(piece):
                total += len(piece)
            else:
                total += 1 + (len(piece) - 1) // 4
        elif piece.isdigit():
            total += math.ceil(len(piece) / 3)
        else:
            total += 1
    return total


def clip(text: str, limit: int, marker: str = "…") -> str:
    return text if len(text) <= limit else text[: max(0, limit - len(marker))] + marker


def human_bytes(value: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1024 or unit == "TB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"
