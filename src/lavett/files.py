"""Read files into exact text with locators back into the original.

Plain text and code (any UTF-8 file) are stored byte-for-byte. Containers are
extracted with the standard library and keep a locator per line range:

* HTML: visible text, with the original source line of each text line;
* Jupyter notebooks: cells in order (``cell N, kind``);
* email (.eml): headers and the text body;
* DOCX / ODT: paragraphs in order (``paragraph N``);
* PDF: page text (``page N``) when the optional ``pypdf`` is installed
  (``pip install 'lavett[pdf]'``); otherwise the file is refused with that reason.

Extracted text carries the original digest. Raw container attachments require an explicit capture setting. Binary and unsupported files are refused, never
guessed at.
"""

from __future__ import annotations

import html.parser
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from email import policy as email_policy
from email.parser import BytesParser
from pathlib import Path
from typing import Any

MAX_FILE_BYTES = 20_000_000
TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst", ".org", ".adoc", ".tex", ".log", ".csv", ".tsv", ".json",
                 ".jsonl", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".xml", ".svg", ".sql", ".sh", ".bash",
                 ".zsh", ".fish", ".ps1", ".bat", ".py", ".pyi", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".java",
                 ".kt", ".kts", ".scala", ".go", ".rs", ".c", ".h", ".cc", ".cpp", ".hpp", ".cs", ".rb", ".php",
                 ".swift", ".m", ".mm", ".lua", ".r", ".jl", ".dart", ".ex", ".exs", ".erl", ".hs", ".ml", ".clj",
                 ".vue", ".svelte", ".css", ".scss", ".less", ".gradle", ".cmake", ".mk", ".dockerfile", ".tf",
                 ".proto", ".graphql", ".env.example", ".gitignore", ".srt", ".vtt"}
REFUSED = {".png": "image (no OCR is bundled)", ".jpg": "image (no OCR is bundled)",
           ".jpeg": "image (no OCR is bundled)", ".gif": "image", ".webp": "image", ".heic": "image",
           ".mp3": "audio", ".wav": "audio", ".m4a": "audio", ".mp4": "video", ".mov": "video", ".zip": "archive",
           ".gz": "archive", ".tar": "archive", ".7z": "archive", ".exe": "binary", ".dll": "binary",
           ".so": "binary", ".dylib": "binary", ".sqlite": "database", ".db": "database", ".pyc": "bytecode",
           ".xlsx": "spreadsheet (export to CSV first)", ".pptx": "presentation (export to PDF first)",
           ".doc": "legacy Word file (save as DOCX)"}


class Unsupported(ValueError):
    pass


@dataclass
class Extraction:
    text: str
    format: str
    raw: bytes
    locators: list[list[Any]] = field(default_factory=list)  # [first_line, last_line, label]
    notes: list[str] = field(default_factory=list)

    @property
    def exact(self) -> bool:
        return self.raw == self.text.encode("utf-8")


def decode_text(raw: bytes) -> tuple[str, str]:
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8"), "utf-8-sig"
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16"), "utf-16"
    return raw.decode("utf-8"), "utf-8"


def looks_binary(raw: bytes) -> bool:
    sample = raw[:8192]
    return b"\x00" in sample


class _HTMLText(html.parser.HTMLParser):
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "section", "article", "header",
             "footer", "blockquote", "table", "ul", "ol", "dt", "dd", "title"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.lines: list[tuple[str, int]] = []
        self.current: list[str] = []
        self.current_line = 1
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "template"):
            self.skip += 1
        if tag in self.BLOCK:
            self._flush()

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "template"):
            self.skip = max(0, self.skip - 1)
        if tag in self.BLOCK:
            self._flush()

    def handle_data(self, data):
        if self.skip:
            return
        if not self.current:
            self.current_line = self.getpos()[0]
        self.current.append(data)

    def _flush(self):
        text = re.sub(r"\s+", " ", "".join(self.current)).strip()
        if text:
            self.lines.append((text, self.current_line))
        self.current = []


def _from_lines(pieces: list[tuple[str, str]], fmt: str, raw: bytes, notes: list[str] | None = None) -> Extraction:
    """Join (label, text) pieces into one text; one locator per piece."""
    lines: list[str] = []
    locators: list[list[Any]] = []
    for label, text in pieces:
        text = text.rstrip("\n")
        if not text.strip():
            continue
        first = len(lines) + 1
        lines.extend(text.split("\n"))
        locators.append([first, len(lines), label])
    return Extraction("\n".join(lines) + ("\n" if lines else ""), fmt, raw, locators, notes or [])


def extract_bytes(raw: bytes, name: str) -> Extraction:
    suffix = Path(name).suffix.lower()
    lower = name.lower()
    if len(raw) > MAX_FILE_BYTES:
        raise Unsupported(f"larger than {MAX_FILE_BYTES // 1_000_000} MB")
    if suffix in REFUSED:
        raise Unsupported(REFUSED[suffix])
    if suffix in (".html", ".htm", ".xhtml"):
        text, _ = decode_text(raw)
        parser = _HTMLText()
        parser.feed(text)
        parser.close()
        parser._flush()
        return _from_lines([(f"source line {line}", t) for t, line in parser.lines], "html", raw)
    if suffix == ".ipynb":
        notebook = json.loads(decode_text(raw)[0])
        pieces = []
        for index, cell in enumerate(notebook.get("cells", []), 1):
            source = cell.get("source", "")
            source = "".join(source) if isinstance(source, list) else str(source)
            pieces.append((f"cell {index}, {cell.get('cell_type', 'cell')}", source))
        return _from_lines(pieces, "ipynb", raw)
    if suffix == ".eml":
        message = BytesParser(policy=email_policy.default).parsebytes(raw)
        header = "\n".join(f"{k}: {message[k]}" for k in ("From", "To", "Cc", "Date", "Subject") if message[k])
        body = message.get_body(preferencelist=("plain", "html"))
        content = body.get_content() if body is not None else ""
        if body is not None and body.get_content_type() == "text/html":
            parser = _HTMLText()
            parser.feed(content)
            parser.close()
            parser._flush()
            content = "\n".join(t for t, _ in parser.lines)
        attachments = [part.get_filename() for part in message.iter_attachments() if part.get_filename()]
        notes = [f"attachments not read: {', '.join(attachments)}"] if attachments else []
        return _from_lines([("headers", header), ("body", content)], "email", raw, notes)
    if suffix in (".docx", ".odt"):
        try:
            archive = zipfile.ZipFile(io.BytesIO(raw))
        except zipfile.BadZipFile:
            raise Unsupported("not a valid document archive") from None
        member = "word/document.xml" if suffix == ".docx" else "content.xml"
        try:
            xml = archive.read(member).decode("utf-8")
        except KeyError:
            raise Unsupported(f"missing {member}") from None
        if suffix == ".docx":
            paragraphs = re.findall(r"<w:p[ >].*?</w:p>", xml, re.S)
            texts = ["".join(re.findall(r"<w:t(?: [^>]*)?>(.*?)</w:t>", p, re.S)) for p in paragraphs]
        else:
            paragraphs = re.findall(r"<text:(?:p|h)[ >].*?</text:(?:p|h)>", xml, re.S)
            texts = [re.sub(r"<[^>]+>", "", p) for p in paragraphs]
        import html as html_lib

        pieces = [(f"paragraph {i}", html_lib.unescape(t)) for i, t in enumerate(texts, 1)]
        return _from_lines(pieces, suffix[1:], raw)
    if suffix == ".pdf":
        try:
            import pypdf  # type: ignore
        except ImportError:
            raise Unsupported("PDF text needs the optional extra: pip install 'lavett[pdf]'") from None
        reader = pypdf.PdfReader(io.BytesIO(raw))
        pieces = [(f"page {i}", page.extract_text() or "") for i, page in enumerate(reader.pages, 1)]
        extraction = _from_lines(pieces, "pdf", raw)
        if not extraction.text.strip():
            raise Unsupported("PDF has no text layer (scanned pages need OCR, which is not bundled)")
        return extraction
    if looks_binary(raw):
        raise Unsupported("binary file")
    try:
        text, encoding = decode_text(raw)
    except UnicodeDecodeError:
        raise Unsupported("not UTF-8 text") from None
    fmt = "code" if suffix and suffix not in (".txt", ".md", ".markdown", ".rst", ".org", ".log", ".csv",
                                              ".tsv") else (suffix[1:] if suffix else "text")
    notes = [f"decoded from {encoding}"] if encoding != "utf-8" else []
    if lower.endswith(".csv") or lower.endswith(".tsv"):
        fmt = "table"
    return Extraction(text, fmt, raw, [], notes)


def extract_file(path: Path) -> Extraction:
    with path.open("rb") as stream:
        data = stream.read(MAX_FILE_BYTES + 1)
    return extract_bytes(data, path.name)


def locate(locators: list[list[Any]], line: int) -> str:
    for first, last, label in locators or []:
        if first <= line <= last:
            return f"{label}, line {line - first + 1}"
    return f"line {line}"


def iter_files(root: Path, *, include_hidden: bool = False, limit: int = 5000):
    """Files under ``root`` (or ``root`` itself), skipping VCS/build/dependency folders."""
    skip = {".git", "node_modules", "__pycache__", ".venv", "venv", ".tox", "dist", "build", ".mypy_cache",
            ".pytest_cache", ".idea", ".next", "target", ".lavett"}
    if root.is_file():
        yield root
        return
    import os
    count = 0

    def inaccessible(exc):
        raise exc

    for directory, folders, names in os.walk(root, onerror=inaccessible, followlinks=False):
        folders[:] = sorted(f for f in folders if f not in skip and (include_hidden or not f.startswith(".")))
        for name in sorted(names):
            if name.startswith(".") and not include_hidden:
                continue
            path = Path(directory) / name
            if path.is_file() and not path.is_symlink():
                yield path
                count += 1
                if count >= limit:
                    return
