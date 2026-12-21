"""Optional local models behind small interfaces. Absent models leave a working product.

Four optional kinds, each a public ONNX export run on the CPU with onnxruntime
(``pip install 'lavett[semantic]'``):

* ``embedder``    sentence embeddings for paraphrase recall (all-MiniLM-L6-v2);
* ``reranker``    a cross-encoder that scores (query, passage) pairs (ms-marco MiniLM);
* ``nli``         a small entailment model for typed decisions (nli-deberta-v3-xsmall):
                  does this exact source sentence support, contradict or not settle
                  the proposition?
* ``compressor``  LLMLingua-2 token classification (experiment): how likely each
                  word of a passage is to be needed, computed in the background.

``lavett models`` shows what is installed and what each needs; ``lavett models get
KIND`` downloads the pinned revision (sizes and hashes verified before use). A model
is also found in the Hugging Face cache or at a configured path (``models.<kind>``,
or ``LAVETT_<KIND>_MODEL``; ``semantic_model``/``rerank_model`` keep working).

One :class:`Models` per configuration loads each model on first use only, so a
prompt that lexical recall answers never pays for a model. Model scores choose what
to *show* or how sure an answer is; they never change what a source says, and
vectors and keep-scores are derived data deleted with their source.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import threading
import time
import urllib.request
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_LOCK = threading.Lock()
_CACHE: dict[Any, Any] = {}
RUNTIME = ("onnxruntime", "tokenizers", "numpy")
# The `[semantic]` extra (pyproject.toml), for installing the runtime into an existing installation.
RUNTIME_SPECS = ("onnxruntime>=1.17", "tokenizers>=0.15", "numpy>=1.26")
# Approximate download and storage sizes for the Linux x86-64 CPU runtime.
SEMANTIC_COST = (
    "a 23 MB embedding model (all-MiniLM-L6-v2, Apache-2.0) and its CPU runtime (onnxruntime, tokenizers, numpy: "
    "about 55 MB to download, about 160 MB on disk). It runs on this computer only: the one download is of pinned "
    "public files from Hugging Face, checked by size and hash, and nothing you store is sent anywhere. A prompt "
    "whose words find nothing loads it (about 0.2 s and 150-200 MB of memory for that moment); new text is indexed "
    "for it in the background.")


@dataclass(frozen=True)
class Spec:
    """A pinned public model: repository, revision and the files Lavett needs, with their sizes and hashes."""

    kind: str
    repo: str
    revision: str
    license: str
    purpose: str
    files: dict[str, tuple[int, str]]  # path -> (size, "sha256:<hex>" for LFS files or "git:<blob sha1>")
    onnx: dict[str, str]  # cpu family -> onnx file
    max_length: int = 256
    note: str = ""


SPECS: dict[str, Spec] = {
    "embedder": Spec(
        "embedder", "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "Apache-2.0",
        "paraphrase recall (dense retrieval arm, vector reranking, semantic decisions)",
        {"config.json": (612, "git:72b987fd805cfa2b58c4c8c952b274a11bfd5a00"),
         "tokenizer.json": (466247, "git:cb202bfe2e3c98645018a6d12f182a434c9d3e02"),
         "onnx/model_quint8_avx2.onnx": (23046789, "sha256:b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21"),
         "onnx/model_qint8_arm64.onnx": (23026053, "sha256:4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474"),
         "onnx/model.onnx": (90405214, "sha256:6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452")},
        {"x86": "onnx/model_quint8_avx2.onnx", "arm": "onnx/model_qint8_arm64.onnx", "other": "onnx/model.onnx"}),
    "reranker": Spec(
        "reranker", "cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a", "Apache-2.0",
        "reranking the top candidates by reading query and passage together",
        {"config.json": (794, "git:88bc4f74b33a2073abc9a66cb532b889448ac3ed"),
         "tokenizer.json": (711396, "git:688882a79f44442ddc1f60d70334a7ff5df0fb47"),
         "onnx/model_quint8_avx2.onnx": (23200716, "sha256:c80a8b34256ea453093d612e3ac48d3d965a0c0a48c7906709af8b8e28461bf9"),
         "onnx/model_qint8_arm64.onnx": (23200716, "sha256:3573b6b9593cb2f75987a31815d409ca3dd8808629118fd20451bb1a5d90cec7"),
         "onnx/model.onnx": (91011230, "sha256:5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a")},
        {"x86": "onnx/model_quint8_avx2.onnx", "arm": "onnx/model_qint8_arm64.onnx", "other": "onnx/model.onnx"},
        max_length=320),
    "nli": Spec(
        "nli", "cross-encoder/nli-deberta-v3-xsmall", "a150876415327c80daeff35ca6f68f5ed8cf5c24", "Apache-2.0",
        "typed decisions: whether an exact source sentence entails, contradicts or leaves open a proposition",
        {"config.json": (1053, "git:855bc825dc75ef9bc0a33ca9619d2870531d4274"),
         "tokenizer.json": (8656624, "git:12cc2e86bad0e731393847b017b32a7405ebd4f8"),
         "onnx/model_quint8_avx2.onnx": (87377068, "sha256:21b14751a95520953bfcc607ceeb617de7cbeaeb6d60f4c8966716c743985337"),
         "onnx/model_qint8_arm64.onnx": (87377068, "sha256:ef41fe8474f6070373f97fbe8362461d55108f387723280fcdb64f8015133db2"),
         "onnx/model.onnx": (284200859, "sha256:7105da41f625c42eca24e9465ec99150d02a80e644659d7a1daa93a6357155d4")},
        {"x86": "onnx/model_quint8_avx2.onnx", "arm": "onnx/model_qint8_arm64.onnx", "other": "onnx/model.onnx"},
        max_length=320),
    "compressor": Spec(
        "compressor", "atjsh/llmlingua-2-js-xlm-roberta-large-meetingbank", "11c2933c5eed99af04f5277e44e1b9a99771c058",
        "MIT", "learned compression experiment (LLMLingua-2 keep probabilities, computed by the background worker)",
        {"config.json": (784, "git:055ae9e5bbce56fe3df51213280ba9dc1a793972"),
         "tokenizer.json": (17082768, "sha256:d5e1e0abdc17f93ca3c0c02a75d90c7c1f4ef556dd1a4e5c12d4ad4e8812e112"),
         "onnx/model_int8.onnx": (561845167, "sha256:0fddee8b1e0de33216b534370b884481f033f8d5225e73ac88f38bb8f829caff")},
        {"x86": "onnx/model_int8.onnx", "arm": "onnx/model_int8.onnx", "other": "onnx/model_int8.onnx"},
        max_length=512, note="an ONNX export of microsoft/llmlingua-2-xlm-roberta-large-meetingbank (MIT); 562 MB"),
}
ENV = {"embedder": "LAVETT_EMBED_MODEL", "reranker": "LAVETT_RERANK_MODEL", "nli": "LAVETT_NLI_MODEL",
       "compressor": "LAVETT_COMPRESS_MODEL"}
LEGACY_KEYS = {"embedder": "semantic_model", "reranker": "rerank_model"}


def cpu_family() -> str:
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64", "x64"):
        return "x86"
    if machine in ("arm64", "aarch64", "armv8l"):
        return "arm"
    return "other"


def runtime_ok() -> bool:
    """Whether the optional runtime is importable (checked without importing it)."""
    return all(importlib.util.find_spec(name) is not None for name in RUNTIME)


def _hf_cache() -> Path:
    return Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"


def models_dir(home: Path | None = None) -> Path:
    from lavett.util import data_home

    return (home or data_home()) / "models"


@dataclass
class Located:
    kind: str
    directory: Path
    onnx: Path
    source: str  # configured | lavett | huggingface-cache

    @property
    def name(self) -> str:
        """A stable identity of the exact weights (vectors are tagged with it)."""
        repo = self.directory.parent.parent.name.replace("models--", "") if "snapshots" in str(self.directory) \
            else self.directory.parent.name if self.source == "lavett" else self.directory.name
        variant = self.onnx.stem
        return f"onnx:{repo}" + ("" if variant == "model" else f"/{variant}")


def _onnx_in(directory: Path, spec: Spec | None) -> Path | None:
    # Full-precision weights first when a directory has them (an existing cache keeps its vectors' identity),
    # then this CPU's quantized variant (what `lavett models get` downloads), then any other known file.
    order = ["onnx/model.onnx", "model.onnx"]
    if spec is not None:
        order.append(spec.onnx.get(cpu_family(), "onnx/model.onnx"))
        order += [f for f in spec.files if f.endswith(".onnx")]
    for rel in dict.fromkeys(order):
        if (directory / rel).is_file():
            return directory / rel
    return None


def locate(kind: str, config: dict[str, Any] | None = None, home: Path | None = None) -> Located | None:
    """Where a model of ``kind`` is installed (configured path, Lavett's model folder, the Hugging Face cache)."""
    config = config or {}
    spec = SPECS.get(kind)
    explicit = os.environ.get(ENV.get(kind, "")) or (config.get("models") or {}).get(kind) or \
        config.get(LEGACY_KEYS.get(kind, ""), "")
    candidates: list[tuple[Path, str]] = []
    if explicit:
        candidates.append((Path(str(explicit)).expanduser(), "configured"))
    if spec is not None:
        own = models_dir(home) / spec.repo.replace("/", "--") / spec.revision
        candidates.append((own, "lavett"))
        snapshots = _hf_cache() / ("models--" + spec.repo.replace("/", "--")) / "snapshots"
        if snapshots.is_dir():
            ordered = [snapshots / spec.revision]
            candidates.extend((p, "huggingface-cache") for p in ordered)
    for directory, source in candidates:
        if not (directory / "tokenizer.json").is_file():
            continue
        onnx = _onnx_in(directory, spec)
        if onnx is not None:
            return Located(kind, directory, onnx, source)
    return None


def _session(onnx: Path, threads: int):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(str(onnx), sess_options=options, providers=["CPUExecutionProvider"])


def _tokenizer(directory: Path, max_length: int):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=max_length)
    pad_id = tokenizer.token_to_id("[PAD]")
    pad_token = "[PAD]"
    if pad_id is None:
        pad_id, pad_token = (tokenizer.token_to_id("<pad>"), "<pad>")
    tokenizer.enable_padding(pad_id=pad_id or 0, pad_token=pad_token)
    return tokenizer


def _labels(directory: Path) -> dict[int, str]:
    try:
        raw = json.loads((directory / "config.json").read_text(encoding="utf-8")).get("id2label") or {}
        return {int(k): str(v).lower() for k, v in raw.items()}
    except (OSError, ValueError):
        return {}


class OnnxEmbedder:
    """Mean-pooled, L2-normalized sentence embeddings from a BERT-style ONNX model."""

    def __init__(self, model: Located | Path, *, threads: int = 2, max_length: int = 256):
        import numpy as np

        if isinstance(model, Path):  # a directory (0.2.0.dev1 interface)
            onnx = _onnx_in(model, SPECS["embedder"])
            if onnx is None:
                raise FileNotFoundError(f"no ONNX model in {model}")
            model = Located("embedder", model, onnx, "configured")
        self.np = np
        self.session = _session(model.onnx, threads)
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.tokenizer = _tokenizer(model.directory, max_length)
        # Bind persisted vectors to the actual tokenizer, weights and preprocessing.
        digests = []
        for path in (model.onnx, model.directory / "tokenizer.json"):
            with path.open("rb") as stream:
                digests.append(hashlib.file_digest(stream, "sha256").hexdigest())
        # Encode passages individually so dynamic quantization is independent of batch composition.
        self.name = f"{model.name}:mean-l2-v1-single:{max_length}:" + ":".join(digests)
        self.dim = int(self.embed(["dimension probe"]).shape[1])

    def embed(self, texts: Sequence[str]):
        np = self.np
        encodings = self.tokenizer.encode_batch([t if t.strip() else " " for t in texts])
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.inputs:
            feeds["token_type_ids"] = np.zeros_like(ids)
        output = self.session.run(None, feeds)[0]
        weights = mask[..., None].astype(np.float32)
        pooled = (output * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return (pooled / np.clip(norms, 1e-9, None)).astype(np.float32)


class _PairModel:
    """An ONNX sequence-classification model over (text_a, text_b) pairs."""

    def __init__(self, model: Located, *, threads: int = 2, max_length: int = 320):
        import numpy as np

        self.np = np
        self.session = _session(model.onnx, threads)
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.tokenizer = _tokenizer(model.directory, max_length)
        self.labels = _labels(model.directory)
        self.name = model.name

    def logits(self, pairs: Sequence[tuple[str, str]], batch: int = 16, truncated: list | None = None):
        np = self.np
        out = []
        for i in range(0, len(pairs), batch):
            chunk = pairs[i:i + batch]
            encodings = self.tokenizer.encode_batch([(a or " ", b or " ") for a, b in chunk])
            if truncated is not None:  # (a pair cut at the model's input limit may have lost its decisive words)
                truncated.extend(bool(e.overflowing) for e in encodings)
            feeds = {"input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                     "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64)}
            if "token_type_ids" in self.inputs:
                feeds["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)
            out.append(self.session.run(None, feeds)[0].reshape(len(chunk), -1))
        return np.vstack(out) if out else np.zeros((0, 1), dtype=np.float32)


class CrossEncoder(_PairModel):
    """Relevance of a passage to a query, read together (a probability-like score in 0..1)."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        np = self.np
        logits = self.logits([(query, p[:2000]) for p in passages])[:, 0]
        return [float(v) for v in 1 / (1 + np.exp(-logits))]


class NliModel(_PairModel):
    """Whether a premise (an exact source sentence) entails, contradicts or leaves open a hypothesis."""

    def judge(self, pairs: Sequence[tuple[str, str]]) -> list[dict[str, float]]:
        """Entailment, neutral and contradiction per pair, and whether the pair was cut to fit the model's input
        (``truncated``: then the judgment may rest on a pair missing its decisive text)."""
        if not pairs:
            return []
        np = self.np
        cut: list[bool] = []
        logits = self.logits(pairs, truncated=cut)
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)
        names = self.labels or {0: "contradiction", 1: "entailment", 2: "neutral"}
        out = []
        for position, row in enumerate(probs):
            judged = {"entailment": 0.0, "neutral": 0.0, "contradiction": 0.0,
                      "truncated": bool(cut[position]) if position < len(cut) else False}
            for index, value in enumerate(row):
                label = names.get(index, "")
                key = "entailment" if label.startswith("entail") else "contradiction" if label.startswith("contra") \
                    else "neutral"
                judged[key] += float(value)
            out.append(judged)
        return out


class TokenKeeper:
    """LLMLingua-2 token classification: per-word probability that the word is needed (label 1 = keep)."""

    def __init__(self, model: Located, *, threads: int = 2, max_length: int = 512):
        import numpy as np

        self.np = np
        self.session = _session(model.onnx, threads)
        self.inputs = {i.name for i in self.session.get_inputs()}
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(model.directory / "tokenizer.json"))
        self.max_length = max_length
        self.name = model.name

    def keep_probabilities(self, text: str) -> list[tuple[int, int, float]]:
        """(start, end, p_keep) for each whitespace-separated word of ``text`` (exact offsets)."""
        import re

        np = self.np
        words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        if not words:
            return []
        scores = [0.0] * len(words)
        counts = [0] * len(words)
        window = 200  # words per forward pass, well inside 512 sub-word tokens
        for begin in range(0, len(words), window):
            group = words[begin:begin + window]
            encoding = self.tokenizer.encode([text[s:e] for s, e in group], is_pretokenized=True)
            ids = encoding.ids[: self.max_length]
            word_ids = encoding.word_ids[: self.max_length]
            feeds = {"input_ids": np.array([ids], dtype=np.int64),
                     "attention_mask": np.ones((1, len(ids)), dtype=np.int64)}
            if "token_type_ids" in self.inputs:
                feeds["token_type_ids"] = np.zeros((1, len(ids)), dtype=np.int64)
            logits = self.session.run(None, feeds)[0][0]
            exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
            keep = (exp / exp.sum(axis=-1, keepdims=True))[:, -1]
            for position, word in enumerate(word_ids):
                if word is None:
                    continue
                scores[begin + word] += float(keep[position])
                counts[begin + word] += 1
        return [(s, e, (scores[i] / counts[i]) if counts[i] else 1.0) for i, (s, e) in enumerate(words)]


LOADERS: dict[str, Callable[[Located, int], Any]] = {
    "embedder": lambda m, t: OnnxEmbedder(m, threads=t),
    "reranker": lambda m, t: CrossEncoder(m, threads=t, max_length=SPECS["reranker"].max_length),
    "nli": lambda m, t: NliModel(m, threads=t, max_length=SPECS["nli"].max_length),
    "compressor": lambda m, t: TokenKeeper(m, threads=t, max_length=SPECS["compressor"].max_length),
}


def _model_key(kind, located):
    paths = (located.onnx, located.directory / "tokenizer.json", located.directory / "config.json")
    return (kind, str(located.onnx), tuple((p.stat().st_ino, p.stat().st_ctime_ns, p.stat().st_size)
                                          for p in paths if p.is_file()))


def load(kind: str, located: Located, *, threads: int = 2):
    """A process-wide loaded model, or None if it cannot be loaded (the failure is remembered, not retried)."""
    key = _model_key(kind, located)
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        try:
            if located.source != "configured":
                for path in (located.onnx, located.directory / "tokenizer.json", located.directory / "config.json"):
                    file = path.relative_to(located.directory).as_posix()
                    if not _verify(path, *SPECS[kind].files[file]):
                        raise ValueError(f"{kind}: failed pinned file verification for {file}")
            instance = LOADERS[kind](located, threads)
        except Exception as exc:  # an optional model must never break the product
            instance = None
            _CACHE[("error", kind)] = f"{type(exc).__name__}: {exc}"[:300]
        _CACHE[key] = instance
        return instance


@dataclass
class Models:
    """The optional local models one configuration allows, each loaded on first use (or never).

    The default uses the embedder if available and reranks close matches
    by vector similarity. Cross-encoder reranking and entailment require
    explicit selection. The background worker handles optional compression.
    """

    config: dict[str, Any] = field(default_factory=dict)
    home: Path | None = None
    timings: dict[str, float] = field(default_factory=dict)

    def allowed(self, kind: str) -> bool:
        cfg = self.config or {}
        if kind == "embedder":
            return cfg.get("semantic", "auto") != "off"
        if kind == "reranker":
            # Cross-encoder inference requires an explicit opt-in.
            return cfg.get("rerank", "auto") == "cross-encoder"
        if kind == "nli":
            return cfg.get("decide_model", "off") != "off"
        if kind == "compressor":
            return bool((cfg.get("experiments") or {}).get("learned_compression"))
        return False

    def installed(self, kind: str) -> Located | None:
        key = ("located", kind, json.dumps((self.config or {}).get("models") or {}, sort_keys=True),
               str(self.home), os.environ.get(ENV.get(kind, ""), ""))
        if key not in _CACHE:
            _CACHE[key] = locate(kind, self.config, self.home)
        return _CACHE[key]

    def available(self, kind: str) -> bool:
        """Allowed, installed and runnable, decided without loading anything."""
        return self.allowed(kind) and runtime_ok() and self.installed(kind) is not None

    def get(self, kind: str):
        if not self.available(kind):
            return None
        located = self.installed(kind)
        assert located is not None
        cached = _CACHE.get(_model_key(kind, located), ...)
        if cached is not ...:
            return cached
        started = time.perf_counter()
        model = load(kind, located, threads=int((self.config or {}).get("model_threads", 2)))
        self.timings[f"load.{kind}"] = time.perf_counter() - started
        return model

    @property
    def embedder(self):
        return self.get("embedder")

    @property
    def cross_encoder(self):
        return self.get("reranker")

    @property
    def nli(self):
        return self.get("nli")

    @property
    def compressor(self):
        return self.get("compressor")

    def rerank_mode(self) -> str:
        """Which reranker a search would use: cross-encoder, embedding (stored vectors) or none."""
        if (self.config or {}).get("rerank", "auto") == "off":
            return "none"
        if self.available("reranker"):
            return "cross-encoder"
        if self.available("embedder"):
            return "embedding"
        return "none"

    def semantic(self) -> dict[str, Any]:
        """Whether semantic recall is on, and if not, what is missing (nothing is imported or loaded)."""
        chosen = (self.config or {}).get("semantic", "auto") != "off"
        runtime = runtime_ok()
        located = self.installed("embedder")
        state = "on" if chosen and runtime and located else "off by choice" if not chosen else \
            "runtime missing" if not runtime else "model missing"
        return {"state": state, "chosen": chosen, "runtime": runtime, "model": bool(located),
                "path": str(located.directory) if located else None}

    def status(self) -> dict[str, Any]:
        out: dict[str, Any] = {"runtime": {name: importlib.util.find_spec(name) is not None for name in RUNTIME},
                               "cpu": cpu_family()}
        for kind, spec in SPECS.items():
            located = self.installed(kind)
            out[kind] = {"installed": located is not None, "allowed": self.allowed(kind),
                         "in_use": self.available(kind), "model": spec.repo, "revision": spec.revision[:12],
                         "purpose": spec.purpose, "license": spec.license,
                         "path": str(located.directory) if located else None,
                         "source": located.source if located else None,
                         "get": None if located else f"lavett models get {kind}"}
            error = _CACHE.get(("error", kind))
            if error:
                out[kind]["load_error"] = error
        out["rerank"] = self.rerank_mode()
        return out


# --------------------------------------------------------------------------- compatibility entry points
def find_model_dir(config: dict[str, Any] | None = None) -> Path | None:
    located = locate("embedder", config)
    return located.directory if located else None


def available(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Cheap availability summary (no model is loaded)."""
    models = Models(config or {})
    status: dict[str, Any] = {name: ok for name, ok in models.status()["runtime"].items()}
    located = models.installed("embedder")
    status["model_dir"] = str(located.directory) if located else None
    status["semantic"] = models.available("embedder")
    status["reranker"] = models.rerank_mode() if models.rerank_mode() != "none" else None
    status["nli"] = models.available("nli")
    status["compressor"] = models.installed("compressor") is not None and runtime_ok()
    return status


def embedder(config: dict[str, Any] | None = None):
    """The process-wide embedder, or None when the optional pieces are missing or semantic recall is off."""
    return Models(config or {}).embedder


# --------------------------------------------------------------------------- vectors
def embed_pending(store, model, *, budget: float = 5.0, batch: int = 32, max_chars: int = 2000) -> int:
    started = time.monotonic()
    done = 0
    while time.monotonic() - started < budget:
        rows = store.conn.execute(
            "SELECT c.id, c.text, c.blob, c.ord FROM chunks c WHERE c.id NOT IN (SELECT chunk FROM vectors WHERE model=?) AND EXISTS "
            "(SELECT 1 FROM events e WHERE e.blob=c.blob AND e.state='live' AND e.role IN ('user','note','file','assistant')) "
            "ORDER BY c.id DESC LIMIT ?", (model.name, batch)).fetchall()
        if not rows:
            break
        # One passage per forward pass: a vector is a function of its own text only (rebuild, arrival order and
        # deletions of other passages cannot change it).
        vectors = [model.embed([r["text"][:max_chars]])[0] for r in rows]
        with store.write():
            for row, vector in zip(rows, vectors):
                store.conn.execute("INSERT OR REPLACE INTO vectors(chunk,model,dim,data) SELECT id,?,?,? FROM chunks "
                                   "WHERE id=? AND blob=? AND ord=? AND text=?",
                                   (model.name, model.dim, array("f", vector.tolist()).tobytes(), row["id"],
                                    row["blob"], row["ord"], row["text"]))
        done += len(rows)
    return done


def _matrix(conn, model_name: str):
    import numpy as np

    from lavett.util import erasures_seen

    before = erasures_seen()
    count = conn.execute("SELECT (SELECT value FROM meta WHERE key='store_id'),"
                         "(SELECT value FROM meta WHERE key='vector_generation')").fetchone()
    path = next((row[2] for row in conn.execute("PRAGMA database_list") if row[1] == "main"), "") or ""
    key = ("matrix", path if path else f"memory:{id(conn)}", model_name)
    cached = _CACHE.get(key)
    if cached and count[1] and cached[0] == tuple(count):
        return cached[1], cached[2]
    ids, rows = [], []
    for chunk, data in conn.execute("SELECT chunk, data FROM vectors JOIN chunks c ON c.id=chunk WHERE model=? ORDER BY c.blob,c.ord", (model_name,)):
        ids.append(chunk)
        rows.append(np.frombuffer(data, dtype=np.float32))
    matrix = np.vstack(rows) if rows else np.zeros((0, 1), dtype=np.float32)
    # Stored, then checked (the erasure raises its count before it empties this cache): whether an erasure comes
    # before the store or after it, what was read before it is not kept. It still serves this lookup.
    if count[1]:
        _CACHE[key] = (tuple(count), ids, matrix)
    if erasures_seen() != before:
        _CACHE.pop(key, None)
    return ids, matrix


def dense_search(conn, model, text: str, *, limit: int = 40, with_scores: bool = False, query_vector=None, eligibility=None):
    import numpy as np

    if limit <= 0:
        return []
    n = conn.execute("SELECT count(*) FROM vectors WHERE model=?", (model.name,)).fetchone()[0]
    if not n:
        return []
    query = query_vector if query_vector is not None else model.embed([text])[0]

    def blocks():
        if n <= 4096 and not eligibility:
            yield _matrix(conn, model.name)
            return
        condition, args = eligibility or ("1", ())
        cursor = conn.execute("SELECT chunk,data FROM vectors JOIN chunks c ON c.id=chunk WHERE model=? "
                              f"AND {condition} ORDER BY c.blob,c.ord", (model.name, *args))
        while rows := cursor.fetchmany(2048):
            yield [r[0] for r in rows], np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows])

    picked = []
    for ids, matrix in blocks():
        scores = matrix @ query
        for i in np.argsort(-scores, kind="stable")[:limit]:
            if scores[i] > 0.2:
                picked.append((ids[i], float(scores[i])))
        picked.sort(key=lambda pair: -pair[1])
        del picked[limit:]
    return picked if with_scores else [chunk for chunk, _ in picked]


def stored_vectors(conn, model_name: str, chunk_ids: Sequence[int]) -> dict[int, Any]:
    import numpy as np

    if not chunk_ids:
        return {}
    marks = ",".join("?" * len(chunk_ids))
    return {row[0]: np.frombuffer(row[1], dtype=np.float32) for row in conn.execute(
        f"SELECT chunk, data FROM vectors WHERE model=? AND chunk IN ({marks})", (model_name, *chunk_ids))}


# --------------------------------------------------------------------------- rerankers
class Reranker:
    """Blend the fused rank with query/passage similarity from the embedder, using stored chunk vectors.

    Only passages without a stored vector are embedded here (at most ``inline`` of them), so reranking costs
    one query embedding once the background worker has indexed the store.
    """

    kind = "embedding"

    def __init__(self, model, weight: float = 0.5, *, conn=None, inline: int = 6, head: int = 20):
        self.model = model
        self.weight = weight
        self.conn = conn
        self.inline = inline
        self.head = head

    def rerank(self, query: str, hits: list, *, query_vector=None) -> list:
        if not hits:
            return hits
        np = __import__("numpy")
        head = hits[: self.head]
        q = query_vector if query_vector is not None else self.model.embed([query])[0]
        stored = stored_vectors(self.conn, self.model.name, [h.chunk for h in head]) if self.conn is not None else {}
        missing = [h for h in head if h.chunk not in stored][: self.inline]
        if missing:
            for hit in missing:  # (one passage per pass, as stored vectors are: see ``embed_pending``)
                stored[hit.chunk] = self.model.embed([hit.text[:2000]])[0]
        top = max(h.score for h in hits) or 1.0
        for hit in head:
            vector = stored.get(hit.chunk)
            if vector is None:
                continue
            sim = float(np.dot(vector, q))
            hit.score = (1 - self.weight) * (hit.score / top) + self.weight * sim
            hit.arms["rerank"] = 1
        ordered = sorted(head, key=lambda h: -h.score)
        return ordered + hits[self.head:]


class CrossEncoderReranker:
    """Re-score the top candidates with a cross-encoder, blended with the fused rank."""

    kind = "cross-encoder"

    def __init__(self, model: CrossEncoder, *, weight: float = 0.6, head: int = 12):
        self.model = model
        self.weight = weight
        self.head = head

    def rerank(self, query: str, hits: list, **_ignored) -> list:
        head = hits[: self.head]
        if not head:
            return hits
        probs = self.model.score(query, [h.text for h in head])
        top = max(h.score for h in hits) or 1.0
        for hit, prob in zip(head, probs):
            hit.score = (1 - self.weight) * (hit.score / top) + self.weight * prob
            hit.arms["rerank"] = 1
        return sorted(head, key=lambda h: -h.score) + hits[self.head:]


def reranker(config: dict[str, Any] | None, embedder_model=None, *, conn=None, models: Models | None = None):
    """The configured cross-encoder, else embedding-similarity reranking, else None."""
    models = models or Models(config or {})
    if models.available("reranker"):
        model = models.cross_encoder
        if model is not None:
            return CrossEncoderReranker(model)
    if (config or {}).get("rerank", "auto") == "off":
        return None
    return Reranker(embedder_model, conn=conn) if embedder_model is not None else None


# --------------------------------------------------------------------------- runtime
def install_plan() -> dict[str, Any]:
    """How the optional runtime would be added to this installation: a command Lavett can run itself (pip in
    this interpreter's own environment, or uv for a uv tool environment), or the command for the person to run.
    Never touches a system or externally managed interpreter."""
    import shutil
    import sys

    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    prefix = sys.prefix.replace("\\", "/")
    kind = "uv tool" if "/uv/tools/" in prefix else "pipx" if "/pipx/venvs/" in prefix else \
        "virtual environment" if in_venv else "system"
    specs = list(RUNTIME_SPECS)
    if in_venv and importlib.util.find_spec("pip") is not None:
        return {"kind": kind, "auto": True, "command": [sys.executable, "-m", "pip", "install", "--quiet", *specs]}
    if in_venv and shutil.which("uv"):
        return {"kind": kind, "auto": True,
                "command": [shutil.which("uv"), "pip", "install", "--quiet", "--python", sys.executable, *specs]}
    manual = {"uv tool": "uv tool install --force 'lavett[semantic]'  (from where you installed Lavett)",
              "pipx": "pipx inject lavett onnxruntime tokenizers numpy",
              "virtual environment": f"{sys.executable} -m pip install 'lavett[semantic]'",
              "system": "pip install --user 'lavett[semantic]'  (or reinstall with: sh install.sh)"}[kind]
    return {"kind": kind, "auto": False, "command": None, "manual": manual}


def install_runtime(timeout: float = 900.0) -> dict[str, Any]:
    """Add the optional runtime to this installation when that can be done safely (see ``install_plan``)."""
    import subprocess

    plan = install_plan()
    if not plan["auto"]:
        return {**plan, "installed": False}
    try:
        done = subprocess.run(plan["command"], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {**plan, "installed": False, "error": f"{type(exc).__name__}: {exc}"[:400]}
    importlib.invalidate_caches()
    _CACHE.clear()
    ok = done.returncode == 0 and runtime_ok()
    return {**plan, "installed": ok, **({} if ok else {"error": (done.stderr or done.stdout)[-800:]})}


# --------------------------------------------------------------------------- downloads
def fetch(kind: str, home: Path | None = None, *, variant: str | None = None, endpoint: str | None = None,
          progress: Callable[[str, int, int], None] | None = None, timeout: float = 60.0,
          source: Path | None = None) -> dict[str, Any]:
    """Download the pinned files of one model kind into Lavett's model folder, verifying size and hash.

    Only public files of the pinned revision are requested (no account, token or local data is sent). A file
    that fails its check is deleted and reported; nothing unverified is ever used. ``source`` installs from a
    local copy instead (a folder holding the same files, e.g. copied from another computer or a Hugging Face
    cache snapshot): the same checks apply and nothing is downloaded.
    """
    spec = SPECS[kind]
    target = models_dir(home) / spec.repo.replace("/", "--") / spec.revision
    onnx = variant or spec.onnx.get(cpu_family(), "onnx/model.onnx")
    if onnx not in spec.files:
        raise ValueError(f"{kind}: unknown variant {onnx!r}; choose one of "
                         + ", ".join(f for f in spec.files if f.endswith('.onnx')))
    wanted = [f for f in spec.files if not f.endswith(".onnx")] + [onnx]
    base = (endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    from lavett import __version__

    fetched, kept = [], []
    for rel in wanted:
        size, digest = spec.files[rel]
        path = target / rel
        if path.is_file() and path.stat().st_size == size and _verify(path, size, digest):
            kept.append(rel)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        if source is not None:
            local = Path(source) / rel
            if not local.is_file():
                local = Path(source) / Path(rel).name  # a flat copy of the files
            if not local.is_file():
                raise FileNotFoundError(f"{kind}: {rel} is not in {source}")
            import shutil

            shutil.copyfile(local, partial)
        else:
            request = urllib.request.Request(f"{base}/{spec.repo}/resolve/{spec.revision}/{rel}",
                                             headers={"User-Agent": f"lavett/{__version__}"})
            written = 0
            with urllib.request.urlopen(request, timeout=timeout) as response, open(partial, "wb") as out:
                while True:
                    block = response.read(1 << 20)
                    if not block:
                        break
                    out.write(block)
                    written += len(block)
                    if progress:
                        progress(rel, written, size)
        if not _verify(partial, size, digest):
            partial.unlink(missing_ok=True)
            raise ValueError(f"{kind}: {rel} failed its size/hash check; nothing was installed")
        os.replace(partial, path)
        fetched.append(rel)
    manifest = {"kind": kind, "repo": spec.repo, "revision": spec.revision, "license": spec.license,
                "files": {rel: spec.files[rel][1] for rel in wanted}, "onnx": onnx, "ts": time.time()}
    (target / "lavett-model.json").write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    _CACHE.clear()
    return {"kind": kind, "path": str(target), "fetched": fetched, "already_present": kept, "onnx": onnx,
            "bytes": sum(spec.files[rel][0] for rel in wanted)}


def _verify(path: Path, size: int, digest: str) -> bool:
    if path.stat().st_size != size:
        return False
    algorithm, _, expected = digest.partition(":")
    if algorithm == "sha256":
        hasher = hashlib.sha256()
    elif algorithm == "git":
        hasher = hashlib.sha1(f"blob {size}\0".encode())
    else:
        return False
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest() == expected


def remove(kind: str, home: Path | None = None) -> dict[str, Any]:
    """Delete a model Lavett downloaded (never one in the Hugging Face cache or a configured path)."""
    import shutil

    spec = SPECS[kind]
    target = models_dir(home) / spec.repo.replace("/", "--")
    existed = target.exists()
    if existed:
        shutil.rmtree(target)
    _CACHE.clear()
    return {"kind": kind, "removed": existed, "path": str(target)}
