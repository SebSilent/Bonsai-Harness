"""The C1 desk lane: mutable adapter + grammar fingerprint state.

A stored result must say what actually answered: the exact base model, C1
LoRA, adapter scale, lazy grammar, engine build and context. State is stored
by adapter and grammar SHA-256; paths alone can change and are not considered
content.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from contextlib import contextmanager
from pathlib import Path

from . import mind_store

# Local-only model lane (P0). Overrides keep bench runs honest, but the defaults
# match the workspace this harness currently deploys from.
_DEFAULT_MODEL_ROOT = Path("/home/silent/Projects/LLM")
MODEL_DIR = _DEFAULT_MODEL_ROOT / "bonsai_model"
GRAMMAR_DIR = MODEL_DIR / "grammars"
ADAPTER_NAME = "ft_base-lora-q8_0.gguf"
GRAMMAR_NAME = "desk_v1_protocol.lazy.gbnf"
ADAPTER_SCALE = 1.0
MODEL_CONTEXT = 16384
ENGINE_BUILD = "llama-prism build75 f702476"

_FINGERPRINT_META_KEY = "model.fingerprint"
_PATH_LOCK = threading.RLock()
_TRIGGERS = ("[DIRECTIVES]", "[DELTA]")

_adapter_file_cache: dict[str, Path] = {}
_grammar_file_cache: dict[str, Path] = {}
_model_file_cache: dict[str, Path] = {}
_FINGERPRINT: dict[tuple | None, dict] = {}


def enabled() -> bool:
    """Whether the desk lane sends lazy grammar and carries the C1 fingerprint."""
    raw = os.environ.get("BONSAI_C1_LAZY", "1")
    return raw.strip().lower() not in ("0", "off", "false", "no", "")


def _clear_fingerprint_cache() -> None:
    global _FINGERPRINT
    with _PATH_LOCK:
        _FINGERPRINT = {}


def _model_path() -> Path:
    """Resolve the C1 base model, honouring an explicit local path override."""
    override = os.environ.get("BONSAI_C1_MODEL")
    path = Path(override) if override else (_DEFAULT_MODEL_ROOT / "models" /
                                            "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf")
    _model_file_cache["resolved"] = path
    return path


@contextmanager
def model_path(path):
    """Temporarily override the C1 base path and invalidate the lane cache."""
    old = _model_file_cache.get("resolved")
    _clear_fingerprint_cache()
    os.environ["BONSAI_C1_MODEL"] = str(path)
    try:
        yield path
    finally:
        _clear_fingerprint_cache()
        os.environ.pop("BONSAI_C1_MODEL", None)
        if old is not None:
            _model_file_cache["resolved"] = old


def _adapter_path() -> Path:
    """Resolve the C1 adapter, honouring an explicit local path override."""
    override = os.environ.get("BONSAI_C1_ADAPTER")
    path = Path(override) if override else (
        _DEFAULT_MODEL_ROOT / "bonsai_model" / "ft_out" /
        "c1-lora-r16" / ADAPTER_NAME)
    _adapter_file_cache["resolved"] = path
    return path


@contextmanager
def adapter_path(path):
    """Temporarily override the C1 adapter path and invalidate the lane cache."""
    old = _adapter_file_cache.get("resolved")
    _clear_fingerprint_cache()
    os.environ["BONSAI_C1_ADAPTER"] = str(path)
    try:
        yield path
    finally:
        _clear_fingerprint_cache()
        os.environ.pop("BONSAI_C1_ADAPTER", None)
        if old is not None:
            _adapter_file_cache["resolved"] = old


def _grammar_path() -> Path:
    """Resolve the immutable lazy grammar, honouring a temporary override."""
    override = os.environ.get("BONSAI_C1_LAZY_GRAMMAR")
    path = Path(override) if override else (_DEFAULT_MODEL_ROOT /
                                            "bonsai_model" / "grammars" /
                                            GRAMMAR_NAME)
    _grammar_file_cache["resolved"] = path
    return path


@contextmanager
def grammar_path(path):
    """Temporarily override the lazy grammar and invalidate the lane cache."""
    old = _grammar_file_cache.get("resolved")
    _clear_fingerprint_cache()
    os.environ["BONSAI_C1_LAZY_GRAMMAR"] = str(path)
    try:
        yield path
    finally:
        _clear_fingerprint_cache()
        os.environ.pop("BONSAI_C1_LAZY_GRAMMAR", None)
        if old is not None:
            _grammar_file_cache["resolved"] = old


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def grammar_sha256() -> str:
    return _file_sha256(_grammar_path())


def _verify_lane() -> None:
    """Ensure the complete immutable C1 lane exists before a C1 request."""
    base_path = _model_path()
    adapter = _adapter_path()
    grammar = _grammar_path()
    missing = []
    if not base_path.is_file():
        missing.append(f"C1 base model is missing: {base_path}")
    if not adapter.is_file():
        missing.append(f"C1 adapter is missing: {adapter}")
    if not grammar.is_file():
        missing.append(f"C1 lazy grammar is missing: {grammar}")
    if missing:
        raise FileNotFoundError(" | ".join(missing))


def fingerprint() -> dict:
    """The exact C1 lane: model, adapter, grammar, engine and context."""
    identity = (_model_path(), _adapter_path(), _grammar_path(),
                ADAPTER_SCALE, MODEL_CONTEXT, ENGINE_BUILD)
    with _PATH_LOCK:
        cached = _FINGERPRINT.get(identity)
        if cached is not None:
            return cached
    if not enabled():
        profile = {
            "profile": "bonsai-desk",
            "model": None, "adapter": None, "grammar": None,
            "engine": {
                "build": ENGINE_BUILD,
                "context_tokens": MODEL_CONTEXT,
                "adapter_scale": ADAPTER_SCALE,
            },
        }
    else:
        profile = _fingerprint()
    with _PATH_LOCK:
        _FINGERPRINT[identity] = profile
        return profile


def _model_identity() -> dict:
    """One base model entry for fingerprinting; missing path fails closed."""
    model = _model_path()
    if not model.is_file():
        raise FileNotFoundError(f"C1 base model is missing: {model}")
    return {
        "path": str(model),
        "sha256": _file_sha256(model),
        "size_bytes": model.stat().st_size,
    }


def _fingerprint() -> dict:
    """Compute the exact C1 lane; see :func:`fingerprint` for the cache."""
    _verify_lane()
    model_ident = _model_identity()
    adapter_path = _adapter_path()
    grammar = _grammar_path()
    return {
        "profile": "bonsai-c1",
        "model": model_ident,
        "adapter": {
            "sha256": _file_sha256(adapter_path),
            "size_bytes": adapter_path.stat().st_size,
            "scale": ADAPTER_SCALE,
            "kind": "lora-q8_0",
            "path": str(adapter_path),
        },
        "grammar": {
            "sha256": _file_sha256(grammar),
            "path": str(grammar),
            "kind": "lazy-tail",
            "triggers": list(_TRIGGERS),
        },
        "engine": {
            "build": ENGINE_BUILD,
            "context_tokens": MODEL_CONTEXT,
            "adapter_scale": ADAPTER_SCALE,
        },
    }


def read_grammar() -> str:
    """The immutable lazy tail grammar sent as a request field."""
    return _grammar_path().read_text(encoding="utf-8")


def request_state(mode: str = "desk_turn") -> dict:
    """Per-request identity, payload state and fingerprint in one step."""
    fp = fingerprint()
    active = enabled()
    return {
        "mode": str(mode),
        "grammar": read_grammar() if active else None,
        "grammar_lazy": active,
        "grammar_triggers": list(_TRIGGERS) if active else None,
        "fingerprint": fp,
        "adapter_sha256": (fp.get("adapter") or {}).get("sha256"),
        "grammar_sha256": (fp.get("grammar") or {}).get("sha256"),
    }


def reassemble(text: str) -> str:
    """Restore fencing consumed by lazy grammar for parse calls."""
    from .lazy_protocol import reassemble as restore
    return restore(text)


def new_fingerprint_id(fp: dict, mode: str = "desk_turn") -> str:
    """A stable id for an immutable adapter+grammar+model lane."""
    identity = json.dumps({
        "kind": mode,
        "model": fp.get("model"),
        "adapter": fp.get("adapter"),
        "grammar": fp.get("grammar"),
        "engine": fp.get("engine"),
    }, ensure_ascii=False, sort_keys=True)
    return "fp-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]


def store_fingerprint(mind_id: str, *, kind: str = "desk_turn",
                      fingerprint_id: str | None = None,
                      timestamp: float | None = None) -> dict:
    """Persist the lane with `.mind` state and return the stored record."""
    fp = fingerprint()
    payload = {
        "fingerprint_id": fingerprint_id or new_fingerprint_id(fp, kind),
        "ts": float(timestamp if timestamp is not None else mind_store.now()),
        "kind": str(kind),
        "adapter_sha256": (fp.get("adapter") or {}).get("sha256"),
        "grammar_sha256": (fp.get("grammar") or {}).get("sha256"),
        "fingerprint": fp,
    }
    mind_store.meta_set(mind_id, _FINGERPRINT_META_KEY,
                        json.dumps(payload, ensure_ascii=False,
                                   sort_keys=True))
    return payload


def result_fingerprint(kind: str = "desk_turn", mind_id: str = "") -> dict:
    """A compact fingerprint record for one stored result.

    The record carries the key hashes at the top level and the full lane in
    `fingerprint`; benchmark readers do not need to know the nested shape.
    """
    try:
        record = store_fingerprint(mind_id, kind=kind) if mind_id else {
            "kind": kind, "fingerprint": fingerprint()}
    except Exception as exc:  # noqa: BLE001 - a failed lane stays visible
        try:
            fp = fingerprint() if enabled() else {}
        except Exception:
            fp = {}
        return {
            "mode": str(kind),
            "lazy_grammar": False,
            "adapter_sha256": None,
            "grammar_sha256": None,
            "fingerprint": fp or None,
            "error": str(exc),
        }
    fp = record.get("fingerprint") or {}
    adapter = fp.get("adapter") or {}
    grammar = fp.get("grammar") or {}
    return {
        "mode": record.get("kind") or kind,
        "lazy_grammar": bool(adapter),
        "adapter_sha256": adapter.get("sha256"),
        "grammar_sha256": grammar.get("sha256"),
        "fingerprint": fp,
    }


def read_stored_fingerprint(mind_id: str) -> dict | None:
    raw = mind_store.meta_get(mind_id, _FINGERPRINT_META_KEY)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None
