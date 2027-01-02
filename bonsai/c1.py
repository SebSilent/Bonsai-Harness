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

from . import config, mind_store

# Local-only model lane (P0). Overrides keep bench runs honest. The default
# root is portable: `BONSAI_MODEL_ROOT` when set, otherwise `~/.bonsai/model`.
_DEFAULT_MODEL_ROOT = Path(
    os.environ.get("BONSAI_MODEL_ROOT") or (Path.home() / ".bonsai" / "model")
).expanduser()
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


def _artifacts_exist() -> bool:
    """All C1 lane artifacts must exist before the lane can be considered on."""
    try:
        return (_model_path().is_file() and _adapter_path().is_file() and
                _grammar_path().is_file())
    except Exception:  # noqa: BLE001 - missing lane is a generic-engine mode
        return False


def enabled() -> bool:
    """Whether the desk lane sends lazy grammar and carries the C1 fingerprint.

    The lane is opt-out only when the local artifacts actually exist. A clean
    clone with no model files runs in generic-engine mode by default.
    """
    raw = os.environ.get("BONSAI_C1_LAZY")
    if raw is not None and raw.strip().lower() in ("0", "off", "false", "no"):
        return False
    return _artifacts_exist()


def _served_pin_enabled() -> bool:
    raw = os.environ.get("BONSAI_C1_SERVED_PIN", "1")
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


def adapter_sha256() -> str:
    return _file_sha256(_adapter_path())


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


def wire_grammar_path() -> Path:
    """Resolve the wire grammar path from env, without a machine-specific default."""
    override = os.environ.get("BONSAI_C1_WIRE_GRAMMAR")
    if override:
        return Path(override)
    return GRAMMAR_DIR / "desk_v1_protocol.wire.gbnf"


def read_grammar() -> str:
    """The immutable lazy tail grammar sent as a request field."""
    return _grammar_path().read_text(encoding="utf-8")


def engine_root() -> str:
    """The engine's root URL, without the OpenAI-compatible ``/v1`` suffix."""
    url = str(config.ENGINE_URL).rstrip("/")
    for suffix in ("/chat/completions", "/v1", "/"):
        if url.endswith(suffix):
            url = url[:-len(suffix)]
    return url


def _http_json(path: str):
    """A small GET probe; HTTP failures return ``None`` (fail closed)."""
    import httpx
    try:
        with httpx.Client(timeout=2.0) as client:
            r = client.get(f"{engine_root()}{path}")
            if r.status_code >= 400:
                return None
            return r.json()
    except (httpx.HTTPError, json.JSONDecodeError):
        return None


def _same_path(actual: str, expected: Path) -> bool:
    return bool(actual) and Path(actual).expanduser().resolve() == \
        expected.expanduser().resolve()


@contextmanager
def served_pin(on: bool):
    """Temporarily turn a live engine identity check on/off (tests/offline)."""
    key = "BONSAI_C1_SERVED_PIN"
    old = os.environ.get(key)
    os.environ[key] = "1" if on else "0"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old


def _engine_root_from_url(engine_url: str) -> str:
    url = str(engine_url or config.ENGINE_URL or "").rstrip("/")
    for suffix in ("/chat/completions", "/v1", "/"):
        if url.endswith(suffix):
            url = url[:-len(suffix)]
    return url


def _http_json_at(root: str, path: str):
    import httpx
    try:
        with httpx.Client(timeout=3.0) as client:
            r = client.get(f"{root}{path}")
            if r.status_code >= 400:
                return None
            return r.json()
    except (httpx.HTTPError, json.JSONDecodeError, OSError):
        return None


def served_identity() -> dict:
    """Read the engine's actual base model and adapter path."""
    props = _http_json("/props") or {}
    adapters = _http_json("/lora-adapters") or []
    if isinstance(adapters, dict):
        adapters = adapters.get("adapters") or adapters.get("data") or []
    if not isinstance(props, dict) or not isinstance(adapters, list):
        props = props if isinstance(props, dict) else {}
        adapters = adapters if isinstance(adapters, list) else []
    model = (props.get("model_path") or props.get("model") or
             props.get("model_name") or "")
    return {"props": props, "adapters": adapters, "model": model}


def served_fingerprint(engine_url: str, *, expect_adapter: bool,
                       grammar_mode: str = "plain",
                       lane: str = "") -> dict:
    """Fingerprint the lane from the served engine, not local files alone.

    `grammar_mode` is `plain`, `lazy`, or `wire` and must match what the request
    actually sent. A local adapter hash is reported only when the served engine
    confirms that adapter. Local file hashes remain available under
    `local_artifacts`, clearly separated from served identity.
    """
    root = _engine_root_from_url(engine_url)
    models = _http_json_at(root, "/v1/models") or {}
    if isinstance(models, dict):
        data = models.get("data") or models.get("models") or []
    else:
        data = models if isinstance(models, list) else []
    engine_model_id = ""
    if isinstance(data, list) and data:
        first = data[0]
        if isinstance(first, dict):
            engine_model_id = str(first.get("id") or first.get("model") or
                                  first.get("name") or "")
    props = _http_json_at(root, "/props") or {}
    if isinstance(props, dict):
        engine_model_id = engine_model_id or str(
            props.get("model_path") or props.get("model") or
            props.get("model_name") or "")
    adapters = _http_json_at(root, "/lora-adapters") or []
    if isinstance(adapters, dict):
        adapters = adapters.get("adapters") or adapters.get("data") or []
    if not isinstance(adapters, list):
        adapters = []

    served_checked = bool(root and (data or props or adapters))
    adapter_sha = None
    reason_parts = []
    expected_adapter = _adapter_path()
    local_adapter_hash = None
    if expected_adapter.is_file():
        try:
            local_adapter_hash = _file_sha256(expected_adapter)
        except Exception as exc:  # noqa: BLE001
            reason_parts.append(f"local adapter unreadable: {exc}")
    adapter_ok = False
    if expect_adapter and local_adapter_hash:
        adapter_ok = any(
            isinstance(row, dict) and (
                _same_path(str(row.get("path") or ""), expected_adapter) or
                str(row.get("path") or "") == str(expected_adapter)
            ) and abs(float(row.get("scale") or ADAPTER_SCALE) - ADAPTER_SCALE) <= 1e-12
            for row in adapters)
        if adapter_ok:
            adapter_sha = local_adapter_hash
        else:
            reason_parts.append("adapter not confirmed by served engine")
    elif not expect_adapter:
        reason_parts.append("base lane: adapter not expected")
    else:
        reason_parts.append("local adapter unavailable")

    grammar_sha = None
    grammar_path = _grammar_path()
    local_grammar_hash = None
    if grammar_path.is_file():
        try:
            local_grammar_hash = _file_sha256(grammar_path)
        except Exception as exc:  # noqa: BLE001
            reason_parts.append(f"local grammar unreadable: {exc}")
    if grammar_mode in ("lazy", "wire"):
        grammar_sha = local_grammar_hash
        if grammar_sha is None:
            reason_parts.append("grammar requested but local grammar unavailable")
    else:
        reason_parts.append("plain lane: grammar not sent")

    served_ok = bool(served_checked and (not expect_adapter or adapter_ok))
    return {
        "lane": str(lane or ("c1" if expect_adapter else "base")),
        "engine_model_id": engine_model_id or None,
        "served_checked": served_checked,
        "served_ok": served_ok,
        "adapter_sha256": adapter_sha,
        "grammar_sha256": grammar_sha,
        "grammar_mode": grammar_mode,
        "reason": "; ".join(reason_parts) or "served identity confirmed",
        "local_artifacts": {
            "adapter_path": str(expected_adapter),
            "adapter_sha256": local_adapter_hash,
            "grammar_path": str(grammar_path),
            "grammar_sha256": local_grammar_hash,
            "note": "local hashes are not served identity unless confirmed above",
        },
    }


def served_matches() -> dict:
    """The one immutable engine serving the exact C1 base + adapter.

    Fail-closed: an unmatched model or adapter turns the lazy grammar off.
    """
    identity = served_identity()
    actual_model = str(identity.get("model") or "")
    expected_model = _model_path()
    adapters = identity.get("adapters") or []
    expected_adapter = _adapter_path()
    model_ok = _same_path(actual_model, expected_model)
    adapter_ok = any(
        isinstance(row, dict) and _same_path(str(row.get("path") or ""), expected_adapter) and
        abs(float(row.get("scale") or ADAPTER_SCALE) - ADAPTER_SCALE) <= 1e-12
        for row in adapters)
    return {"ok": bool(model_ok and adapter_ok),
            "model_ok": model_ok, "adapter_ok": adapter_ok,
            "props": identity.get("props") or {},
            "adapters": adapters}


def generic_request_state(mode: str = "desk_turn") -> dict:
    """Request state for generic OpenAI-compatible engines (no C1 artifacts)."""
    fp = fingerprint()
    return {
        "mode": str(mode),
        "grammar": None,
        "grammar_lazy": False,
        "grammar_triggers": None,
        "fingerprint": fp,
        "served": {"ok": False, "checked": False,
                   "reason": "generic-engine mode"},
        "adapter_sha256": None,
        "grammar_sha256": None,
    }


def request_state(mode: str = "desk_turn", *, pin: bool | None = None) -> dict:
    """Per-request identity, payload state and fingerprint in one step.

    When ``pin`` is true (or the default served-pin check is enabled), a lazy
    grammar is only sent when the running server really answers from the exact
    C1 base model and C1 adapter.
    """
    fp = fingerprint()
    active = enabled()
    if active:
        wanted = bool(pin) if pin is not None else _served_pin_enabled()
        if wanted:
            pin_state = served_matches()
            active = bool(pin_state["ok"])
        else:
            pin_state = {"ok": True, "checked": False, "reason": "pin disabled"}
    else:
        pin_state = {"ok": True, "checked": False, "reason": "lane disabled"}
    return {
        "mode": str(mode),
        "grammar": read_grammar() if active else None,
        "grammar_lazy": active,
        "grammar_triggers": list(_TRIGGERS) if active else None,
        "fingerprint": fp,
        "served": pin_state,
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


def result_fingerprint(kind: str = "desk_turn", mind_id: str = "",
                       *, protocol: dict | None = None) -> dict:
    """A compact fingerprint record for one stored result.

    The record carries the key hashes at the top level and the full lane in
    `fingerprint`; benchmark readers do not need to know the nested shape.
    `lazy_grammar` reflects the actual request-state verdict when available,
    not merely the presence of an adapter file.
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
    if protocol is not None:
        lazy = bool(protocol.get("grammar_lazy"))
        served = protocol.get("served") or {}
        # A stored result may not claim lazy grammar unless the served-pin
        # verdict actually checked and accepted the C1 lane. Disabled pinning
        # means "we did not verify this adapter", so the verdict is false.
        if not served.get("checked", False) or not served.get("ok", True):
            lazy = False
    else:
        lazy = bool(adapter and grammar and enabled() and
                    _served_pin_enabled())
    return {
        "mode": record.get("kind") or kind,
        "lazy_grammar": lazy,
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
