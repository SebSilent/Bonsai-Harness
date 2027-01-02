"""The standalone harness's configuration: a bonsai home, one engine, prefs.

Dedicated to the Bonsai models: every state path lives under ``~/.bonsai``
(BONSAI_HOME to move it), separate from any other install. Nothing is shared
with anything else.
"""

from __future__ import annotations

import json as _json
import os
import tempfile
import threading
from pathlib import Path

HOME = Path(os.environ.get("BONSAI_HOME") or (Path.home() / ".bonsai")).expanduser()

DEFAULT_INJECT_BUDGET = 900
HARD_INJECT_CEILING = 4000

# The one served engine (the Bonsai model runner: llama-prism strata :8080)
PORT = int(os.environ.get("BONSAI_PORT", "8555"))
ENGINE_URL = os.environ.get("BONSAI_ENGINE", "http://127.0.0.1:8080/v1")
ENGINE_KEY = os.environ.get("BONSAI_ENGINE_KEY", "")
ENGINE_NAME = os.environ.get("BONSAI_ENGINE_MODEL", "")
TEMP = float(os.environ.get("BONSAI_TEMP", "0"))
MAX_STEPS = int(os.environ.get("BONSAI_MAX_STEPS", "12"))
WORKING_SET_K = int(os.environ.get("BONSAI_WORKING_SET_K", "1200"))
DESK_COMPILE_MODE = os.environ.get("BONSAI_DESK_MODE", "working_set")

STATIC_DIR = Path(__file__).resolve().parents[1] / "static" / "bonsai"

_PREFS = "prefs.json"
_prefs_lock = threading.RLock()


def prefs() -> dict:
    with _prefs_lock:
        data = read_json(HOME / _PREFS, {})
    return data if isinstance(data, dict) else {}


def save_prefs(patch: dict) -> dict:
    with _prefs_lock:
        current = prefs()
        current.update(patch or {})
        _write_json(HOME / _PREFS, current)
    return current


def workspace_dir(session: str) -> Path:
    return HOME / "sessions" / str(session)[:64]


def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return _json.load(fh)
    except (FileNotFoundError, _json.JSONDecodeError, OSError, TypeError):
        return default


def write_json(path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".",
                               suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(_json.dumps(data, ensure_ascii=False))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


json = _json
