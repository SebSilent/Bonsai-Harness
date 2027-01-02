#!/usr/bin/env python3
"""Run the P1 M-003 protocol matrix and record the served lane.

This is a harness-side runner, not a model benchmark. It calls the frozen
model-side M-003 probe for each grammar mode, then writes one JSON manifest
with the engine identity, C1 fingerprints, and per-mode report paths.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bonsai import c1, config  # noqa: E402

DEFAULT_PROBE = Path(os.environ.get(
    "BONSAI_PROBE_DESK_M003",
    str(Path.home() / ".bonsai" / "probes" / "probe_desk_m003.py")))
MODES = ("none", "lazy", "gbnf")


def _sha(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _engine_identity(port: int) -> dict:
    import httpx
    base = f"http://127.0.0.1:{port}"
    out = {"port": port, "props": {}, "adapters": []}
    try:
        with httpx.Client(timeout=3.0) as client:
            props = client.get(base + "/props")
            if props.status_code < 400:
                out["props"] = props.json()
            adapters = client.get(base + "/lora-adapters")
            if adapters.status_code < 400:
                data = adapters.json()
                out["adapters"] = data if isinstance(data, list) else []
    except Exception as exc:  # noqa: BLE001 - manifest should remain writable
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _grammar_mode(mode: str) -> str:
    if mode == "lazy":
        return "lazy"
    if mode == "gbnf":
        return "wire"
    return "plain"


def _run_probe(probe: Path, port: int, mode: str, out: Path, *,
               lane: str = "c1") -> dict:
    if mode not in MODES:
        raise ValueError(f"unknown grammar mode {mode!r}")
    if not probe.is_file():
        raise FileNotFoundError(f"probe missing: {probe}")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(probe), "run", "--port", str(port),
        "--grammar-mode", mode, "--out", str(out),
    ]
    started = time.time()
    proc = subprocess.run(cmd, text=True, capture_output=True)
    report = {}
    if out.is_file():
        report = json.loads(out.read_text(encoding="utf-8"))
    return {
        "mode": mode,
        "lane": lane,
        "model_fingerprint": c1.served_fingerprint(
            f"http://127.0.0.1:{port}/v1",
            expect_adapter=(lane == "c1"),
            grammar_mode=_grammar_mode(mode), lane=lane),
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-2000:],
        "stderr_tail": proc.stderr[-2000:],
        "report": str(out),
        "cases": report.get("cases"),
        "passed": report.get("passed"),
        "failure_totals": report.get("failure_totals", {}),
        "wall_s": report.get("wall_s", round(time.time() - started, 1)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--probe", type=Path, default=DEFAULT_PROBE)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "eval-artifacts" / "p1_matrix.json")
    ap.add_argument("--modes", nargs="*", default=list(MODES), choices=MODES)
    ap.add_argument("--lane", choices=["c1", "base"], default="c1")
    ap.add_argument("--report-prefix", default="p1_m003_matrix")
    a = ap.parse_args()

    manifest = {
        "probe": "m003",
        "generated": int(time.time()),
        "lane": a.lane,
        "engine": _engine_identity(a.port),
        "harness": {
            "engine_url": config.ENGINE_URL,
            "served_fingerprints": {
                mode: c1.served_fingerprint(
                    f"http://127.0.0.1:{a.port}/v1",
                    expect_adapter=(a.lane == "c1"),
                    grammar_mode=_grammar_mode(mode), lane=a.lane)
                for mode in a.modes
            },
            "local_artifacts": {
                "adapter_sha256": c1.adapter_sha256() if c1._adapter_path().is_file() else None,
                "grammar_sha256": c1.grammar_sha256() if c1._grammar_path().is_file() else None,
                "note": "local hashes are not served identity",
            },
        },
        "runs": [],
    }
    for mode in a.modes:
        out = a.out.parent / f"{a.report_prefix}_{mode}.json"
        manifest["runs"].append(_run_probe(a.probe, a.port, mode, out,
                                           lane=a.lane))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
    print(json.dumps({"manifest": str(a.out),
                      "runs": [{"mode": r["mode"], "passed": r["passed"],
                                "cases": r["cases"]} for r in manifest["runs"]]},
                     indent=2))
    return 0 if all(r["returncode"] == 0 for r in manifest["runs"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
