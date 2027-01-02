#!/usr/bin/env python3
"""Build a ready-to-run SFT package from harvested rollout data.

This does not train anything. It validates the harvested data card, splits
trajectories, writes a manifest, and emits a command template for a machine with
sufficient VRAM.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_SEED = 20270111


def _git_commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=5
                              ).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", type=Path, default=ROOT / "docs" / "artifacts" / "rl-data-card.json")
    ap.add_argument("--out-dir", type=Path,
                    default=ROOT / "eval-artifacts" / "sft_package")
    ap.add_argument("--summary", type=Path, default=ROOT / "docs" / "artifacts" / "sft-package.json")
    ap.add_argument("--dev-fraction", type=float, default=0.2)
    a = ap.parse_args()
    card = json.loads(a.card.read_text(encoding="utf-8"))
    trajectories = card.get("trajectories") or []
    a.out_dir.mkdir(parents=True, exist_ok=True)
    train = trajectories[:max(0, len(trajectories) - int(len(trajectories) * a.dev_fraction))]
    dev = trajectories[len(train):]
    (a.out_dir / "train.jsonl").write_text(
        "".join(json.dumps(t, sort_keys=True) + "\n" for t in train),
        encoding="utf-8")
    (a.out_dir / "dev.jsonl").write_text(
        "".join(json.dumps(t, sort_keys=True) + "\n" for t in dev),
        encoding="utf-8")
    manifest = {
        "generated": int(time.time()),
        "git_commit": _git_commit(),
        "seed": card.get("seed"),
        "mode": "rollout-only",
        "training_run": False,
        "training_hardware": card.get("training_hardware", "unknown"),
        "data_limited": len(trajectories) == 0,
        "train_count": len(train),
        "dev_count": len(dev),
        "card": str(a.card),
        "train_path": str(a.out_dir / "train.jsonl"),
        "dev_path": str(a.out_dir / "dev.jsonl"),
        "command_template": [
            "python scripts/sft_train.py",
            f"--train {a.out_dir / 'train.jsonl'}",
            f"--dev {a.out_dir / 'dev.jsonl'}",
            "--model /path/to/base.gguf",
            "--adapter-output /path/to/output",
        ],
    }
    (a.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    a.summary.parent.mkdir(parents=True, exist_ok=True)
    a.summary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
