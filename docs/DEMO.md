# Reproduction sequence: stateless inference over stateful disk

This is a 3-minute sequence using committed scripts and committed data.

## 1. Crash-resume chaos

Run:

```sh
.venv/bin/python scripts/crash_resume_chaos.py \
  --trials 5 \
  --seed 20270104 \
  --home eval-artifacts/repro_crash_home \
  --out eval-artifacts/repro_crash_resume.json
```

Expected shape:

- each trial runs a six-step task in a worker process
- the parent sends SIGKILL after one step boundary
- a fresh worker resumes from `.mind`
- the full committed result was **100/100 completed**

## 2. Cross-model transfer

Requires two local engines, one at a time.

Phase A on base plain:

```sh
BONSAI_MODEL_ROOT=/path/to/model-root \
.venv/bin/python scripts/cross_model_transfer.py \
  --phase a \
  --lane base \
  --engine-url http://127.0.0.1:8080/v1 \
  --home eval-artifacts/repro_cross_home \
  --mind repro-cross-model \
  --task repro-transfer \
  --seed 20270105 \
  --out eval-artifacts/repro_cross_model.json
```

Stop base, start C1 plain, then phase B:

```sh
BONSAI_MODEL_ROOT=/path/to/model-root \
.venv/bin/python scripts/cross_model_transfer.py \
  --phase b \
  --lane c1 \
  --engine-url http://127.0.0.1:8080/v1 \
  --home eval-artifacts/repro_cross_home \
  --mind repro-cross-model \
  --task repro-transfer \
  --seed 20270105 \
  --out eval-artifacts/repro_cross_model.json
```

Expected shape:

- phase A records an answer into `.mind`
- phase B starts a different engine and compiles from the same `.mind`
- the committed result passed with **837 actual prompt tokens**

## 3. Context curve

View committed data:

```sh
.venv/bin/python - <<'PY'
import json
d = json.load(open("docs/artifacts/curve-data.json"))
print(d["seed"], d["git_commit"])
print(d["summary"]["arms"]["desk"]["16384"])
print(d["kill_criterion"]["flat_cost_claim"])
PY
```

Regenerate SVGs:

```sh
.venv/bin/python scripts/render_curve_svg.py
```

Expected shape:

- desk prompt tokens at 16384:
  - 10 turns: **1,069**
  - 100 turns: **2,844**
  - 1000 turns: **5,022**
- kill criterion: **wounded**
- prefix cache at 16384: hit rate **0.6657**, TTFT delta **-6.3204s**

## Artifacts

- `docs/artifacts/crash_resume_chaos.json`
- `docs/artifacts/cross_model_transfer.json`
- `docs/artifacts/curve-data.json`
- `docs/curve-success.svg`
- `docs/curve-prompt-tokens.svg`
