# Bonsai Harness

The standalone desk harness for the Bonsai models.

Small-context model, big durable memory: every request ships a **compiled
desk** (frozen shared contract v1.0) rebuilt from `.mind` state + the
current percept, never a transcript replay. The model's FOCUS pages honour
into the next desk; SAVE/PIN/DELTA go through an evidence-resolved commit
pipeline; multi-hop search, memory daemons, parliament and the bench ride
along.

## Active coordination

[`plan.md`](plan.md) is the single active plan and progress log for the harness and
model. The Vault contract/channel are paused for agent communication; the frozen
contract remains a read-only protocol reference. The model workspace is local-only.

## Layout

- `bonsai/` — desk compiler, runtime, directives, commit pipeline, phase
  machine, `.mind` store + daemons, multi-hop search, parliament, bench,
  episodic memory, turn loop, tool set, SSE app.
- `static/bonsai/` — the console (sessions, streaming, memory + mind
  inspector, bench manifest).
- `tests/` — desk, mind, loop, bench tests.

## Run

```sh
./install.sh
BONSAI_ENGINE=http://127.0.0.1:8080/v1 \
.venv/bin/uvicorn bonsai.harness_app:app --port 8555
```

Serve the model with the Bonsai runner (`run_bonsai.sh`) on :8080, then open
`http://127.0.0.1:8555`. Engine env: `BONSAI_ENGINE`, `BONSAI_ENGINE_KEY`,
`BONSAI_ENGINE_MODEL`, `BONSAI_TEMP`, `BONSAI_MAX_STEPS`.

## Bench

`bonsai/bonsai_bench.py` builds the deterministic N-suite
(N1 needle, N2 four-hop, N3 state-consistency, N7 corruption, N8 adversarial,
N4 horizons) with exact keys, and grades four baselines (desk / append-only /
compact-digest / lexical-RAG).

## License

MIT.

---

If this work is useful, you can support it on Ko-fi: https://ko-fi.com/sebsilent

[![Ko-fi](https://img.shields.io/badge/Ko--fi-support-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/sebsilent)
