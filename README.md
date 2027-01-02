**English** | [简体中文](README.zh-CN.md) | [Español](README.es.md)

# Bonsai Harness

The standalone desk harness for the Bonsai models.

Small-context model, big artificial context: every request ships a **compiled
desk** (frozen shared contract v1.0) rebuilt from `.mind` state + the
current percept, never a transcript replay. The model's FOCUS pages honour
into the next desk; SAVE/PIN/DELTA go through an evidence-resolved commit
pipeline; multi-hop search, artificial-context daemons, parliament and the
bench ride along.

## Artificial context

Bonsai answers queries from a ~500k-token raw corpus through a 16k model window
by compiling SQL/`.mind` chunking, retrieval, summarization, and an
evidence-first prompt. The old `.md`/`.txt` “memory” framing is not the
mechanism.

Published stress result: a real repo docs/code corpus of **620,445 estimated
tokens** was answered correctly by live C1/base raw-ingest models using
**13,227–14,247 actual prompt tokens**. Naive 16k truncation failed because the
needle sat outside the raw prefix. The post-overhaul raw N-suite live score is
**3/10**; the old 10/10 result was pre-distilled and is no longer the headline.

Published site: [https://sebsilent.dev/Bonsai-Harness/](https://sebsilent.dev/Bonsai-Harness/)

See [`docs/ARTIFICIAL_CONTEXT.md`](docs/ARTIFICIAL_CONTEXT.md) and
[`docs/artificial-context-results.json`](docs/artificial-context-results.json).

## Active coordination

[`plan.md`](plan.md) is the single active plan and progress log for the harness and
model. The Vault contract/channel are paused for agent communication; the frozen
contract remains a read-only protocol reference. The model workspace is local-only.

## Layout

- `bonsai/` — desk compiler, runtime, directives, commit pipeline, phase
  machine, `.mind` store + daemons, artificial-context lane, multi-hop search,
  parliament, bench, turn loop, tool set, SSE app.
- `static/bonsai/` — the console (sessions, streaming, `.mind` inspector,
  bench manifest).
- `tests/` — desk, mind, loop, artificial-context, bench tests.

## Run

```sh
./install.sh
BONSAI_ENGINE=http://127.0.0.1:8080/v1 \
.venv/bin/uvicorn bonsai.harness_app:app --port 8555
```

Serve the model with the Bonsai runner (`run_bonsai.sh`) on :8080, then open
`http://127.0.0.1:8555`. Engine env: `BONSAI_ENGINE`, `BONSAI_ENGINE_KEY`,
`BONSAI_ENGINE_MODEL`, `BONSAI_TEMP`, `BONSAI_MAX_STEPS`.

Generic-engine mode works with any OpenAI-compatible endpoint. Set
`BONSAI_ENGINE=http://host:port/v1` and leave the local C1 model artifacts
absent; the harness will not enable the C1 lazy-grammar lane unless the base
model, adapter, and grammar files all exist. `BONSAI_C1_LAZY=0` forces generic
mode even when those artifacts are present.

## Bench

`bonsai/bonsai_bench.py` builds the deterministic N-suite
(N1 needle, N2 four-hop, N3 state-consistency, N7 corruption, N8 adversarial,
N4 horizons) with exact keys, and grades four baselines (desk / append-only /
compact-digest / lexical-RAG).

## License

MIT.

---

If this work is useful, you can support it on Ko-fi: https://ko-fi.com/sebsilent

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/M8R529O1PE)
