# Artificial Context

Bonsai's long-context mode is artificial context, not “memory” in the old
`.md`/`.txt` agent-log sense. The mechanism is SQL/`.mind` state, bounded
chunking, retrieval, summarization, and an evidence-first prompt. A 16k model
window can work over a much larger corpus because the prompt is compiled from
selected evidence.

## What it does

When an ordinary harness query is too large for the 16k window, or when a
session already has a large corpus loaded, Bonsai routes it through:

```text
oversized query / loaded corpus
  -> ingest into `.mind` events
  -> chunk digests + durable pins
  -> multi-query retrieval + multi-hop search
  -> bounded evidence-first prompt
  -> final answer without unsafe lazy grammar
```

Entry points:

- `bonsai/long_context.py`
- `loop.run_turn()`
- `/api/turn`
- `scripts/big_prompt_artificial_context.py`
- `scripts/long_corpus_first_class.py`
- `scripts/long_corpus_real_docs.py`
- `scripts/long_context_experiment.py`

## Headline result

A real ~500k-token corpus can be queried through the 16k harness path.

| Stress | Raw corpus | Naive truncation | Artificial context | Live result |
|---|---:|---:|---:|---|
| Single big needle prompt | 638,720 estimated tokens | fails | retrieval hit, 2,678 calibrated estimated prompt tokens | C1 correct, base correct |
| Real docs/code 5-case stress | ~702k estimated tokens per case | 0/5 | 5/5 deterministic oracle, pre-distilled | not run live |
| Heldout long-context bench | mixed long cases | not run | 10/10 deterministic oracle, pre-distilled | raw live C1 2/10, raw live base 2/10 |

The live model answered a needle from a ~638k-token raw corpus using
**3,599 actual prompt tokens**. The residual-integrity N-suite raw live score is
**2/10** for both C1 and base; the deterministic pre-distilled oracle remains
**10/10**.

## Reproduce

Start the C1 lane:

```sh
export BONSAI_MODEL_ROOT=/path/to/model-root
bash /path/to/run_bonsai_c1.sh plain
```

Run the single big-prompt stress:

```sh
cd /path/to/bonsai-harness
.venv/bin/python scripts/big_prompt_artificial_context.py \
  --seed 20270102 \
  --target-tokens 500000 \
  --port 8080 \
  --lane c1 \
  --out eval-artifacts/big_prompt_artificial_context_500k_c1_residual.json
```

Run the raw-ingest N-suite live stress:

```sh
.venv/bin/python scripts/long_context_model_experiment.py \
  --seed 20270102 \
  --port 8080 \
  --lane c1 \
  --followup-modes none lazy gbnf \
  --out eval-artifacts/long_context_model_experiment_c1_residual.json
```

Run the deterministic real docs/code stress without a live engine:

```sh
.venv/bin/python scripts/long_corpus_real_docs.py \
  --seed 20270102 \
  --target-tokens 500000 \
  --out eval-artifacts/long_corpus_real_docs_500k_residual.json
```

## Published result summary

- Published site: [https://sebsilent.dev/Bonsai-Harness/](https://sebsilent.dev/Bonsai-Harness/)
- Machine-readable summary: [`artificial-context-results.json`](artificial-context-results.json)

Raw machine outputs are written under `eval-artifacts/` and are intentionally
not committed. The curated JSON records the metrics and artifact hashes.

## Design rules

1. Call this artificial context, `.mind`, or brain. Do not call it “memory”.
2. Do not put the whole corpus into the 16k prompt.
3. Chunk the corpus into `.mind` events and bounded chunk digests.
4. Retrieve evidence first, then ask the model for a prose answer.
5. Keep the final long-context answer path lazy-grammar-free.
6. Use grammar only as an optional structured follow-up after the answer is
   already safe.
7. If retrieval cannot support the answer, abstain instead of inventing context.
