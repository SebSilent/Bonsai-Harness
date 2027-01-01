# Artificial Context

Bonsai's long-context mode is **not** “memory”. It is an artificial context
path: SQL/`.mind` state, bounded chunking, retrieval, summarization, and an
evidence-first prompt that lets a 16k model behave as if it had a much larger
working context.

The old `.md`/`.txt` agent-log pattern is not the mechanism. The mechanism is
the `.mind` artificial-context lane.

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
| Single big needle prompt | 592,086 estimated tokens | fails | retrieval hit, 3,613 estimated prompt tokens | C1 correct, base correct |
| First-class 5-case stress | ~637k estimated tokens per case | 0/5 | 5/5 deterministic oracle | C1 5/5, base 5/5 |
| Real docs/code 5-case stress | ~616k estimated tokens per case | 0/5 | 5/5 deterministic oracle | — |
| Heldout long-context bench | mixed long cases | — | 10/10 deterministic oracle | C1 10/10, base 10/10 |

The important number: the live model answered a needle from a ~592k-token raw
corpus using only **6,154 actual prompt tokens**.

## Reproduce

Start the C1 lane:

```sh
bash /home/silent/Projects/LLM/run_bonsai_c1.sh max
```

Run the single big-prompt stress:

```sh
cd "/home/silent/Projects/Bonsai Harness"
.venv/bin/python scripts/big_prompt_artificial_context.py \
  --target-tokens 500000 \
  --port 8080 \
  --out eval-artifacts/big_prompt_artificial_context_500k.json
```

Run the first-class multi-case stress:

```sh
.venv/bin/python scripts/long_corpus_first_class.py \
  --target-tokens 500000 \
  --port 8080 \
  --out eval-artifacts/long_corpus_first_class_500k_c1.json
```

Run the deterministic real docs/code stress without a live engine:

```sh
.venv/bin/python scripts/long_corpus_real_docs.py \
  --target-tokens 500000 \
  --out eval-artifacts/long_corpus_real_docs_500k.json
```

## Published result summary

- Published site: [https://sebsilent.dev/Bonsai-Harness/](https://sebsilent.dev/Bonsai-Harness/)
- Machine-readable summary: [`artificial-context-results.json`](artificial-context-results.json)

Raw machine outputs are written under `eval-artifacts/` and are intentionally
not committed. The curated JSON records the important metrics and artifact
hashes.

## Design rules

1. Do not call this “memory”. Call it artificial context, `.mind`, or brain.
2. Do not put the whole corpus into the 16k prompt.
3. Chunk the corpus into `.mind` events and bounded chunk digests.
4. Retrieve evidence first, then ask the model for a prose answer.
5. Keep the final long-context answer path lazy-grammar-free.
6. Use grammar only as an optional structured follow-up after the answer is
   already safe.
7. If retrieval cannot support the answer, abstain gracefully instead of
   inventing context.
