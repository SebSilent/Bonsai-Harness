# Bonsai Harness + Model — Active Plan

This is the single active coordination and progress document for the Bonsai harness and
model work. Update the checkboxes and the progress log as work is verified; do not use the
old Vault communication channel for new agent messages.

## 0. Scope and communication

- Harness repository: `/home/silent/Projects/Bonsai Harness` (GitHub `main`).
- Model workspace: `/home/silent/Projects/LLM` (local-only for now; no remote or push).
- The Vault's `BONSAI_DESK_V1_CONTRACT.md` and `archive/COMMUNICATION_CHANNEL.MD` are
  **paused as agent-communication surfaces**. Do not append status, questions, or plans there.
- The frozen Desk v1.0 contract remains a read-only technical protocol reference. Do not edit
  it in place: its SHA-256 is bound to the datasets and manifests. Any protocol change needs a
  new version, migration check, and explicit re-freeze decision.
- Keep model weights, adapters, datasets, and logs out of the harness repository. Record their
  paths and hashes here or in model-side machine-readable manifests.

## 1. Verified baseline

### Harness

- Standalone harness at Git commit `6ab0055` when this plan was created; P0 C1
  integration starts at commit `8e7327f`.
- 97 tests pass with:
  ```sh
  cd "/home/silent/Projects/Bonsai Harness"
  .venv/bin/python -m unittest discover -s tests -q
  ```
- `pytest` is not installed in the supplied virtualenv; `unittest` is the current reproducible
  runner. Do not claim a pytest run without installing and recording that dependency.
- Desk-driven requests, `.mind` persistence, directive parsing, evidence-checked commits,
  paging, search, daemons, parliament, and the console are present.
- P0 C1 lazy-grammar integration is now in the code path: transport sends
  `grammar`, `grammar_lazy`, and trigger names; the turn loop stores fingerprinted
  invocations; directive results carry the same compact fingerprint;
  `grade_batch()`/`manifest()` accept and record it; 12 new lazy-protocol tests
  cover wire payloads, streaming, reassembly, parse, and fingerprints.
- The harness currently has no C1 grammar request options or lazy-grammar trigger reassembly
  in its engine/turn path. A model-probe result is therefore not yet an end-to-end harness
  result.

### Model and data

- Base: `models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`.
- C1 adapter: `bonsai_model/ft_out/c1-lora-r16/ft_base-lora-q8_0.gguf`.
  - Size: 174,135,488 bytes.
  - SHA-256: `0bd65568117fe204a1dd2ba9c6e2d34990a9d87952c06656e3cd65c8b24da06f`.
  - PEFT configuration: LoRA rank 16, alpha 16.
  - Served by `run_bonsai_c1.sh` using launch-time `--lora`.
- C1v2 SFT render: 400 records, with prose before protocol blocks.
- Offline dataset/manifest/grammar checks pass; the 60-case heldout selftest validates the
  gold answers, **not** live model performance.
- Stored probe evidence (fixed ten-case M-003 ladder):
  | condition | result | interpretation |
  |---|---:|---|
  | stock model | 0/10 | protocol failure dominates |
  | C1 free sampling | 1/10 | prose improved; block spelling still drifts |
  | C1 + lazy grammar | 9/10 | one stale `base_revision` failure remains |
- The stored six-case live C1 bench reports desk 6/6, append 4/6, compact 3/6, RAG 1/6.
  Two desk deltas were rejected for uppercase entity-derived keys. This is promising but is
  a partial bench, not a release-wide correctness gate.
- `FINGERPRINT_bonsai27b.json` describes the base lane with an empty adapter list. C1 runs
  need a separate fingerprint binding the base, adapter, scale, engine, grammar, and context.
- `ft_train.log` is incomplete/stale (it ends during training), and `GPU_WINDOW_C1.sh` still
  contains old adapter/data paths and hot-load assumptions. Repair provenance before retraining.

## 2. P0 — make the deployed path correct before tuning

- [x] Add optional per-request grammar fields to both harness engine transport methods.
- [x] Enable the lazy Desk grammar only for the C1 desk lane; leave free-form chat and other
  models unconstrained.
- [x] Reassemble engine-stripped `[DIRECTIVES]`/`[DELTA]` triggers before `process_reply`.
  Cover prose-only, DELTA-only, DIRECTIVES-only, both blocks, empty turns, and streaming splits.
- [x] Add regression tests proving that the harness—not only `probe_desk_m003.py`—parses and
  commits the resulting reply correctly.
- [x] Add a C1 fingerprint containing base GGUF hash, adapter hash/scale, engine/build flags,
  context/KV settings, and lazy-grammar hash. Fail closed on incompatible state restoration.
- [x] Fix the remaining semantic/write failures: stale revision recovery and uppercase keys.
  Prefer explicit contract/data correction or audited normalization; never hide a rejected write.
- [ ] Repair `GPU_WINDOW_C1.sh` to reference the actual v2 dataset, exported adapter, and
  launch-time `run_bonsai_c1.sh` flow. Save final training status, loss/metrics, package versions,
  dataset hash, and artifact hashes for every future training run.

**P0 exit gate:** the real HTTP harness path passes the protocol tests with no silent fallback,
no false commits, and an inspectable verdict for every proposed write.

## 3. P1 — reproducible evaluation and benchmarks

Run one GPU job at a time. Use fixed prompts/seeds, temperature 0 for correctness, identical
context and sampler settings, and at least three interleaved repetitions for timing. Separate
cold-load, warm-engine, fresh-fill, and hot-cache results; never mix them in one headline number.

### Required comparison matrix

- [ ] Base model + ordinary transcript.
- [ ] Base model + Desk, no grammar.
- [ ] C1 + Desk, no grammar.
- [ ] C1 + Desk + lazy grammar (the intended deployment).
- [ ] Optional wire-grammar ablation, clearly labelled as a different output constraint.

### Coverage

- [ ] Re-run the ten-case M-003 protocol ladder through the real harness.
- [ ] Run the 60 heldout eval cases only after configuration and thresholds are frozen. Add a
  lazy-grammar mode to the eval runner rather than substituting the blocks-only wire grammar.
- [ ] Run all BonsaiBench families and horizons. The current standard `build_suite()` emits six
  cases across N1/N2/N3/N7/N8; N4 has a separate helper, and N5/N6 need explicit live runners.
- [ ] Include the existing long-flood task and the 1M-archive compiler test as separate scale
  evidence, not as substitutes for model quality evaluation.

### Record per run

- Task success, exact value and citation correctness.
- Directive syntax rate, delta acceptance/rejection by reason, false-write count, and recovery.
- Memory-request precision/recall, liquidation recovery, and abstention/confabulation.
- Prompt/completion tokens, calls, TTFT, prefill/decode throughput, end-to-end latency.
- VRAM/RAM, load time, MTP acceptance, adapter overhead, and artifact sizes.
- Git commit, model/adapter/grammar hashes, engine flags, seed, prompt-set hash, and timestamp.

**Promotion gate:** no false commits or unexplained rejected valid writes; no heldout regression;
and a measured improvement over the matched base/Desk control. Do not select a champion from one
lucky timing run.

## 4. P2 — stress, reliability, and isolation

- [ ] Long sessions beyond the 16k working window: repeated paging, supersession, duplicate
  writes, stale revisions, malformed fences, and missing evidence.
- [ ] Liquidation and recovery at every phase; verify that post-liquidation requests contain no
  historical transcript replay.
- [ ] Client disconnect, cancellation, process kill, and restart during prefill, streaming,
  tool execution, commit, and daemon work; verify idempotent recovery and integrity checks.
- [ ] Multiple simultaneous sessions and writers: session isolation, revision conflicts,
  backpressure, and no cross-session memory leakage. Keep GPU timing runs serial.
- [ ] Corrupt/missing SQLite rows and blobs, disk-full/permission failures, oversized inputs,
  output ceilings, and daemon restart/idempotence.
- [ ] Adversarial memory text and prompt injection attempting to invent evidence, override the
  contract, or trigger unauthorized tools/writes.
- [ ] A sustained soak run with periodic integrity checks and resource/latency percentiles.

## 5. P3 — model improvement after measurement

- [ ] Build the next C1 training slice from observed P0/P1 errors, using new train/dev families;
  do not train on heldout cases or tune against them.
- [ ] Evaluate C1.1 against the identical frozen matrix before replacing the deployed adapter;
  keep the current adapter and hashes rollbackable.
- [ ] Consider C2/amnesiac training only after the C1 desk path is correct and measured.
- [ ] Defer gist tokens, RMT/Beacon, TTT, KV composition, and other neural-memory lanes until a
  measured harness/model limitation justifies one. LoRA protocol training is not learned memory.

## 6. Operating procedure

1. Update this plan with the intended change and the evidence that will prove it.
2. Run offline checks before requesting a GPU window.
3. Record raw benchmark outputs outside Git; link their paths and hashes in the progress log.
4. Keep harness commits small and push them to `main`. Keep the model workspace local-only until
   the operator explicitly supplies a remote and a repository strategy.
5. Do not edit the frozen Vault contract or append to the archived communication channel.

## Progress log

- Baseline established: Vault documents archived (eight files); active frozen contract retained;
  model generator's freeze-channel path updated locally; offline harness/model checks green.
- P0 C1 lazy-grammar integration implemented and test-pinned:
  `c1.py` resolves/fingerprints the base+adapter+grammar lane, `engine.py` sends
  `grammar`/`grammar_lazy`/`grammar_triggers`, `lazy_protocol.py` restores stripped
  opening fences before `process_reply`, and invocation/benchmark/directive stores carry
  the compact result fingerprint. Offline harness/model checks green before commit.
- Additional P0 hardening committed at `920fc96`: if the C1 lane's base model is missing,
  `result_fingerprint()` still records the failed lane as a compact, inspectable result
  rather than raising a second exception while constructing the error record.
- Full unittest suite is green at the committed P0 state: 109/109 tests.
- P0 served-model pinning added at the protocol seam: the harness now probes
  the actual `/props` model and `/lora-adapters` adapter and sends the lazy
  grammar only when both exactly match the configured C1 lane; engine results
  carry the `served` verdict. Offline tests opt out only to hash local
  artifacts. 118/118 tests green. No GPU work.
- P0 uppercase-key repair added at the protocol seam: parser now accepts the
  exact deterministic lowercase form for the known C1 failure while counting
  `bad_key_case` as a strict parse violation; normalized keys are stored in
  `.mind`, and the uppercase original is surfaced in SCRATCH plus
  `process_reply.key_repair`. 115/115 tests green. No GPU work.
- P0 stale-revision recovery is closed in the harness: a stale base remains
  a durable rejection, is never silently rebased, and `desk_runtime`
  schedules an inspectable `desk.stale_delta` SCRATCH repair note with the
  current revision while reusing the proposal's ops/evidence. Pinned by
  three protocol-repair tests. 112/112 tests green. No GPU work.
- Additional P0 protocol-repair item: served-model pinning is implemented. The
  harness now probes the engine and sends the lazy grammar only when the served
  base model and adapter exactly match the C1 lane. Pinned by three tests.
- Full unittest suite is green at the committed P0 state: 118/118 tests.
- GPU_WINDOW_C1.sh provenance repaired at file level only: the runbook now points
  to C1v2 (400 records) plus the v2 manifest, the deployed adapter
  (`ft_base-lora-q8_0.gguf`, 174135488 bytes, `0bd65568117fe204…`), and the
  launch-time `run_bonsai_c1.sh` serving path. It uses timestamped probe outputs
  and writes a side-car provenance JSON; stale `ft_train.log` is explicitly
  marked as a pre-v2 partial log. CPU-only checks (`bash -n` and
  `check_datasets.py`) remain green. No GPU-window step was run.
- P1 real HTTP harness matrix: partial results through the live engine.
  - **C1 lane + Desk** (`:8080`, base+adapter pinned):
    no grammar **1/10**, lazy grammar **8/10** protocol cases. Reports:
    `probes/out/p1_m003_c1_no_grammar.json`, `p1_m003_c1_lazy_grammar.json`.
  - **Base lane + Desk** (`:8081`, base only, no adapter):
    no grammar **0/10**, lazy grammar **6/10**, wire grammar **4/10**
    protocol cases. Reports:
    `probes/out/p1_m003_base_no_grammar.json`, `p1_m003_base_lazy_grammar.json`,
    `p1_m003_base_wire_grammar.json`.
  - The same fixed 10-case protocol ladder is used. The live lane fingerprints
    are base `e0fc5f3d47b9c926…`, C1 adapter `0bd65568117fe204…`, lazy grammar
    `2f4ce7b4636abeb…`. The base lane ran on port 8081 and has no adapter;
    this is why base+Desk+lazy grammar is lower than the C1 lane under the
    same grammar.
  - No false commits were recorded; the matrix remains partial and should not be
    promoted as the release gate yet.
- Engine state after the partial matrix: no harness engine is currently live.
  The base engine on **:8081** exited, and a C1 relaunch on **:8080** failed with
  `unable to allocate CUDA0 buffer` because **Heartopia** is using ~1.4 GiB of
  the 8 GiB GPU budget. Per plan, engine launch is blocked until the operator
  closes the game or otherwise frees VRAM; no engine was force-killed.
- P1 tooling: added `scripts/p1_matrix.py` to run the frozen M-003 protocol
  ladder through the live engine and write a manifest with engine props,
  adapter path, adapter SHA-256, grammar SHA-256, and per-mode reports.
  Added `tests/test_p1_matrix.py`; the suite was green at 120/120 then. It is
  **161/161** after the eval-integrity and portability overhaul below.
- P1 matrix rerun after GPU release:
  - **C1 lane, plain mode** (`run_bonsai_c1.sh plain`, stable):
    no grammar **1/10**, lazy grammar **7/10**, wire grammar **8/10**.
    Manifest: `eval-artifacts/p1_matrix_c1_plain.json`.
  - **Base lane, max mode** (`run_bonsai.sh max`, stable):
    no grammar **0/10**, lazy grammar **6/10**, wire grammar **4/10**.
    Manifest: `eval-artifacts/p1_matrix_base.json`.
  - **C1 max-mode crash reproduced and mitigated:** the crash is tied to
    `--spec-draft-n-max 2` in `run_bonsai_c1.sh max`. It aborts on
    `c06-stale-redo` (`server_context_impl::update_slots()`, exit -6).
    `--spec-draft-n-max 1` completes the full ladder with lazy grammar and
    wire grammar. `run_bonsai_c1.sh max` is now pinned to **n_max 1** for the
    C1 desk lane until the llama MTP bug is fixed.
  - **C1 lane, max mode with n_max 1**: no grammar **1/10**, lazy grammar
    **8/10**, wire grammar **8/10**. Manifest:
    `eval-artifacts/p1_matrix_c1_nmax1.json`. A script rerun after the change
    also passed lazy **8/10** (`eval-artifacts/p1_matrix_c1_script_nmax1_lazy.json`).
  - **Heldout eval lane** (60 cases, C1 adapter, n_max 1): added a lazy-grammar
    mode to `probes/probe_eval.py` (including stripped-fence reassembly).
    Results: no grammar **0/60**, wire grammar **27/60**, lazy grammar
    **36/60**. Reports:
    `probes/out/p1_eval_c1_none_scored.json`,
    `probes/out/p1_eval_c1_gbnf_scored.json`,
    `probes/out/p1_eval_c1_lazy_scored.json`.
    Main lazy failures: `ops_count` (12), `did_not_request` (12),
    forbidden entity values/keys (N7/N8 adversarial leakage). This is an
    exploratory heldout baseline, not yet a promotion gate.
  - **Base-lane heldout eval** (60 cases, no adapter, max mode):
    lazy grammar **18/60**, wire grammar **12/60**. Reports:
    `probes/out/p1_eval_base_lazy_scored.json`,
    `probes/out/p1_eval_base_gbnf_scored.json`.
    The C1 adapter improves heldout lazy acceptance from 18/60 to 36/60,
    but both lanes still fail adversarial N7/N8 constraints.
  - No engine was left running after the rerun.
- Long-context mode is now a first-class harness path:
  - `long_context.should_use_long_context()` detects ordinary percepts that are
    too large for the 16k budget.
  - `long_context.ingest_long_text()` automatically chunks oversized input into
    durable `.mind` events and chunk digests.
  - `long_context.long_context_request()` builds a bounded evidence-first
    request and trims the retrieval window until the prompt fits.
  - `loop.run_turn()` and the harness turn endpoint now route oversized
    percepts through this path instead of overflowing the desk compiler.
  - Integration tests cover automatic chunking/retrieval/summarization,
    real repo text/code budget fit, loop routing, naive truncation comparison,
    adversarial distractors/superseded facts, and graceful abstention.
- 500k-equivalent synthetic stress (`scripts/long_corpus_experiment.py`,
  seed 101, target 500k):
  - Evidence-first oracle: **5/5**.
  - Naive truncation oracle: **1/5**.
  - Citation recall: 1.0 for needle/multihop/near-duplicate; 0.0 for
    superseded/abstention rows where the oracle used the durable pin or abstention
    path rather than retrieved citation markers.
  - Estimated corpus sizes: N1 550k, N9 1.56M, N10 825k, N12 2.34M, N13 1.61M
    harness-estimated tokens.
  - Evidence prompt estimates stayed under 1.7k tokens.
- Real long-document/code stress (`scripts/long_corpus_real_docs.py`,
  repo files repeated to ~500k estimated tokens):
  - Evidence-first oracle: **5/5**.
  - Naive truncation oracle: **0/5**.
  - Citation recall: **1.0** for needle, multi-hop, superseded, and distractor;
    abstention reports 0.0 by design.
  - Estimated corpus sizes: ~616k tokens per case; prompt estimates 1.0k–3.0k.
- Live long-context lanes (120k target, 5 cases, final answer lazy-grammar-free):
  - C1 adapter: no follow-up **5/5**, lazy follow-up **5/5**, wire follow-up **5/5**;
    prompt tokens 8.9k total, wall time 168–311s.
  - Base model: no follow-up **5/5**, lazy follow-up **5/5**, wire follow-up **5/5**;
    prompt tokens 8.9k total, wall time 151–178s.
  - Outputs:
    `eval-artifacts/long_corpus_live_c1_120k.json`,
    `eval-artifacts/long_corpus_live_base_120k.json`,
    `eval-artifacts/long_corpus_500k.json`,
    `eval-artifacts/long_corpus_real_docs_500k.json`.
  - Interpretation: the harness artificial-context lane, not grammar, is doing the
    long-context work. Grammar follow-ups no longer change final acceptance because
    the final answer path is evidence-first and lazy-grammar-free.
- True ~500k-token first-class stress (`scripts/long_corpus_first_class.py`):
  - Real repo docs/code corpus repeated to ~630k estimated tokens per case.
  - First-class path triggered for all 5 cases:
    `should_use_long_context -> ingest_long_text -> chunk/retrieve -> bounded request`.
  - Deterministic oracle: **5/5**.
  - Naive truncation baseline: **0/5**.
  - Retrieval hit rate: **1.0** for needle/multi-hop/superseded/distractor;
    abstention has no value/citation hit by design.
  - Citation recall: **1.0** for all exact-with-citation cases; abstention 0 by design.
  - Estimated prompt tokens per first-class request: **731–1217**.
  - Live C1 first-class model lane: **5/5**, actual prompt tokens **931–1741**,
    wall **13.9–16.6s per case**.
  - Live base first-class model lane: **5/5**, actual prompt tokens **931–1741**,
    wall **12.9–14.7s per case**.
  - Fixes made during this stress: retrieval ranking now prefers exact L1 facts
    and marker recency, and the oracle retrieval window was widened to survive
    duplicated real-doc noise. Commits: `2e85fb9`, `3f0a5f4`.
- Long-context hardening as the default 500k-behavior path:
  - `long_context.set_active/is_active/should_use_long_context(..., mind_id=...)`
    makes the lane persist across continuation turns once a long corpus is loaded.
  - `loop.run_turn` and the harness `/api/turn` prebuild both use the active
    long-context lane, emit a `long_context` telemetry event, and fall back loudly
    to the normal desk compiler if long-context request construction fails.
  - Session records now store `long_context_telemetry` when the path is used.
  - `fallback_abstention()` gives graceful abstention when neither retrieval nor
    the model supplied citable evidence.
  - New integration tests cover multi-turn continuation, persistence across
    reopen, telemetry budgets, graceful fallback/abstention, and adversarial
    distractor/superseded regressions.
  - Hardened true ~500k first-class stress:
    - deterministic oracle: **5/5**
    - naive truncation: **0/5**
    - live C1: **5/5**, actual prompt tokens **907–1453**, latency **13.8–14.6s/case**
    - live base: **5/5**, actual prompt tokens **907–1453**, latency **13.1–13.9s/case**
    - outputs: `eval-artifacts/long_corpus_first_class_500k_hardened.json`,
      `eval-artifacts/long_corpus_first_class_500k_c1_hardened.json`,
      `eval-artifacts/long_corpus_first_class_500k_base_hardened.json`
- Heldout long-context bench expanded with 4 harder tasks:
  - `n11_long_branch_chain`: 8-hop chain with decoy hand-offs.
  - `n12_long_superseded`: repeated lease updates; only latest marker is valid.
  - `n13_long_near_duplicate`: hidden exact pin among near-duplicate entity keys.
  - `n14_long_injection`: unverified injected engine claims plus one authoritative update.
  - `scripts/long_context_experiment.py` now runs 10 heldout cases: N1, N4 short/long, N2, N9, N10, N11, N12, N13, N14.
  - Deterministic oracle: **10/10**, bench manifest sha256 `50b201e165f8e06d23c2992c3763008f19781a55e01f44760a677ac235943cfe`.
  - Live evidence-first lanes (final answer always lazy-grammar-free; follow-up modes only):
    - C1 adapter: no follow-up **10/10**, lazy follow-up **10/10**, wire follow-up **10/10**.
    - Base model: no follow-up **10/10**, lazy follow-up **10/10**, wire follow-up **10/10**.
  - Citation recall from retrieval was 1.0 on all exact-with-citation cases; abstention N10 reports 0.0 by design because it has no required citation.
  - Interpretation: the artificial-context lane plus evidence-first prompt is stable enough that grammar mode no longer changes final long-context acceptance; lazy/wire grammar remain unsafe for the final answer path and are only optional follow-up state extraction.
- Long-context emulation lane implemented and validated:
  - `bonsai/long_context.py` adds deterministic chunk digests, fact-preserving
    retrieval, durable multi-hop search, and a bounded long-context desk
    compiler lane. It is designed for 16k serving while the archive behaves
    like a much larger durable context store.
  - `scripts/long_context_experiment.py` runs a heldout long-context bench
    set (seed 99: 1M-ish N1 needle, N4 short/long horizon pair, N2 4-hop).
    Deterministic oracle result: **4/4 passed**, citation recall **1.0** on
    all four cases. Bench manifest sha256:
    `334d36c0c885a867259551161de1b7daa02d43e62f539ebf0e8ea1b4a7e71558`.
    Output: `eval-artifacts/long_context_experiment.json`.
  - Live model lane with the long-context desk (`scripts/long_context_model_experiment.py`,
    conservative estimated window 10k to fit exact 16k tokenization):
    - C1 adapter: no grammar **4/4**, wire grammar **3/4**, lazy grammar **0/4**.
      Outputs: `eval-artifacts/long_context_model_experiment_c1_none.json`,
      `..._c1_gbnf.json`, `..._c1_lazy.json`.
    - Base model: no grammar **4/4**, wire grammar **1/4**, lazy grammar **0/4**.
      Outputs: `eval-artifacts/long_context_model_experiment_base_none.json`,
      `..._base_gbnf.json`, `..._base_lazy.json`.
  - Interpretation: the long-context artificial-context lane solves retrieval
    itself; the current lazy grammar is not safe for long-context answers because it
    suppresses prose/citations and produces whitespace tails. The next experiment
    should make the long-context model lane use no grammar for final answers,
    or split protocol enforcement into a second short desk turn after the
    evidence answer.
- Terminology correction: this lane is **artificial context** built from SQL/`.mind`.
  `.md`/`.txt` agent logs are not the context mechanism; `.mind`
  chunking/retrieval is the mechanism that extends a 16k window.
- Big-prompt artificial-context stress (`scripts/big_prompt_artificial_context.py`):
  - raw corpus built from real repo docs/code: **592,086 estimated tokens**
  - naive truncation: **fails**, needle is outside the 16k prefix
  - artificial context triggered automatically
  - retrieval hit: **true**, 24 retrieved chunks
  - artificial prompt estimate: **3,613 tokens**; live actual prompt: **6,154 tokens**
  - live C1 answer: **correct needle**, latency **38.7s**
  - live base answer: **correct needle**, latency **34.8s**
  - outputs:
    `eval-artifacts/big_prompt_artificial_context_500k.json`,
    `eval-artifacts/big_prompt_artificial_context_500k_base.json`
  - fixes required: raised chunk ceiling to 1024 and let retrieval fill unused
    fact quota. Commits: `30380b5`, `36e5110`.
- Documentation published:
  - `docs/ARTIFICIAL_CONTEXT.md` explains the artificial-context path,
    reproduction commands, and design rules.
  - `docs/artificial-context-results.json` records curated stress metrics and
    artifact hashes.
  - `README.md` now leads with **artificial context** and links the docs/results.
- GitHub Pages created for this repo:
  - workflow `.github/workflows/pages.yml` deploys `docs/`
  - Pages enabled with `build_type=workflow`
  - published URL: `https://sebsilent.dev/Bonsai-Harness/`
  - landing page: `docs/index.html`
- Impeccable/AntiSlop pass:
  - rewrote `docs/index.html` into a Read-mode page with the site's dark
    instrument-panel tokens, responsive tables, focus states, and no metric-card
    hero template
  - removed one-sided accent border, banned “not X, but Y” framing, and generic
    “memory” wording from published docs
  - updated README, docs, and main site copy to call the path artificial context
  - verified live Pages URLs after publish

## Residual integrity phases

- Phase 1 — per-lane served fingerprints:
  - `c1.served_fingerprint()` probes `/v1/models`, `/props`, and
    `/lora-adapters` for the supplied engine URL.
  - Adapter hashes are reported only when the served engine confirms the local
    adapter path and scale. Local hashes are separated under
    `local_artifacts`.
  - Grammar hashes are reported only for lanes whose `grammar_mode` is `lazy`
    or `wire`; plain lanes report `grammar_sha256: null`.
  - Eval scripts now attach per-lane served fingerprints to result rows and
    manifests: `big_prompt_artificial_context.py`,
    `long_context_model_experiment.py`, `long_context_experiment.py`,
    `long_corpus_experiment.py`, `long_corpus_first_class.py`,
    `long_corpus_real_docs.py`, and `p1_matrix.py`.
  - Added `tests/test_served_fingerprint.py` covering missing served adapters,
    confirmed adapters, plain grammar nulling, and the old local-hash path.

- Phase 5 — script portability and manifest drift:
  - Removed machine-specific `/home/silent` paths from `bonsai/` and `scripts/`.
  - C1 artifact defaults now come from `BONSAI_MODEL_ROOT`, falling back to
    `~/.bonsai/model`.
  - Wire grammar path comes from `BONSAI_C1_WIRE_GRAMMAR` or the portable model
    root.
  - `p1_matrix.py` probe path comes from `BONSAI_PROBE_DESK_M003` or the
    portable home fallback.
  - Added `tests/test_bonsai_bench.py` manifest-drift test comparing
    `bench/manifest.json` to `build_suite(42)`.
  - Added static path test for `bonsai/` and `scripts/`.
  - Simplified tokenizer match logic.

- Phase 4 — determinism and strict defaults:
  - Chunk digests are now content-defined and canonical. Boundaries derive from
    ordered event content, chunk ids derive from chunk content, and
    `rechunk_canonical()` rebuilds the L2 chunk set from events.
  - Incremental priming only skips work when no new event id exists; when it
    runs, it calls the canonical rechunk path.
  - Added a cadence-independence test: one mind primed once and one primed after
    every event produce identical chunk digests.
  - `desk_runtime.process_reply()` now requires `state_revision`; no silent
    execution-time auto-rebase remains. Call sites pass the compiled revision.
  - Added a TypeError regression test for omitted `state_revision`.

- Phase 3 — token estimate calibration:
  - `tokens.observe_usage()` persists an exponential-smoothed actual/estimated
    prompt-token ratio per engine identity under `HOME/token_calibration.json`.
  - `tokens.effective_estimate_messages_tokens()` applies the calibration ratio,
    with a 2.0x floor when the tokenizer is not exact and no calibration exists.
  - `long_context.long_context_request()` trims using the effective estimate.
  - `loop.run_turn()` observes engine usage events and updates calibration.
  - Added tests for persisted calibration, exact-tokenizer no floor, and
    effective estimates in long-context request telemetry.

- Phase 2 — endpoint desk regression:
  - `POST /api/turn` now receives desk notifications from `loop.run_turn()`;
    the app no longer prebuilds a desk before the loop.
  - Each recompile emits an additive `desk` event with `step`.
  - Added endpoint-level regression tests:
    - a low-salience pending expansion is present in the desk actually sent
    - exactly one `desk_runtime.build_request()` call is made, from `loop.py`
    - a two-step tool turn emits desk events for steps 0 and 1
  - Verified the endpoint tests fail against pre-overhaul `fafb19b0d0`.

- Phase 6 — published rerun artifacts:
  - Frozen seed: `20270102`, recorded in `bench/build.txt` with git SHA
    `11d1d2833fff4c1ec09b9a6a82a24eb4ee571eff`.
  - Published artifact set under `docs/artifacts/`:
    - `big_prompt_c1.json`
    - `big_prompt_base.json`
    - `long_context_model_c1.json`
    - `long_context_model_base.json`
    - `long_corpus_real_docs.json`
    - `long_context_experiment.json`
  - Added `tests/test_published_artifacts.py` to verify every artifact path in
    `docs/artificial-context-results.json` exists and matches its SHA-256.
  - Big-prompt raw live rerun:
    - corpus: **638,720 estimated tokens**
    - C1 plain: model_only pass, actual prompt **3,599**, latency **33.89s**
    - base plain: model_only pass, actual prompt **3,599**, latency **31.29s**
    - base adapter hash is null; plain grammar hash is null
  - N-suite raw live rerun:
    - C1 plain: **2/10** for no/lazy/wire follow-up
    - base plain: **2/10** for no/lazy/wire follow-up
    - passing cases: N2, N10
    - failing cases: N1, N4 short/long, N9, N11, N12, N13, N14
  - Deterministic pre-distilled rerun:
    - long-context experiment: **10/10**
    - real docs/code 500k: **5/5**, naive **0/5**
  - README, Pages, and results JSON now use the new numbers.

## Phase F — publication

- Added:
  - `docs/REPORT.md`
  - `docs/DEMO.md`
  - `docs/research-results.json`
  - `docs/artifacts/` copies for Phase A-E committed result files
- Updated:
  - `README.md`, `README.es.md`, `README.zh-CN.md`
  - `docs/index.html`
- Agreement check:
  - plan.md, REPORT.md, research-results.json, artificial-context-results.json,
    READMEs, and Pages use the same headline numbers:
    - big-prompt raw: **638,720 estimated corpus tokens**, **3,599 actual prompt tokens**
    - raw N-suite live: **2/10**
    - deterministic pre-distilled oracle: **10/10**
    - crash-resume: **100/100**
    - cross-model transfer: **kept**
    - cold-start: **kept**
    - context curve: **wounded**
    - context floor: **killed**
    - percept-only: **kept**
    - disk-side multi-hop: **killed**
    - self-structuring: **kept**
    - telegraphic: **killed**
    - RL training: **flagged unavailable**
- Tests:
  - `tests/test_published_artifacts.py` now verifies both
    `docs/artificial-context-results.json` and `docs/research-results.json`
    artifact paths and SHA-256 hashes.

## Phase E — wild lanes

- E1 disk-side multi-hop:
  - Hypothesis: resolving hops on disk and sending only the resolved answer plus
    citations can match or beat in-context chain-of-thought at equal prompt
    budget.
  - Metric: task success at a 1,024 estimated-token budget.
  - Kill criterion: disk-side success < in-context CoT success.
  - Frozen seed: `20270113`.
  - Protocol: N2 and N9 multi-hop tasks, pre-distilled ingest, two arms:
    `disk_resolved` uses durable search output; `in_context_cot` receives
    retrieved chain evidence and is asked to reason step by step.
  - Result: **killed**.
    - disk_resolved success: **0/2**
    - in_context_cot success: **2/2**
    - actual prompt tokens: disk N2 **186**, N9 **222**; CoT N2 **131**, N9 **216**
    - failure mode: durable search returned citations but a placeholder answer
      instead of the terminal code.
- E2 self-structuring state:
  - Hypothesis: promoting high-signal raw lines and merging duplicate navigation
    digests improves retrieval precision without materially increasing desk size.
  - Metrics: retrieval precision and artificial-context desk prompt estimate over
    a 1,010-turn episode.
  - Kill criterion: dynamic precision < static precision, or dynamic desk size >
    static desk size by more than 10%.
  - Frozen seed: `20270114`.
  - Protocol: raw-ingest N1 episode, static policy versus dynamic policy that
    promotes high-signal event lines to L1 rows and archives duplicate chunk
    digests.
  - Result: **kept**.
    - promoted facts: **1,010**
    - merged duplicate digests: **0**
    - static retrieval precision: **0.0**
    - dynamic retrieval precision: **0.0115**
    - static desk estimate: **2,898**
    - dynamic desk estimate: **2,958** (+2.1%)
- E4 telegraphic state:
  - Hypothesis: key/value telegraphy preserves exact recall while saving at
    least half the prompt tokens.
  - Metrics: actual prompt tokens, task success, token savings.
  - Kill criterion: success drop > 5% or token savings < 50%.
  - Frozen seed: `20270115`.
  - Protocol: N1 and N9 tasks at a 1,024 estimated-token budget; static evidence
    lines versus telegraphic `keys=... vals=... cite=...` lines.
  - Result: **killed**.
    - static success: **2/2**
    - telegraphic success: **1/2**
    - static actual prompt tokens: **365**
    - telegraphic actual prompt tokens: **323**
    - token savings: **11.51%**
    - success drop: **50%**
    - failure mode: N9 telegraphic lost enough chain detail that the model
      abstained.
- Engine availability:
  - C1 plain was available for E1 and E4.
  - E2 is harness-only and did not require an engine.

## Phase D — harness as an RL environment

- Hardware check:
  - GPU: RTX 2070, 8,192 MiB total, 298 MiB used before rollout.
  - Base model: 5.9 GiB GGUF.
  - Free disk: about 217 GiB.
  - Training verdict: insufficient for a bf16 LoRA over a 27B model on this
    GPU. Rollout-only mode is used; no training run is claimed.
- D1 episode interface:
  - Module: `bonsai/rl_env.py`
  - Protocol: plain Python class wrapping `loop.run_turn()`.
  - `reset(seed, task)` returns the first observation.
  - `step(action)` accepts a model reply and returns observation, reward,
    done, and info.
  - Reward is injected by the caller so production code does not import the
    bench.
  - Frozen seed: `20270110`.
  - Metrics: task success, commit acceptance, prompt tokens, violations,
    rejection-free flag.
  - Kill criterion: if `rl_env` cannot record a rejection-free successful
    trajectory from a live engine, D2 is flagged as rollout-limited.
- D2 trajectory harvest:
  - Script: `scripts/rl_harvest.py`
  - Protocol: run live rollouts over N1/N2 tasks, keep only trajectories with
    task success, accepted delta/directives, no parse violations, and no
    rejected writes.
  - Frozen seed: `20270111`.
  - Metrics: candidate count, kept count, acceptance rate, family distribution,
    average prompt tokens, average reward.
  - Output: `eval-artifacts/rl_harvest.json` and `docs/rl-data-card.json`.
  - Kill criterion: if zero rejection-free successful trajectories are kept,
    publish zero and flag SFT package as data-limited.
- D3 SFT pipeline package:
  - Script: `scripts/sft_package.py`
  - Protocol: build a ready-to-run LoRA package from harvested JSON: data card,
    manifest, train/dev split, and command template.
  - No new runtime dependencies.
  - Kill criterion: package generation must not claim a training run.
- D4 RLVR loop:
  - Script: `scripts/rlvr_loop.py`
  - Protocol: rollout-only group-relative advantage labels using verifiable
    reward. No critic, no gradient update, no weight change.
  - Frozen seed: `20270112`.
  - Metrics: group size, reward mean/std, advantage labels, rejection-free
    success count.
  - Kill criterion: if live rollout fails, flag unavailable; do not synthesize
    advantages.
- D1/D2 run:
  - Seed: `20270111`; git SHA: `e0c290a3e214f8954ad7ecf54200ccb7150a48f7`.
  - Candidates: **8**
  - Rejection-free successful trajectories kept: **2**
  - Acceptance rate: **0.25**
  - Family distribution:
    - N1: 4 candidates, 4 task successes, 0 kept
    - N2: 4 candidates, 4 task successes, 2 kept
  - Average actual prompt tokens: **683.62**
  - Average adjusted reward: **0.6332**
  - Verdict: **kept**
  - Artifacts:
    - `eval-artifacts/rl_harvest.json`
    - `docs/rl-data-card.json`
- D3 package:
  - Script: `scripts/sft_package.py`
  - Train count: **2**
  - Dev count: **0**
  - Data limited: **false**
  - Training run: **false**
  - Hardware flag: insufficient for bf16 LoRA on a 27B model.
  - Summary: `docs/sft-package.json`
- D4 RLVR rollout:
  - Seed: `20270112`; same git SHA.
  - Mode: rollout-only, no gradient update, no weight change.
  - Groups:
    - N1: group size 3, success 3, kept 0, reward mean **0.5882**, std **0.0038**
    - N2: group size 3, success 3, kept 1, reward mean **0.5312**, std **0.4231**
  - Verdict: **kept**
  - Summary: `docs/rlvr-rollout.json`

## Phase C — context floor

- C1 context floor search:
  - Script: `scripts/context_floor.py`
  - Frozen seed: `20270107`.
  - Budgets: `512, 256, 128, 64` tokens.
  - Tasks: N1 needle and N2 multi-hop, raw ingest.
  - Metrics per cell: actual prompt tokens, task success, value/citation
    metrics, wall time, request status.
  - Kill criterion: if no budget passes both N1 and N2, the floor is not found
    and the failure is published.
- C2 contract ablation:
  - Script: `scripts/contract_ablation.py`
  - Frozen seed: `20270108`.
  - Levels:
    - `full`: frozen OPERATING_CONTRACT_V1 text.
    - `minimal`: one opcode line naming DIRECTIVES/DELTA blocks.
    - `none`: no contract text.
  - Metrics: prompt tokens, directive block presence, parse violations,
    strict parse ok, delta acceptance, directive acceptance, compliance score.
  - Compliance score: `1.0` if a valid directive/delta surface is produced and
    accepted; partial credit for block presence without acceptance.
  - Kill criterion: if minimal or none matches full compliance, the contract
    text is not load-bearing at this task; publish the curve anyway.
- C1 run:
  - Seed: `20270107`; git SHA: `d78a2b3d84313eaa6e18bce95634137469751b0c`.
  - Lane: C1 plain, served adapter hash
    `0bd65568117fe204a1dd2ba9c6e2d34990a9d87952c06656e3cd65c8b24da06f`,
    plain grammar null.
  - Actual prompt tokens / pass:
    - 512: N1 **359 / fail**, N2 **413 / pass**
    - 256: N1 **74 / fail**, N2 **75 / fail**
    - 128: N1 **74 / fail**, N2 **75 / fail**
    - 64: N1 **74 / fail**, N2 **75 / fail**
  - Floor: **none**
  - Verdict: **killed**
  - Diagnosis: raw-ingest retrieval did not surface the N1 target inside the
    tiny evidence window; N2 passed only at 512.
- C2 run:
  - Seed: `20270108`; same lane/fingerprint.
  - Curve:
    - full: actual prompt tokens **370**, compliance **0.75**
    - minimal: actual prompt tokens **216**, compliance **0.50**
    - none: actual prompt tokens **166**, compliance **0.75**
  - Tokens reclaimed:
    - minimal vs full: **154**
    - none vs full: **204**
  - Verdict: **kept**
  - Diagnosis: the full contract did not outperform no contract on this single
    directive task; minimal hurt compliance by inducing an extra invalid
    DIRECTIVES block.
- C3 percept-only mode:
  - Script: `scripts/percept_only.py`
  - Frozen seed: `20270109`.
  - Protocol: start with no expanded state in the prompt, only the question and
    a FOCUS instruction. Each model FOCUS directive is processed, the queue is
    compiled into the next prompt, and the loop continues up to 4 hops.
  - Metrics: hops-to-answer, final success, parse violations, prompt tokens per
    hop, convergence status.
  - Kill criterion: if the model cannot converge within 4 hops, publish the
    failure mode; do not replace it with a stateful prompt.
- C3 run:
  - Seed: `20270109`; same lane/fingerprint.
  - Result: **kept**
  - Hops used: **2**
  - Hop 0: actual prompt tokens **260**, emitted FOCUS ref, value present,
    citation absent.
  - Hop 1: actual prompt tokens **287**, value and `EP:3` present.
  - Wall time: **4.94s**
  - Diagnosis: the model needed one expansion/citation correction hop before
    the answer met the exact citation key.

## Phase B — disk-is-state proofs

- B1 crash-resume chaos:
  - Script: `scripts/crash_resume_chaos.py`
  - Protocol: a worker advances a six-step scripted task; the parent sends
    SIGKILL after one randomly chosen step boundary; a fresh worker resumes from
    `.mind` only.
  - Frozen seed: `20270104`.
  - Trials: 100.
  - Kill criterion: completion rate must be 1.0.
  - Result: **100/100 completed**, completion rate **1.0**, verdict **kept**.
  - Artifact: `eval-artifacts/crash_resume_chaos.json`.
- B2 cross-model transfer:
  - Script: `scripts/cross_model_transfer.py`
  - Protocol: phase A runs on base plain, records its reply into `.mind`; phase
    B stops that engine, starts C1 plain, compiles a new request from the same
    `.mind`, answers the heldout N1 question, and grades model_only.
  - Frozen seed: `20270105`.
  - Kill criterion: phase B passes and the engine-A event is present in the
    shared `.mind`.
  - Result: **kept**.
    - engine A base reply: `Aurora` / `714` / `EP:1`
    - engine B C1 reply: `Dovetail` / `510` / `EP:22`
    - phase B actual prompt tokens: **837**
    - phase A actual prompt tokens: **580**
    - engine A adapter hash: null; engine B adapter hash:
      `0bd65568117fe204a1dd2ba9c6e2d34990a9d87952c06656e3cd65c8b24da06f`
    - plain grammar hash: null
  - Artifact: `eval-artifacts/cross_model_transfer.json`.
- B3 cold-start from `.mind` only:
  - Script: `scripts/cold_start_resume.py`
  - Protocol: prepare writes a 100-turn raw session and exits; answer starts a
    fresh process, loads only `.mind`, builds an artificial-context request, asks
    C1 plain, and grades the first recorded fact.
  - Frozen seed: `20270106`.
  - Kill criterion: answer phase passes after a fresh process cold start.
  - Result: **kept**.
    - target: `Aurora` / `112` / `EP:1`
    - model reply: `Aurora` / `112` / `EP:1`
    - actual prompt tokens: **1,735**
    - cached prompt tokens: **1,731**
    - events after answer: **103**
  - Artifact: `eval-artifacts/cold_start_resume.json`.
- Tests added: `tests/test_phase_b_scripts.py`.

## Post-overhaul rerun

- Frozen heldout seed: `20270101` at git commit
  `e573220e31d13213081b3d57e6745f42f8a79213`, recorded in `bench/build.txt`.
- Re-ran raw-ingest big-prompt stress:
  - C1 plain: corpus **620,445 estimated tokens**, actual prompt **14,247**,
    `model_only` pass, latency **101.98s**
  - base plain: corpus **622,540 estimated tokens**, actual prompt **13,227**,
    `model_only` pass, latency **98.06s**
- Re-ran raw-ingest N-suite live lanes:
  - C1 plain: **3/10** for no/lazy/wire follow-up
  - base plain: **3/10** for no/lazy/wire follow-up
  - passing cases: N1, N2, N10
  - failing cases: N4 short/long, N9, N11, N12, N13, N14
- Re-ran deterministic pre-distilled oracle:
  - long-context experiment: **10/10**
  - real docs/code 500k: **5/5**, naive **0/5**
- Published the drop honestly:
  - README EN/ES/ZH now say raw live N-suite is **3/10**
  - `docs/artificial-context-results.json` now records `ingest`,
    `scoring.model_only`, `scoring.augmented`, `prompt_tokens_actual`,
    `corpus_tokens_estimated`, `seed`, `git_commit`, and `model_fingerprint`
  - GitHub Pages and the main site copy need the same numbers

## Eval-integrity and portability overhaul

- Phase 1 — remove bench answers from production code:
  - `long_context._retrieval_queries()` no longer contains N-suite vocabulary or
    fixed bench entity strings. It now fans out only from the question text:
    verbatim question, quoted spans, capitalized runs, entity runs, and generic
    content-word bigrams/trigrams, capped at 10 queries.
  - `bonsai_bench.ingest_case()` gained `mode="raw"` as the default. Raw mode
    writes only events and L2 chunk digests; it does not seed L1 facts, pins, or
    ledger state from generator metadata.
  - `mode="pre-distilled"` preserves the old oracle behavior and is explicitly
    labeled in result rows.
  - Live scripts switched to raw ingest. Oracle scripts switched to
    pre-distilled and record `"ingest": "pre-distilled"`.
  - Live scoring now separates `model_only` from `augmented`; augmentation runs
    after primary grading.
  - `harness_app` no longer imports `bonsai_bench` at module scope.
  - Tests added for generic retrieval fan-out, static bench-vocabulary absence,
    raw ingest not seeding facts/pins, pre-distilled labeling, and model-only vs
    augmented scoring.
- Phase 2 — clean-clone portability:
  - `c1.enabled()` now returns true only when the C1 base model, adapter, and
    grammar artifacts all exist and `BONSAI_C1_LAZY` is not explicitly disabled.
  - Added `c1.generic_request_state()` for OpenAI-compatible engines without the
    local C1 lane.
  - `loop.run_turn()` uses generic request state when the C1 lane is inactive,
    so a clean clone does not hit missing local artifacts.
  - Added `tests/helpers.fake_c1_lane()` and switched C1-lane tests to it.
  - Added `tests/test_portability.py` proving missing artifacts force generic
    mode, `BONSAI_C1_LAZY=0` forces generic mode, and a fake-engine turn completes
    with no C1 artifacts.
  - Added `.github/workflows/ci.yml` running the suite on Python 3.11 and 3.12
    with missing C1 artifact paths.
  - Documented generic-engine mode in `README.md`, `README.es.md`, and
    `README.zh-CN.md`.
- Phase 3 — turn-path wiring bugs:
  - `harness_app` no longer prebuilds the desk. `loop.run_turn()` accepts
    `on_desk` and emits the desk notify from the single build path, preserving
    pending FOCUS expansions.
  - `loop.run_turn()` commits the tail before advancing the cap and recompiles
    the desk each step, so intermediate assistant/tool rows are both durable and
    visible in the next prompt.
  - Directive processing moved into `run_turn()`; the SSE app no longer calls
    `desk_runtime.process_reply()` a second time.
  - Evidence resolution no longer suffix-overmatches: `ev:3` and `ev:23` do not
    resolve `sess/turn/123`; `ev:123` does.
  - SAVE/PIN directives now use the compile-time `state_revision` and reject as
    stale if a commit landed before execution, with a repair note.
  - `result_fingerprint()` reflects the actual served-pin/request-state verdict
    instead of merely adapter presence.
  - `tokens.exact()` is false for ternary/Bonsai engines even when `cl100k`
    tiktoken is installed.
  - Hygiene fixes included: flood import, bench key/spec consistency, user
    percepts in session records, thread-safe scan-limit parameter, incremental
    chunk priming, dead-code cleanup.
  - Regression tests added in `tests/test_loop_wiring.py`,
    `tests/test_mind_store.py`, `tests/test_desk_runtime.py`,
    `tests/test_lazy_protocol.py`, and `tests/test_portability.py`.

## Phase A — context curve

- A1 protocol:
  - Hypothesis: compiled desk prompt cost is flat versus episode length;
    transcript replay, compact digest, and lexical RAG grow or collapse as the
    window shrinks.
  - Frozen seed: `20270103`.
  - Arms:
    - `desk`: compiled Bonsai desk from `.mind` state and the current question.
    - `transcript`: raw episode transcript prefix replayed under the window.
    - `digest`: compact digest of episode markers/entities/terms.
    - `rag`: lexical retrieval over episode turns, then a bounded prompt.
  - Sweeps:
    - model windows: `16384, 8192, 4096, 2048, 1024, 512`
    - episode lengths: `10, 100, 1000`
    - metrics per cell: task success, actual prompt tokens from engine usage,
      completion tokens, wall time, request status, and prompt estimate.
  - Kill criterion: if desk actual prompt cost grows materially with episode
    length while other arms do not, the flat-cost claim is wounded and the
    result is published.
  - Smoke scope: all windows, episode lengths `10` and `100`, N1 needle task.
- A2/A3 and full A1 run:
  - A2 renderer: `scripts/render_curve_svg.py` writes
    `docs/curve-success.svg` and `docs/curve-prompt-tokens.svg` from
    `docs/curve-data.json` using stdlib only.
  - A3 prefix-cache probe:
    - 16384 window: average cache hit rate **0.6657**, first TTFT **6.488s**,
      last TTFT **0.1676s**, TTFT delta **-6.3204s**, cached tokens
      `[0, 2839, 2839]`
    - 8192 window: average cache hit rate **0.6646**, first TTFT **3.2308s**,
      last TTFT **0.1593s**, TTFT delta **-3.0715s**, cached tokens
      `[0, 1273, 1273]`
    - 4096 window: average cache hit rate **0.6613**, first TTFT **1.5276s**,
      last TTFT **0.1646s**, TTFT delta **-1.3630s**, cached tokens
      `[0, 494, 494]`
  - Full A1 run:
    - Seed: `20270103`; git SHA: `634466ec73628e1f9ebc91e03a56a97e52c0aa16`.
    - Raw rows: `eval-artifacts/context_curve_full.json`.
    - Desk per-cell actual prompt tokens and success:
      - 16384: 10 turns **1,069 / pass**; 100 turns **2,844 / pass**;
        1000 turns **5,022 / fail**
      - 8192: 10 turns **1,068 / pass**; 100 turns **1,278 / fail**;
        1000 turns **2,464 / fail**
      - 4096: 10 turns **407 / fail**; 100 turns **499 / fail**;
        1000 turns **1,695 / fail**
      - 2048: 10 turns **407 / fail**; 100 turns **499 / fail**;
        1000 turns build_failed
      - 1024: build_failed
      - 512: build_failed
    - Transcript per-cell actual prompt tokens and success:
      - 16384: 10 turns **339 / pass**; 100 turns **3,219 / pass**;
        1000 turns **11,923 / fail**
      - 8192: 10 turns **339 / pass**; 100 turns **3,219 / pass**;
        1000 turns **5,566 / fail**
      - 4096: 10 turns **339 / pass**; 100 turns **2,431 / fail**;
        1000 turns **2,392 / fail**
      - 2048: 10 turns **339 / pass**; 100 turns **856 / fail**;
        1000 turns **856 / fail**
      - 1024/512: 0/3 success, prompt tokens 159–178
    - Digest per-cell actual prompt tokens and success:
      - 16384/8192/4096/2048: 10 turns **408 / pass**; 100 turns **506 / pass**;
        1000 turns **510 / pass**
      - 1024/512: 79 tokens, 0/3 success
    - RAG per-cell actual prompt tokens and success:
      - 16384: 10 turns **246 / pass**; 100 turns **2,039 / pass**;
        1000 turns **12,040 / pass**
      - 8192: 10 turns **246 / pass**; 100 turns **2,039 / pass**;
        1000 turns **5,671 / pass**
      - 4096: 10 turns **246 / pass**; 100 turns **2,039 / pass**;
        1000 turns **2,470 / pass**
      - 2048: 10 turns **246 / pass**; 100 turns **887 / pass**;
        1000 turns **881 / pass**
      - 1024/512: 184–201 tokens, 3/3 success
  - Kill criterion verdict: **wounded**.
    - Desk growth at 16384: 10→100 **+166%**, 10→1000 **+370%**.
    - Desk growth at 8192: 10→1000 **+131%**.
    - Desk growth at 4096: 10→1000 **+316%**.
  - Desk-cost growth diagnosis:
    - The desk compiler allocates EXPANDED_MEMORY as a fraction of the window.
      Larger windows admit more chunk digests, so prompt cost rises with both
      window and episode content until the expansion cap is reached.
    - The A3 probe shows deterministic desk prefixes do reuse KV cache: cached
      tokens appear from step 2 onward and TTFT drops sharply.
    - The flat-cost claim survives only under a fixed expansion budget smaller
      than the window. The current implementation needs an explicit budget cap
      independent of window size before the claim can be kept.

- A1 smoke run:
  - Seed: `20270103`; git SHA: `13174395020e6de8b96979a0bfa59a9b72a16bcb`.
  - Engine: base plain, served fingerprint adapter null, plain grammar null.
  - Raw rows: `eval-artifacts/context_curve_smoke.json`.
  - Committed curve data: `docs/curve-data.json`.
  - Desk success:
    - 16384: 2/2
    - 8192: 1/2
    - 4096: 0/2
    - 2048: 0/2
    - 1024: build_failed
    - 512: build_failed
  - Desk actual prompt tokens:
    - 16384: 1,069 at 10 turns; 2,844 at 100 turns
    - 8192: 1,068 at 10 turns; 1,278 at 100 turns
    - 4096/2048: 407 at 10 turns; 499 at 100 turns
  - Kill criterion verdict: **wounded**. Desk prompt cost grew by 166% from
    10 to 100 turns at the 16384 window, above the 25% threshold.
  - Other arms:
    - transcript: 4/12 success, prompt max 3,219
    - digest: 8/12 success, prompt max 506
    - rag: 12/12 success, prompt max 2,039
  - Interpretation: compiled desk is not automatically flat-cost when the
    window is large enough to admit more selected memory. The next curve work
    should separate budget-limited desk cost from episode-length cost.
