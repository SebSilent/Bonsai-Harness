# Research report: stateless inference over stateful disk

Thesis under test: the model is a stateless executor; context is a register file, not storage; durable state lives on disk behind the commit protocol. Capability should be independent of context length.

Repository head for this report: **`58cf37b`**.

## Method

Each experiment used a frozen seed, a written kill criterion, and a committed artifact. Live model runs used served fingerprints:

- base lanes report `adapter_sha256: null` unless the served engine confirms the adapter.
- plain lanes report `grammar_sha256: null` because no grammar was sent.
- C1 plain lanes report the confirmed adapter hash
  `0bd65568117fe204a1dd2ba9c6e2d34990a9d87952c06656e3cd65c8b24da06f`.

Training was not run. The local hardware is an RTX 2070 with 8,192 MiB VRAM and a 5.9 GiB 27B base model. That is insufficient for a bf16 LoRA training run. The RL pipeline therefore ran rollout-only and emitted advantage-labeled data.

## Headline verdicts

| Area | Verdict | Measured result |
|---|---|---|
| Big-prompt raw artificial context | kept | 638,720 estimated corpus tokens answered with 3,599 actual prompt tokens |
| Raw N-suite live | killed | 2/10 for C1 and base |
| Deterministic pre-distilled oracle | kept | 10/10 |
| Crash-resume chaos | kept | 100/100 |
| Cross-model transfer | kept | base-to-C1 transfer passed |
| Cold-start from `.mind` | kept | 1,735 prompt tokens, 1,731 cached |
| Context curve flat-cost claim | wounded | desk prompt grew 370% from 10 to 1000 turns at 16384 |
| Prefix cache | kept | cache hit rate ~0.66; TTFT dropped sharply |
| Context floor | killed | no budget passed both N1 and N2 |
| Contract ablation | kept | none matched full compliance; minimal hurt compliance |
| Percept-only mode | kept | converged in 2 hops |
| Disk-side multi-hop | killed | 0/2 vs in-context CoT 2/2 |
| Self-structuring state | kept | precision improved 0.0 to 0.0115; desk +2.1% |
| Telegraphic state | killed | 11.51% token savings, 50% success drop |
| RL training | flagged | hardware insufficient; rollout-only |

## Phase A — context curve

Seed: **`20270103`**
Git SHA: **`634466ec73628e1f9ebc91e03a56a97e52c0aa16`**
Engine: base plain.

### Desk arm

Actual prompt tokens and pass/fail:

- 16384 window:
  - 10 turns: **1,069 / pass**
  - 100 turns: **2,844 / pass**
  - 1000 turns: **5,022 / fail**
- 8192 window:
  - 10 turns: **1,068 / pass**
  - 100 turns: **1,278 / fail**
  - 1000 turns: **2,464 / fail**
- 4096 window:
  - 10 turns: **407 / fail**
  - 100 turns: **499 / fail**
  - 1000 turns: **1,695 / fail**
- 2048 window:
  - 10 turns: **407 / fail**
  - 100 turns: **499 / fail**
  - 1000 turns: build failed
- 1024 window: build failed
- 512 window: build failed

Desk growth:

- 16384, 10→100: **+166%**
- 16384, 10→1000: **+370%**
- 8192, 10→1000: **+131%**
- 4096, 10→1000: **+316%**

Verdict: **wounded**. The desk compiler allocates expanded memory as a fraction of the window. Larger windows admit more chunk digests, so prompt cost rises with both window and episode content.

### Other arms

Transcript:

- 16384: 339/10 pass, 3,219/100 pass, 11,923/1000 fail
- 8192: 339/10 pass, 3,219/100 pass, 5,566/1000 fail
- 4096: 339/10 pass, 2,431/100 fail, 2,392/1000 fail
- 2048: 339/10 pass, 856/100 fail, 856/1000 fail
- 1024/512: 0/3 success, 159–178 tokens

Digest:

- 16384/8192/4096/2048: 408/10 pass, 506/100 pass, 510/1000 pass
- 1024/512: 79 tokens, 0/3 success

RAG:

- 16384: 246/10 pass, 2,039/100 pass, 12,040/1000 pass
- 8192: 246/10 pass, 2,039/100 pass, 5,671/1000 pass
- 4096: 246/10 pass, 2,039/100 pass, 2,470/1000 pass
- 2048: 246/10 pass, 887/100 pass, 881/1000 pass
- 1024/512: 184–201 tokens, 3/3 success

### Prefix cache

- 16384: hit rate **0.6657**, TTFT **6.488s → 0.1676s**, delta **-6.3204s**
- 8192: hit rate **0.6646**, TTFT **3.2308s → 0.1593s**, delta **-3.0715s**
- 4096: hit rate **0.6613**, TTFT **1.5276s → 0.1646s**, delta **-1.3630s**

## Phase B — disk-is-state proofs

### B1 crash-resume chaos

Seed: **`20270104`**
Git SHA: **`aedd46536eff338dce405226726134c5436afa35`**

- Trials: **100**
- Completed: **100**
- Completion rate: **1.0**
- Verdict: **kept**

### B2 cross-model transfer

Seed: **`20270105`**
Git SHA: **`aedd46536eff338dce405226726134c5436afa35`**

- Engine A base plain reply: `Aurora` / `714` / `EP:1`
- Engine A actual prompt tokens: **580**
- Engine B C1 plain reply: `Dovetail` / `510` / `EP:22`
- Engine B actual prompt tokens: **837**
- Engine A adapter hash: **null**
- Engine B adapter hash: **`0bd65568...`**
- Plain grammar hash: **null**
- Verdict: **kept**

### B3 cold-start from `.mind`

Seed: **`20270106`**
Git SHA: **`aedd46536eff338dce405226726134c5436afa35`**

- Target: `Aurora` / `112` / `EP:1`
- Model reply: `Aurora` / `112` / `EP:1`
- Actual prompt tokens: **1,735**
- Cached prompt tokens: **1,731**
- Events after answer: **103**
- Verdict: **kept**

## Phase C — context floor

Lane: C1 plain.

### C1 floor search

Seed: **`20270107`**
Git SHA: **`d78a2b3d84313eaa6e18bce95634137469751b0c`**

Actual prompt tokens and pass/fail:

- 512:
  - N1: **359 / fail**
  - N2: **413 / pass**
- 256:
  - N1: **74 / fail**
  - N2: **75 / fail**
- 128:
  - N1: **74 / fail**
  - N2: **75 / fail**
- 64:
  - N1: **74 / fail**
  - N2: **75 / fail**

Floor: **none**
Verdict: **killed**

### C2 contract ablation

Seed: **`20270108`**
Git SHA: **`d78a2b3d84313eaa6e18bce95634137469751b0c`**

- full: **370 tokens**, compliance **0.75**
- minimal: **216 tokens**, compliance **0.50**
- none: **166 tokens**, compliance **0.75**
- tokens reclaimed minimal vs full: **154**
- tokens reclaimed none vs full: **204**

Verdict: **kept**

### C3 percept-only mode

Seed: **`20270109`**
Git SHA: **`d78a2b3d84313eaa6e18bce95634137469751b0c`**

- Hops used: **2**
- Hop 0: **260 actual prompt tokens**, FOCUS emitted, value present, citation absent
- Hop 1: **287 actual prompt tokens**, value and `EP:3` present
- Wall time: **4.94s**
- Verdict: **kept**

## Phase D — harness as an RL environment

Hardware:

- GPU: RTX 2070, **8,192 MiB**
- Base model: **5.9 GiB**
- Free disk: about **217 GiB**
- Training run: **false**
- Training verdict: **flagged unavailable for bf16 LoRA on the 27B model**

### D1/D2 harvest

Seed: **`20270111`**
Git SHA: **`e0c290a3e214f8954ad7ecf54200ccb7150a48f7`**

- Candidates: **8**
- Rejection-free successful trajectories kept: **2**
- Acceptance rate: **0.25**
- Average actual prompt tokens: **683.62**
- Average adjusted reward: **0.6332**
- N1: 4 candidates, 4 successes, 0 kept
- N2: 4 candidates, 4 successes, 2 kept
- Verdict: **kept**

### D3 SFT package

Seed: **`20270111`**
Git SHA: **`e0c290a3e214f8954ad7ecf54200ccb7150a48f7`**

- Train count: **2**
- Dev count: **0**
- Data limited: **false**
- Training run: **false**
- Verdict: **flagged**

### D4 RLVR rollout

Seed: **`20270112`**
Git SHA: **`e0c290a3e214f8954ad7ecf54200ccb7150a48f7`**

- Mode: rollout-only
- N1 group: size **3**, success **3**, kept **0**, reward mean **0.5882**, std **0.0038**
- N2 group: size **3**, success **3**, kept **1**, reward mean **0.5312**, std **0.4231**
- Verdict: **kept**

## Phase E — wild lanes

### E1 disk-side multi-hop

Seed: **`20270113`**
Git SHA: **`806d27cdfb552e68b90298c819965c32540cc86f`**

- Disk-resolved success: **0/2**
- In-context CoT success: **2/2**
- Disk prompt tokens: N2 **186**, N9 **222**
- CoT prompt tokens: N2 **131**, N9 **216**
- Verdict: **killed**
- Failure mode: durable search returned citations but a placeholder answer instead of the terminal code.

### E2 self-structuring state

Seed: **`20270114`**
Git SHA: **`806d27cdfb552e68b90298c819965c32540cc86f`**

- Promoted facts: **1,010**
- Merged duplicate digests: **0**
- Static retrieval precision: **0.0**
- Dynamic retrieval precision: **0.0115**
- Static desk estimate: **2,898**
- Dynamic desk estimate: **2,958**
- Desk growth: **+2.1%**
- Verdict: **kept**

### E4 telegraphic state

Seed: **`20270115`**
Git SHA: **`806d27cdfb552e68b90298c819965c32540cc86f`**

- Static success: **2/2**
- Telegraphic success: **1/2**
- Static actual prompt tokens: **365**
- Telegraphic actual prompt tokens: **323**
- Token savings: **11.51%**
- Success drop: **50%**
- Verdict: **killed**
- Failure mode: N9 telegraphic lost enough chain detail that the model abstained.

## Limitations

1. The flat-cost desk claim is wounded under the current compiler. Expanded memory is window-fraction based, so prompt cost grows with window and episode content.
2. The context floor was not found under raw ingest. C1 failed at 512, 256, 128, and 64 token budgets.
3. Disk-side multi-hop lost to in-context CoT because durable search returned citations without a usable terminal answer.
4. Telegraphic compression saved only 11.51% tokens and lost N9 success.
5. Training was not run. The local GPU is too small for bf16 LoRA on the 27B model.
6. All live results are local-endpoint measurements, not a multi-provider benchmark.
7. The raw N-suite result is 2/10. The 10/10 deterministic result is pre-distilled and is not the live model headline.
