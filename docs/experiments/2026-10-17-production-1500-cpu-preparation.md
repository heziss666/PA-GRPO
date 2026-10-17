# Fresh 3,000-question production batch: CPU preparation

**CPU_PREPARED_GPU_SAMPLING_HOLD.** No model generation, verification,
quality review, trainer export or training has run for this batch.
GPU sampling requires a separate user confirmation.

## Frozen scope

| Source | New Train questions | Candidates | Generators |
| --- | ---: | ---: | --- |
| MATH | 1,500 | 6,000 | Qwen2.5-7B / Llama-3.1-8B |
| ReClor | 1,500 | 6,000 | Qwen2.5-7B / Llama-3.1-8B |
| Total | 3,000 | 12,000 | Two samples per generator and question |

Implementation commit: `a26b19d0c055d865394e5ac9e3200ae5fbb307b1`.
New recipes are `math-production-1500-v3` and `reclor-production-1500-v3`.
They preserve previous prompts, immutable model revisions, temperature 0.8,
top-p 0.95, batch size 8, TP=1, model length 4096 and utilization 0.85.
MATH retains a 1024-token output budget; ReClor retains 512.

The existing seed-42 proportional-stratum selector is reused on the fixed
Train split. Original smoke, ten additional MATH diagnostic questions,
the previous 200/source cohort and the following 500/source cohort are
excluded. Independent inventory of historical plans, candidates and failures
found 730 previously used MATH and 720 ReClor identities. Before this batch,
6,020 MATH and 3,454 ReClor Train questions remained available. Selection was
checked against both historical IDs and source-scoped content hashes:
zero overlaps and zero Holdout/Test entries. No new split was created.

Each source has 6,000 unique composite candidate keys and 750 planned shards.
Each question has two samples from each model. New recipe/selection versions
enter generation identity; the four old 200/500 configuration hashes remain
unchanged. Pair-v1 minimum token-gap matching will be reused after verification;
Pair-v2 is not the selection policy for this batch.

## Private artifacts and identity

Only sanitized evidence is committed. Private data use these relative paths:

- `generation/<generation_run_id>/planned.json`, `plans.jsonl`, `questions.jsonl`.
- `phase2/production_1500_20261017/{math,reclor}-selection.jsonl`.
- `phase2/production_1500_20261017/cpu-preparation-summary.json`.

Generation run IDs:

- MATH: `918ac03216234e365c73bc9fbc883c16a6abc497baf226e9e014345fefd33c2d`.
- ReClor: `0373346b72d337b8bdd703e4ff86430d820779b4a642ff185e593f66bd58776d`.

The original split content hash is
`94f6dabb281daf22723c3797244c17a9c8fd520a1688c0f509e5d2c5fd1a3bde`.
Both source plans were independently persisted through the formal package/CLI
contract on Windows and Linux. Their envelope hashes and exact question/task
artifact hashes match. Manifest **file** hashes need not match across hosts
because creation timestamps are excluded from the envelope identity.

Before/after SHA256 comparisons preserved 2,350 historical plan/candidate/failure
files and 14 protected artifacts covering Pair-v1, the frozen 380-pair Smoke
Parquet and Pair-v2 outputs. No UNSURE record was restored.

## Server preflight and checks

The driver reports RTX 4090 with 49,140 MiB visible memory (not a claim about
standard retail 4090 specifications). Container RAM limit is 90 GiB; about
88 GiB of data-disk capacity remains. PyTorch 2.6.0+cu124, vLLM 0.8.5 and
math-verify 0.9.0 are present; CUDA and BF16 support were checked. Both fixed
7B/8B snapshots have their indexed weight shards and tokenizers locally.
The execution archive occupies a separate directory; existing code was not
overwritten. Runtime data/cache roots are explicitly external and offline
tokenizer loading required no model download.

CPU tokenization checked all 6,000 question/model combinations with native chat
templates: maximum MATH prompt lengths were 1,699 (Qwen) / 1,622 (Llama), and
ReClor 515 / 538. All fit within 4096 including their full output budgets;
no prompt truncation or candidate generation occurred. Native vLLM import was
checked, but no engine/model was created. Actual GPU model loading/inference
compatibility remains to be tested after authorization.

Focused local tests: **29 passed** (production preparation plus existing launcher
tests); Ruff, format and diff checks passed. Four new parametrized cases first
failed before recipe support was added. These are local execution records, not
GitHub CI results. No Phase 1 full-suite or GPU diagnostic was repeated.

## Next boundary

After explicit GPU authorization, generate and preserve the 12,000 candidates,
verify, build Pair-v1 and quality-screen selected positives then negatives.
An estimate of 1,179 pairs from the historical 39.3% **automatic** yield is not
a guarantee of quality-approved pairs and is not an acceptance quota.
Historical FAIL/WARN, the frozen 380 pairs and Pair-v2 remain unchanged.
Formal four-method training is not authorized.
