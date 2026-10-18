# Candidate review import and recovery replay — no training release

Status: `AI_REVIEW_REPLAY_COMPLETE_NO_RELEASE`.

Execution baseline: `1eb313eea40d759fad3f4563fcbc8625156cbedb`. Exact source-file hashes and immutable private input/output hashes accompany the evidence. This CPU-only follow-up reuses `ReviewIndex` and `recover_pair()`; it does not introduce another pairing algorithm.

## Original adjudications and authority

The user explicitly confirmed the original 22 proposals in this conversation: **KEEP 3 / EXCLUDE 18 / UNSURE 1**. A new private signoff preserves their complete identities and reasons. Its SHA256 must be supplied independently to the replay command; a file claiming human authority cannot approve itself. Historical PENDING proposals and quality records remain unchanged.

The three KEEP originals are recorded separately as user-confirmed originals. EXCLUDE triggers alternative search. The UNSURE question remains isolated, including its alternatives. Neither these adjudications nor the new AI reviews authorize dataset release or training.

## Review effort and results

The initial 649 first-priority candidates become 645 after excluding signed KEEP originals, then **643** after deferring the signed UNSURE question. These were reviewed first. Only failed first choices required another **31** candidates. All **674** candidate decisions were imported with exact identity, source-record and coverage checks; prior judgments were reused.

| Cohort | Active failed questions | Confirmed originals, separate | AI-qualified replacements | Exhausted |
|---|---:|---:|---:|---:|
| previous500 MATH | 38 | 0 | 12 | 26 |
| previous500 ReClor | 77 | 3 | 43 | 34 |
| current1500 MATH | 109 | 0 | 42 | 67 |
| current1500 ReClor | 265 | 0 | 146 | 119 |
| Total | 489 | 3 | **243** | **246** |

The original scope reconciles exactly: **493 = 3 confirmed originals + 1 deferred original UNSURE + 243 AI replacements + 246 exhausted questions**. The replacements comprise **54 MATH + 189 ReClor**, at most one per question. All selected replacements have the existing selector's strict-minimum confirmation; token-gap/ID ordering was not changed.

Candidate AI verdicts: PASS 243, BLOCK 109, INCORRECT_CONFIRMED 321, FALSE_INCORRECT 1. The additional false-negative finding is a recovery exclusion, not a rewritten verification label. Known contextual-equivalence holds remain effective, including for signed KEEP originals.

There are **zero newly human-approved replacements** and zero next-priority candidates needed for unresolved questions. Other unreviewed alternatives on already paired or deferred questions were not swept merely to complete the original 937-candidate queue. Exhausted means the current admissible candidate pool has no usable combination, not that future generation could never help.

## Minimal implementation

- `scripts_permstudy/phase2/review_pair_recovery.py`: offline import, independent signoff-hash validation, formal source joins and immutable replay. It accepts cumulative non-overlapping AI result files and reuses previous decisions.
- `scripts_permstudy/phase2/recover_pairs.py`: narrowly scoped review injection and original adjudication handling. Old invocation/output contracts are retained. All scoped originals receive contextual holds before signed KEEP/UNSURE questions leave replacement search.
- `tests_permstudy/data_pipeline/test_recovery_review_replay.py`: focused import, authority/isolation and replay regressions.

Example entry, with private references and hashes supplied at runtime:

```bash
python -m scripts_permstudy.phase2.review_pair_recovery \
  --inputs <private-relative-inputs-json> \
  --inputs-sha256 <sha256> \
  --approved-signoff-sha256 <independently-approved-sha256>
```

The input pins the original scope, parent summary, cumulative review queue, AI result artifacts and optional user signoff. Each cohort's namespace also binds the global replay input hash, so later cumulative batches cannot collide with an unchanged local review subset. Existing manifest I/O, upstream artifacts and core selection algorithms are reused.

## Validation and private deliverables

Local CPU verification: **25 passed** (18 new cases plus 7 directly affected existing tests). Ruff, format and diff checks passed. The original 128 tests, full Phase1 suite and model/trainer E2E were not rerun. These are local records, not GitHub CI results.

The real replay reloaded all four formal recovery manifests. Final read-only checks verified all 24 pinned source/protected references unchanged, selected identity uniqueness, strict-minimum flags, AI BLOCK/FALSE_INCORRECT exclusions and absence of replacement approval. Raw candidates, verification, historical isolations, frozen 380-Pair Smoke data and Pair-v2 remain unchanged.

Private deliverables include the original 22-decision signoff, 674 candidate judgments, `confirmed-originals.jsonl`, `provisional-replacements.jsonl`, `pending-signoff-detailed.jsonl`, `exhausted.jsonl`, manifests, code snapshot and `review-replay-report.md`. They retain identities, reasons and hashes; private questions, responses and review queues are not committed.

Public evidence: `artifacts/data_pipeline/phase2/pair_recovery_review/summary.json`, checked against the existing public allowlist. Its `pair_count=243` counts **new AI provisional replacements only**, not human approval, total dataset size or training-ready data. The earlier recovery evidence remains an unchanged historical snapshot.

No GPU, new generation, formal Gates, Trainer Export, main merge or GRPO training occurred. Work pauses here for user review and a separate signoff/release decision.
