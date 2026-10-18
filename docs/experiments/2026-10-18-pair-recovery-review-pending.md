# Candidate-level Pair recovery — CPU implementation, review pending

Status: `RECOVERY_IMPLEMENTED_REVIEW_PENDING_NO_RELEASE`.
Execution baseline: `16697269a9400da062943e31ed8ea50ad6766657`; the recovery implementation is committed separately for review. The evidence's git_sha identifies this baseline, while exact recovery source-file hashes are recorded privately and pinned by the sanitized evidence. No GPU, generation, formal Gates, export or training was executed.

## Proposal validation

All22 supplied proposals match the original review-book SHA256 and the complete Question/Pair/Candidate/Verification identities. Their previous AI notes also match the pinned quality reports. Suggestions remain **KEEP3 / EXCLUDE18 / UNSURE1, all PENDING**. Neither favourable assistant proposals nor old UNSURE states are human approval.

Answer correctness and reasoning quality remain separate. Existing verifier labels are unchanged. Three known false negatives receive recovery-only contextual holds, not automatic Correct reassignment. An additional previously documented symbol-alias negative remains excluded.

## Feasibility and actual disposition

| Batch/source | Original auto | Original provisional | Failed/uncertain first choices | Potential replacement questions | Combinations | New candidate reviews |
|---|---:|---:|---:|---:|---:|---:|
| previous500 MATH |148|110|38|17|27|44|
| previous500 ReClor |245|165|80|51|100|149|
| current1500 MATH |426|317|109|65|109|173|
| current1500 ReClor |749|483|266|193|378|571|
| Total |1568|1075|493|326|614|937|

Read-only initial feasibility was329 questions/629 combinations. Conservative proposal and contextual holds reduce the final upper bound to326/614. This is not a claim that all326 will pass review. There are **zero newly quality-qualified provisional replacements and zero formally approved replacements**: alternative candidate quality has not yet been reviewed. Each question can contribute at most one eventual Pair.

The937-task queue contains unique new candidates, not937 Pairs. Two existing UNSURE references are retained separately rather than resubmitted as new work. The original22 proposal signoffs are a separate pending decision table.167 scoped questions currently have no surviving alternative. Five candidate occurrences have contextual diagnostic holds; this is not five formally corrected labels.

Prior275+800 provisional Pairs, the earlier105, the frozen380-Pair Smoke dataset, Pair-v2 and historical quarantine files remain unchanged. No training release has occurred.

## Implementation

- `review_proposals.py`: exact proposal coverage, source/identity joins, strict JSON and authority validation.
- `recovery.py`: immutable candidate-review snapshot, conservative response-group exclusions, existing eligibility/dedup, full Cartesian alternatives, stable `(token gap, positive ID, negative ID)` ordering, at most one staged/approved Pair.
- `recovery_equivalence.py`: bounded question-specific option, complex-literal and planar-point holds. No general symbolic solver or verifier patch.
- `scripts_permstudy/phase2/recover_pairs.py`: SHA-pinned private inputs, formal upstream loading, review reuse, independent immutable output and candidate-level queue. No human-trust override is accepted by this CLI.

Original `select_pair()`, schemas and verification modules are unchanged. Standard manifest I/O and PairRecord contracts are reused. This does not remove the frozen Phase1 CLIs' strict config/fake-only guards; future release/export still requires explicit approval and an appropriate consumer.

## Verification and next decision

Local focused CPU tests: **128 passed** (40 recovery,46 contextual holds,20 proposal import,7 small integration tests,15 existing pair regressions). Ruff, format and diff checks passed. No full Phase1 suite or repeated model/trainer E2E was run; these are local results, not GitHub CI.

The real private run reloaded all four recovery manifests through existing formal loaders, checked the three known false-negative exclusions, candidate queue uniqueness, Train/source identity, protected artifact hashes and absence of approved output. The input and output hashes are recorded in `artifacts/data_pipeline/phase2/pair_recovery/summary.json` using the existing public evidence allowlist. Private reports/answers are not committed.

Private deliverables: `replacement_feasibility_report.md`, `replacement_review_queue.jsonl`, `recovery_test_report.md`, and `review_signoff_pending.md`, alongside source/code snapshots and per-cohort manifests. Candidate review and signoff remain pending; publishing code and sanitized evidence does not restore old UNSURE records or authorize merge or training release.
