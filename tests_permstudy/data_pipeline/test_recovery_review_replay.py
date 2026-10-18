"""Only new import/replay contracts: correctness, authority, reproducibility."""

from copy import deepcopy
from dataclasses import replace

import pytest

from permstudy.data_pipeline.canonical import sha256_hex
from permstudy.data_pipeline.recovery import ReviewIndex, recover_pair
from scripts_permstudy.data import _common as io
from tests_permstudy.data_pipeline.test_pair_recovery_cli import cohort_fixture
from tests_permstudy.data_pipeline.test_pairs import question, UPSTREAM_BINDINGS
from tests_permstudy.data_pipeline.test_recovery import fixture, review


def review_queue(records):
    from scripts_permstudy.phase2.review_pair_recovery import review_id

    result = []
    for c, v in records:
        role = "positive" if v.verification_status.value == "correct" else "negative"
        row = dict(
            generation_run_id=c.plan.generation_run_id,
            verification_run_id=v.verification_run_id,
            original_question_id=c.plan.original_question_id,
            question_content_hash=c.plan.question_content_hash,
            candidate_id=c.plan.candidate_id,
            response_hash=sha256_hex(c.response.encode()),
            role=role,
            review_policy_version="candidate_reasoning_and_label_quality_v1",
            split="train",
            candidate=c.to_dict(),
            verification=v.to_dict(),
        )
        row["review_id"] = review_id(row)
        result.append(row)
    return result


def judgments(queue):
    return [
        dict(
            review_id=r["review_id"],
            verdict="PASS" if r["role"] == "positive" else "INCORRECT_CONFIRMED",
            answer_correctness="CORRECT" if r["role"] == "positive" else "INCORRECT",
            reasoning_quality="PASS" if r["role"] == "positive" else "BLOCK",
            authority="ai_screen",
            approved_by_user=False,
            reason_code="synthetic_check",
            reason="Synthetic complete reasoning / demonstrably different final answer.",
        )
        for r in queue
    ]


def test_imported_ai_reviews_allow_backup_but_never_human_approval(tmp_path):
    from scripts_permstudy.phase2.review_pair_recovery import import_ai_reviews
    from scripts_permstudy.phase2.recover_pairs import process_cohort

    data, tokenizer = cohort_fixture(tmp_path)
    records = next(iter(data["joined"].values()))
    queue = review_queue((records[1], records[3]))
    evidence = import_ai_reviews(judgments(queue), queue, "c" * 64)
    result = process_cohort(
        tmp_path, data, [], "d" * 64, tokenizer, imported_reviews=evidence
    )
    assert result["counts"]["replacement_provisional"] == 1
    assert result["counts"]["replacement_approved"] == 0
    assert result["queue"] == []
    manifest = io.read_json(tmp_path / result["manifest_path"])
    selected = io.scan_jsonl(
        tmp_path / "pairs" / result["run_id"] / "provisional_pairs.jsonl"
    ).records
    assert len(selected) == 1
    assert (
        selected[0]["positive_candidate_id"],
        selected[0]["negative_candidate_id"],
    ) == ("pos_b", "neg_b")
    assert manifest["training_authorized"] is False
    assert not io.scan_jsonl(
        tmp_path / "pairs" / result["run_id"] / "pairs.jsonl"
    ).records


@pytest.mark.parametrize(
    "change", ["authority", "approval", "foreign", "duplicate", "missing", "dimension"]
)
def test_ai_import_rejects_forgery_or_incomplete_batch(change):
    from scripts_permstudy.phase2.review_pair_recovery import import_ai_reviews

    records, _, _ = fixture()
    queue = review_queue((records[1], records[3]))
    rows = judgments(queue)
    if change == "authority":
        rows[0]["authority"] = "human"
    if change == "approval":
        rows[0]["approved_by_user"] = True
    if change == "foreign":
        rows[0]["review_id"] = "f" * 64
    if change == "duplicate":
        rows.append(deepcopy(rows[0]))
    if change == "missing":
        rows.pop()
    if change == "dimension":
        rows[0]["answer_correctness"] = "INCORRECT"
    with pytest.raises(io.IntegrityError):
        import_ai_reviews(rows, queue, "c" * 64)


def test_review_cannot_cross_identity_or_reanimate_false_negative():
    from scripts_permstudy.phase2.review_pair_recovery import import_ai_reviews

    records, tokenizer, original = fixture()
    queue = review_queue((records[1], records[3]))
    evidence = import_ai_reviews(judgments(queue), queue, "c" * 64)
    # A new favourable AI annotation cannot remove a known safety hold.
    evidence.append(review(records[3], "FALSE_INCORRECT", "proposal", "e"))
    result = recover_pair(
        question(),
        records,
        tokenizer,
        original.tokenizer_revision,
        original_pair=original,
        reviews=ReviewIndex(evidence),
        upstream_bindings=UPSTREAM_BINDINGS,
        parent_artifact_hashes={"input": "d" * 64},
    )
    assert all(o.pair.negative_candidate_id != "neg_b" for o in result.options)
    with pytest.raises(ValueError):
        recover_pair(
            question(),
            records,
            tokenizer,
            original.tokenizer_revision,
            original_pair=original,
            reviews=ReviewIndex([replace(evidence[0], verification_run_id="f" * 64)]),
            upstream_bindings=UPSTREAM_BINDINGS,
            parent_artifact_hashes={"input": "d" * 64},
        )


def test_replay_is_immutable_and_review_hash_changes_namespace(tmp_path):
    from scripts_permstudy.phase2.review_pair_recovery import import_ai_reviews
    from scripts_permstudy.phase2.recover_pairs import process_cohort

    data, tokenizer = cohort_fixture(tmp_path)
    records = next(iter(data["joined"].values()))
    queue = review_queue((records[1], records[3]))
    rows = judgments(queue)
    inputs_before = {r.relative_path: r.sha256 for r in data["refs"].values()}
    evidence = import_ai_reviews(rows, queue, "c" * 64)
    first = process_cohort(
        tmp_path, data, [], "d" * 64, tokenizer, imported_reviews=evidence
    )
    second = process_cohort(
        tmp_path, data, [], "d" * 64, tokenizer, imported_reviews=evidence
    )
    assert first == second
    assert all(
        sha256_hex((tmp_path / p).read_bytes()) == h for p, h in inputs_before.items()
    )
    changed = import_ai_reviews(rows, queue, "e" * 64)
    third = process_cohort(
        tmp_path, data, [], "d" * 64, tokenizer, imported_reviews=changed
    )
    assert first["run_id"] != third["run_id"]


def test_signed_keep_resolves_only_explicit_old_unsure_and_preserves_original(tmp_path):
    from scripts_permstudy.phase2.recover_pairs import process_cohort

    data, tokenizer = cohort_fixture(tmp_path)
    original = next(iter(data["pairs"].values()))
    data["quality"]["notes"][0]["positive"]["verdict"] = "UNSURE"
    records = next(iter(data["joined"].values()))
    human = [review(records[i], authority="human", provenance="b") for i in (0, 2)]
    result = process_cohort(
        tmp_path,
        data,
        [],
        "d" * 64,
        tokenizer,
        imported_reviews=human,
        approved_review_hashes=["b" * 64],
        original_decisions={original.pair_id: "KEEP"},
    )
    assert result["counts"]["original_confirmed"] == 1
    assert result["counts"]["replacement_provisional"] == 0
    assert result["counts"]["scoped_failed_questions"] == 0
    assert data["quality"]["notes"][0]["positive"]["verdict"] == "UNSURE"


def test_user_signoff_requires_independent_exact_artifact_hash():
    from scripts_permstudy.phase2.review_pair_recovery import validate_signoff
    from tests_permstudy.data_pipeline.test_review_proposals import proposal_inputs

    proposals, _ = proposal_inputs()
    p = proposals[0]
    p["question_content_hash"] = "4" * 64
    decision = {
        k: p[k]
        for k in (
            "review_id",
            "pair_id",
            "generation_run_id",
            "verification_run_id",
            "original_question_id",
            "question_content_hash",
            "positive_candidate_id",
            "negative_candidate_id",
        )
    }
    decision.update(
        positive_verdict="PASS",
        negative_verdict="INCORRECT_CONFIRMED",
        pair_disposition="KEEP",
        reason=p["issue_summary"],
    )
    signed = dict(
        schema_version="pair_proposal_user_signoff_v1",
        authority="human",
        approved_by_user=True,
        confirmation="Explicit synthetic human confirmation",
        confirmation_source="synthetic_human",
        proposals_sha256="a" * 64,
        source_html_sha256=p["source_html_sha256"],
        decisions=[decision],
    )
    assert validate_signoff(
        signed, proposals, "a" * 64, artifact_hash="b" * 64, approved_hash="b" * 64
    ) == [decision]
    with pytest.raises(io.IntegrityError):
        validate_signoff(
            signed, proposals, "a" * 64, artifact_hash="b" * 64, approved_hash=None
        )
    with pytest.raises(io.IntegrityError):
        validate_signoff(
            signed, proposals, "a" * 64, artifact_hash="b" * 64, approved_hash="c" * 64
        )


def test_old_unreviewed_replay_keeps_its_existing_summary_contract(tmp_path):
    from scripts_permstudy.phase2.recover_pairs import process_cohort

    data, tokenizer = cohort_fixture(tmp_path)
    result = process_cohort(tmp_path, data, [], "d" * 64, tokenizer)
    assert "original_confirmed" not in result["counts"]
    assert "original_unsure_hold" not in result["counts"]


@pytest.mark.parametrize("tamper", [None, "text", "question", "holdout"])
def test_queue_is_checked_against_actual_records_not_only_self_reported_hashes(
    tmp_path, tamper
):
    from scripts_permstudy.phase2.review_pair_recovery import validate_queue_records

    data, _ = cohort_fixture(tmp_path)
    records = next(iter(data["joined"].values()))
    row = review_queue([records[1]])[0]
    row.update(
        question=question().to_dict(),
        original_pair_id=next(iter(data["pairs"])),
        split_manifest_hash=records[1][0].plan.split_manifest_hash,
    )
    if tamper == "text":
        row["candidate"]["response"] = "Different private answer"
    if tamper == "question":
        row["question"]["context"] = "A different synthetic context"
    if tamper == "holdout":
        row["split"] = "internal_holdout"
    if tamper is None:
        validate_queue_records([row], [data])
    else:
        with pytest.raises(io.IntegrityError):
            validate_queue_records([row], [data])


def test_global_replay_inputs_change_namespace_even_for_unchanged_cohort(tmp_path):
    from scripts_permstudy.phase2.recover_pairs import process_cohort

    data, tokenizer = cohort_fixture(tmp_path)
    a = io.persist_bytes(tmp_path, "input-a.json", b"{}", 1)
    b = io.persist_bytes(tmp_path, "input-b.json", b"{}", 1)
    data["input_refs"] = [a]
    data["replay_inputs_hash"] = "a" * 64
    first = process_cohort(
        tmp_path, data, [], "d" * 64, tokenizer, original_decisions={}
    )
    data["input_refs"] = [b]
    data["replay_inputs_hash"] = "b" * 64
    second = process_cohort(
        tmp_path, data, [], "d" * 64, tokenizer, original_decisions={}
    )
    assert first["run_id"] != second["run_id"]


def test_signed_keep_cannot_remove_a_contextual_false_negative_hold(tmp_path):
    from scripts_permstudy.phase2.recover_pairs import process_cohort
    from scripts_permstudy.phase2.run_real_smoke import PAIR_TOKENIZER_REVISION
    from tests_permstudy.phase2.test_run_real_smoke import math_question
    from tests_permstudy.data_pipeline.test_pairs import candidate, RecordingTokenizer
    from permstudy.data_pipeline.pairs import select_pair
    from permstudy.data_pipeline.schema import VerificationStatus

    data, _ = cohort_fixture(tmp_path)
    q = replace(math_question(), problem="Choose: (A) 2 (B) 3", solution=r"\boxed{2}")
    records = (
        candidate("positive", r"\boxed{2}", question_record=q),
        candidate(
            "negative",
            r"\boxed{\text{A}}",
            question_record=q,
            status=VerificationStatus.INCORRECT,
            canonical_prediction="A",
        ),
    )
    tokenizer = RecordingTokenizer({r"\boxed{2}": 1, r"\boxed{\text{A}}": 1})
    original = select_pair(
        q,
        records,
        tokenizer,
        PAIR_TOKENIZER_REVISION,
        upstream_bindings=UPSTREAM_BINDINGS,
    )
    note = dict(
        data["quality"]["notes"][0],
        pair_id=original.pair_id,
        original_question_id=q.original_question_id,
        positive_candidate_id="positive",
        negative_candidate_id="negative",
        positive={"verdict": "UNSURE", "reason": "Synthetic prior uncertain quality"},
        negative=None,
    )
    data.update(
        pairs={original.pair_id: original},
        questions={q.original_question_id: q},
        joined={q.original_question_id: records},
        quality={"notes": [note]},
    )
    signed = [review(records[i], authority="human", provenance="b") for i in (0, 1)]
    with pytest.raises(io.IntegrityError):
        process_cohort(
            tmp_path,
            data,
            [],
            "d" * 64,
            tokenizer,
            imported_reviews=signed,
            approved_review_hashes=["b" * 64],
            original_decisions={original.pair_id: "KEEP"},
        )
