"""Small synthetic integration checks; no source data or model downloads."""

from copy import deepcopy
from dataclasses import replace

import pytest

from permstudy.data_pipeline.canonical import canonical_json_bytes, sha256_hex
from scripts_permstudy.data import _common as io
from tests_permstudy.data_pipeline.test_recovery import fixture
from tests_permstudy.data_pipeline.test_pairs import question, UPSTREAM_BINDINGS


def cohort_fixture(tmp_path):
    records, tokenizer, original = fixture()
    from scripts_permstudy.phase2.run_real_smoke import PAIR_TOKENIZER_REVISION

    original = replace(original, tokenizer_revision=PAIR_TOKENIZER_REVISION)
    refs = {}
    io.persist_bytes(tmp_path, "inputs/generation.json", b"{}", 1)
    for role in (
        "verification_manifest",
        "pairs_manifest",
        "quality_report",
        "inspection",
    ):
        refs[role] = io.persist_bytes(tmp_path, f"inputs/{role}.json", b"{}", 1)
    note = dict(
        review_index=1,
        pair_id=original.pair_id,
        generation_run_id=original.generation_run_id,
        verification_run_id=original.verification_run_id,
        original_question_id=original.original_question_id,
        positive_candidate_id=original.positive_candidate_id,
        negative_candidate_id=original.negative_candidate_id,
        positive={"verdict": "BLOCK", "reason": "Synthetic invalid reasoning"},
        negative={"verdict": "INCORRECT_CONFIRMED", "reason": "Synthetic wrong answer"},
        outcome="QUARANTINE",
    )
    data = dict(
        label="synthetic",
        refs=refs,
        generation={"output_manifest_hash": UPSTREAM_BINDINGS["generation"]},
        verification={
            "output_manifest_hash": UPSTREAM_BINDINGS["verification"],
            "upstream_manifests": {
                "generation": {"relative_path": "inputs/generation.json"}
            },
        },
        pairs_manifest={"output_manifest_hash": "a" * 64},
        questions={question().original_question_id: question()},
        joined={question().original_question_id: records},
        pairs={original.pair_id: original},
        quality={"notes": [note]},
        inspection={},
    )
    return data, tokenizer


def test_small_recovery_writes_immutable_formal_manifest_and_deduplicated_queue(
    tmp_path,
):
    from scripts_permstudy.phase2.recover_pairs import process_cohort

    data, tokenizer = cohort_fixture(tmp_path)
    first = process_cohort(tmp_path, data, [], "b" * 64, tokenizer)
    second = process_cohort(tmp_path, data, [], "b" * 64, tokenizer)
    assert first == second
    assert first["counts"]["potential_questions"] == 1
    assert first["counts"]["replacement_approved"] == 0
    assert first["counts"]["replacement_provisional"] == 0
    assert len(first["queue"]) == 2  # pos_b and neg_b; neg_a already screened
    assert {r["candidate_id"] for r in first["queue"]} == {"pos_b", "neg_b"}
    manifest = io.read_json(tmp_path / first["manifest_path"])
    assert manifest["upstream_bindings"] == UPSTREAM_BINDINGS
    assert manifest["training_authorized"] is False
    assert manifest["counts"]["pairs"] == 0
    assert (
        io.records(
            tmp_path, manifest, "pairs.jsonl", type(next(iter(data["pairs"].values())))
        )
        == []
    )
    assert all(r["human_approval_state"] == "PENDING" for r in first["queue"])
    assert all(r["review_policy_version"] for r in first["queue"])


def test_proposal_keep_does_not_upgrade_an_unreviewed_alternative(tmp_path):
    from scripts_permstudy.phase2.recover_pairs import process_cohort

    data, tokenizer = cohort_fixture(tmp_path)
    p = next(iter(data["pairs"].values()))
    proposal = dict(
        generation_run_id=p.generation_run_id,
        verification_run_id=p.verification_run_id,
        positive_candidate_id="pos_b",
        negative_candidate_id="neg_b",
        proposed_positive_verdict="PASS",
        proposed_negative_verdict="INCORRECT_CONFIRMED",
        issue_summary="Synthetic unsigned suggestion",
    )
    result = process_cohort(tmp_path, data, [proposal], "b" * 64, tokenizer)
    assert result["counts"]["replacement_provisional"] == 0
    assert result["counts"]["replacement_approved"] == 0


@pytest.mark.parametrize("changed", ["scope_hash", "artifact", "approval"])
def test_scope_fails_closed_before_loading_or_writing(tmp_path, changed):
    from scripts_permstudy.phase2.recover_pairs import load_scope

    ref = io.persist_bytes(tmp_path, "input.json", b"{}", 1).to_dict()
    cohort = {
        k: ref
        for k in (
            "verification_manifest",
            "pairs_manifest",
            "quality_report",
            "inspection",
        )
    }
    scope = dict(
        schema_version="pair_recovery_scope_v1",
        cohorts=[{"label": "synthetic", **cohort}],
        proposals=ref,
        review_packet=ref,
        review_html=ref,
        execution_report=ref,
        protected_artifacts=[],
    )
    if changed == "approval":
        scope["approved_review_hashes"] = ["a" * 64]
    if changed == "artifact":
        scope["proposals"] = {**ref, "sha256": "f" * 64}
    raw = canonical_json_bytes(scope)
    io.persist_bytes(tmp_path, "scope.json", raw, 1)
    with pytest.raises(io.IntegrityError):
        load_scope(
            tmp_path,
            "scope.json",
            "c" * 64 if changed == "scope_hash" else sha256_hex(raw),
        )
    assert not (tmp_path / "pairs").exists()


def test_packet_must_match_formal_inspection_even_if_proposal_matches_packet():
    from scripts_permstudy.phase2.recover_pairs import validate_packet_records
    from tests_permstudy.data_pipeline.test_review_proposals import proposal_inputs

    _, packet = proposal_inputs()
    actual = deepcopy(packet[0]["record"])
    data = {"inspection": {actual["pair"]["pair_id"]: actual}}
    validate_packet_records(packet, [data])
    packet[0]["record"]["pair"]["question_content_hash"] = "f" * 64
    with pytest.raises(io.IntegrityError):
        validate_packet_records(packet, [data])


def test_duplicate_question_across_cohorts_is_rejected():
    from scripts_permstudy.phase2.recover_pairs import validate_cohort_questions

    _, _, pair = fixture()
    cohort = {"pairs": {pair.pair_id: pair}}
    validate_cohort_questions([cohort])
    with pytest.raises(io.IntegrityError):
        validate_cohort_questions([cohort, cohort])
