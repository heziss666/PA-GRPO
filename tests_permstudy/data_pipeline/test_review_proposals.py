"""Synthetic proposal joins must not become human approval."""

from copy import deepcopy

import pytest


def proposal_inputs():
    identity = dict(
        generation_run_id="1" * 64,
        verification_run_id="2" * 64,
        pair_id="3" * 64,
        original_question_id="reclor:train:synthetic_review",
        positive_candidate_id="positive",
        negative_candidate_id="negative",
    )
    packet = [
        {
            **identity,
            "review_id": "synthetic-001",
            "record": {
                "pair": {**identity, "question_content_hash": "4" * 64},
                "positive_verification": {"verification_status": "correct"},
                "negative_verification": {"verification_status": "incorrect"},
            },
            "ai_review": {"positive": {"verdict": "UNSURE"}},
        }
    ]
    proposal = {
        **identity,
        "review_id": "synthetic-001",
        "index": 1,
        "source_html_sha256": "5" * 64,
        "approved_by_user": False,
        "decision_authority": "assistant_review_proposal_only",
        "prior_ai_screening": "UNSURE",
        "proposed_positive_verdict": "PASS",
        "proposed_negative_verdict": "INCORRECT_CONFIRMED",
        "proposed_pair_disposition": "KEEP",
        "issue_code": "synthetic_review",
        "issue_summary": "Synthetic proposal, not a signed human decision.",
    }
    return [proposal], packet


def test_keep_proposal_remains_pending_with_separate_correctness_and_quality():
    from permstudy.data_pipeline.review_proposals import validate_review_proposals

    proposals, packet = proposal_inputs()
    result = validate_review_proposals(proposals, packet, "5" * 64)
    assert result[0]["human_approval_state"] == "PENDING"
    assert result[0]["approved_by_user"] is False
    assert result[0]["reasoning_quality_proposal"] == "PASS"
    assert result[0]["answer_correctness"]["negative_machine"] == "incorrect"
    assert packet[0]["ai_review"]["positive"]["verdict"] == "UNSURE"


@pytest.mark.parametrize(
    "field,value",
    [
        ("approved_by_user", True),
        ("decision_authority", "human"),
        ("generation_run_id", "6" * 64),
        ("verification_run_id", "6" * 64),
        ("pair_id", "6" * 64),
        ("original_question_id", "reclor:train:other"),
        ("positive_candidate_id", "other"),
        ("negative_candidate_id", "other"),
        ("source_html_sha256", "6" * 64),
        ("prior_ai_screening", "PASS"),
        ("proposed_pair_disposition", "EXCLUDE"),
        ("human_approved", True),
    ],
)
def test_identity_or_authority_tampering_fails_closed(field, value):
    from permstudy.data_pipeline.review_proposals import (
        ProposalIntegrityError,
        validate_review_proposals,
    )

    proposals, packet = proposal_inputs()
    proposals[0][field] = value
    with pytest.raises(ProposalIntegrityError):
        validate_review_proposals(proposals, packet, "5" * 64)


def test_missing_duplicate_and_foreign_proposals_cannot_satisfy_coverage():
    from permstudy.data_pipeline.review_proposals import (
        ProposalIntegrityError,
        validate_review_proposals,
    )

    proposals, packet = proposal_inputs()
    for invalid in ([], proposals * 2, [{**proposals[0], "review_id": "foreign"}]):
        with pytest.raises(ProposalIntegrityError):
            validate_review_proposals(invalid, packet, "5" * 64)
    changed = deepcopy(packet)
    changed[0]["record"]["pair"]["positive_candidate_id"] = "inner_tampering"
    with pytest.raises(ProposalIntegrityError):
        validate_review_proposals(proposals, changed, "5" * 64)


def test_false_incorrect_is_a_proposal_not_a_correct_role_migration():
    from permstudy.data_pipeline.review_proposals import validate_review_proposals

    proposals, packet = proposal_inputs()
    proposals[0].update(
        proposed_negative_verdict="FALSE_INCORRECT", proposed_pair_disposition="EXCLUDE"
    )
    result = validate_review_proposals(proposals, packet, "5" * 64)[0]
    assert result["answer_correctness"] == {
        "positive_machine": "correct",
        "negative_machine": "incorrect",
        "negative_proposal": "FALSE_INCORRECT",
    }
    assert result["human_approval_state"] == "PENDING"


@pytest.mark.parametrize(
    "data", [b'{"x":1,"x":2}\n', b'{"x":NaN}\n', b"{bad}\n", b"[]\n", b"\xff"]
)
def test_malformed_or_ambiguous_jsonl_is_rejected(data):
    from permstudy.data_pipeline.review_proposals import (
        parse_proposal_jsonl,
        ProposalIntegrityError,
    )

    with pytest.raises(ProposalIntegrityError):
        parse_proposal_jsonl(data)
