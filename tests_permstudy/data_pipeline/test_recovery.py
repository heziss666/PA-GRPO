"""Synthetic regression tests for conservative candidate backup recovery."""

from dataclasses import replace
import json

import pytest

from tests_permstudy.data_pipeline.test_pairs import (
    candidate,
    question,
    RecordingTokenizer,
    TOKENIZER_REVISION,
    UPSTREAM_BINDINGS,
)
from permstudy.data_pipeline.canonical import normalize_text_v1, sha256_hex
from permstudy.data_pipeline.pairs import select_pair
from permstudy.data_pipeline.schema import Split, VerificationStatus


def fixture():
    records = (
        candidate("pos_a", "positive a", sampling_index=0),
        candidate("pos_b", "positive b", sampling_index=1),
        candidate(
            "neg_a",
            "negative a",
            status=VerificationStatus.INCORRECT,
            canonical_prediction="B",
            sampling_index=2,
        ),
        candidate(
            "neg_b",
            "negative b",
            status=VerificationStatus.INCORRECT,
            canonical_prediction="B",
            sampling_index=3,
        ),
    )
    tokenizer = RecordingTokenizer(
        {"positive a": 1, "positive b": 5, "negative a": 1, "negative b": 6}
    )
    original = select_pair(
        question(),
        records,
        tokenizer,
        TOKENIZER_REVISION,
        upstream_bindings=UPSTREAM_BINDINGS,
    )
    return records, tokenizer, original


def review(record, verdict=None, authority="ai_screen", provenance="a", **changes):
    from permstudy.data_pipeline.recovery import CandidateReview, REVIEW_POLICY_VERSION

    generated, verified = record
    positive = verified.verification_status is VerificationStatus.CORRECT
    fields = dict(
        generation_run_id=generated.plan.generation_run_id,
        verification_run_id=verified.verification_run_id,
        original_question_id=generated.plan.original_question_id,
        question_content_hash=generated.plan.question_content_hash,
        candidate_id=generated.plan.candidate_id,
        response_hash=sha256_hex(normalize_text_v1(generated.response).encode()),
        role="positive" if positive else "negative",
        verdict=verdict or ("PASS" if positive else "INCORRECT_CONFIRMED"),
        review_policy_version=REVIEW_POLICY_VERSION,
        authority=authority,
        provenance_hash=provenance * 64,
        reason="Synthetic evidence",
    )
    fields.update(changes)
    return CandidateReview(**fields)


def recover(records=None, reviews=(), approved=(), original=None, tokenizer=None):
    from permstudy.data_pipeline.recovery import ReviewIndex, recover_pair

    default_records, default_tokenizer, default_original = fixture()
    return recover_pair(
        question(),
        records if records is not None else default_records,
        tokenizer or default_tokenizer,
        TOKENIZER_REVISION,
        original_pair=original or default_original,
        reviews=ReviewIndex(reviews, approved_review_hashes=approved),
        upstream_bindings=UPSTREAM_BINDINGS,
        parent_artifact_hashes={"pairs": "d" * 64},
    )


@pytest.mark.parametrize(
    "index,verdict,expected",
    [
        (0, "BLOCK", ("pos_b", "neg_b")),
        (2, "FALSE_INCORRECT", ("pos_b", "neg_b")),
    ],
)
def test_blocked_original_side_finds_best_known_replacement(index, verdict, expected):
    records, tokenizer, original = fixture()
    evidence = [review(record) for record in records]
    evidence[index] = review(records[index], verdict)
    result = recover(reviews=evidence)
    selected = result.provisional_pair
    assert (selected.positive_candidate_id, selected.negative_candidate_id) == expected
    assert result.approved_pair is None
    assert result.strict_minimum_confirmed
    assert "PROVISIONAL_ELIGIBLE" in result.reasons
    assert all(
        (o.pair.positive_response_hash, o.pair.negative_response_hash)
        != (original.positive_response_hash, original.negative_response_hash)
        for o in result.options
    )
    from permstudy.data_pipeline.permutations import build_permutations

    ab, ba = build_permutations(selected, upstream_bindings={"pairs": "d" * 64})
    assert (ab.surface_a_candidate_id, ab.surface_b_candidate_id) == expected
    assert (ba.surface_b_candidate_id, ba.surface_a_candidate_id) == expected


@pytest.mark.parametrize("side,code", [(0, "NO_ALT_POSITIVE"), (2, "NO_ALT_NEGATIVE")])
def test_invalidated_sole_side_is_exhausted(side, code):
    records, tokenizer, original = fixture()
    sole = (records[0], records[2])
    verdict = "BLOCK" if side == 0 else "FALSE_INCORRECT"
    result = recover(sole, reviews=[review(records[side], verdict)])
    assert not result.options and result.provisional_pair is None
    assert {code, "EXHAUSTED"} <= set(result.reasons)


def test_all_unreviewed_alternatives_survive_without_false_exhaustion():
    result = recover()
    assert [
        (o.rank, o.pair.positive_candidate_id, o.pair.negative_candidate_id)
        for o in result.options
    ] == [(1, "pos_b", "neg_b"), (2, "pos_b", "neg_a"), (3, "pos_a", "neg_b")]
    assert result.provisional_pair is result.approved_pair is None
    assert "UNREVIEWED_ALTERNATIVES" in result.reasons
    assert "EXHAUSTED" not in result.reasons
    assert result.options[0].positive_status == "UNREVIEWED"
    assert json.loads(json.dumps(result.to_dict()))["options"][0]["rank"] == 1


@pytest.mark.parametrize(
    "authority,verdict",
    [("proposal", "PASS"), ("ai_screen", "UNSURE"), ("human", "PASS")],
)
def test_loose_or_unsure_positive_never_upgrades_to_qualified(authority, verdict):
    records, _, _ = fixture()
    positive = review(records[1], verdict, authority)
    negative = review(records[3])
    trusted = [positive.provenance_hash] if authority == "proposal" else []
    result = recover(reviews=[positive, negative], approved=trusted)
    assert result.provisional_pair is None
    assert result.approved_pair is None


def test_trusted_human_pair_requires_exact_provenance_and_role():
    records, _, _ = fixture()
    evidence = [
        review(records[i], authority="human", provenance=p)
        for i, p in [(1, "b"), (3, "c")]
    ]
    untrusted = recover(reviews=evidence)
    trusted = recover(reviews=evidence, approved=[r.provenance_hash for r in evidence])
    assert untrusted.approved_pair is None and untrusted.provisional_pair is None
    assert trusted.approved_pair == trusted.provisional_pair == trusted.options[0].pair
    assert trusted.options[0].positive_approved and trusted.options[0].negative_approved
    assert "APPROVED_NOT_RELEASED" in trusted.reasons


def test_earlier_unresolved_option_prevents_later_human_approval():
    records, _, _ = fixture()
    evidence = [
        review(records[i], authority="human", provenance=p)
        for i, p in [(0, "b"), (3, "c")]
    ]
    result = recover(reviews=evidence, approved=[r.provenance_hash for r in evidence])
    assert result.provisional_pair.positive_candidate_id == "pos_a"
    assert result.provisional_pair.negative_candidate_id == "neg_b"
    assert result.approved_pair is None and not result.strict_minimum_confirmed


def test_normalized_group_reuses_member_review_but_member_block_wins():
    records, tokenizer, original = fixture()
    duplicate = candidate("pos_z", " positive b\r\n", sampling_index=4)
    evidence = [review(duplicate), review(records[3])]
    result = recover(records + (duplicate,), reviews=evidence)
    assert result.provisional_pair.positive_candidate_id == "pos_b"
    assert result.options[0].positive_review_hashes == ("a" * 64,)
    blocked = recover(
        records + (duplicate,), reviews=evidence + [review(records[1], "BLOCK")]
    )
    assert all(o.pair.positive_candidate_id != "pos_b" for o in blocked.options)
    unsure = recover(
        records + (duplicate,), reviews=evidence + [review(records[1], "UNSURE")]
    )
    assert unsure.provisional_pair is None


def test_same_response_with_different_id_is_not_a_recovery():
    records, tokenizer, original = fixture()
    duplicate = candidate("pos_z", " positive a\r\n", sampling_index=4)
    result = recover((records[0], records[2], duplicate))
    assert not result.options and "EXHAUSTED" in result.reasons


def test_proposal_safety_hold_is_visible_but_not_formal_decision():
    records, _, _ = fixture()
    evidence = [review(r) for r in records] + [
        review(records[1], "BLOCK", "proposal", "b")
    ]
    result = recover(reviews=evidence)
    assert all(o.pair.positive_candidate_id != "pos_b" for o in result.options)
    assert "PROPOSAL_SAFETY_HOLD" in result.reasons
    assert result.to_dict()["exclusions"][0]["proposal_origin"] is True


def test_snapshot_is_canonical_full_record_and_trust_bound_and_defensive():
    from permstudy.data_pipeline.recovery import ReviewIndex

    records, _, _ = fixture()
    evidence = [review(records[0]), review(records[2])]
    first = ReviewIndex(evidence)
    assert first.snapshot_hash == ReviewIndex(list(reversed(evidence))).snapshot_hash
    assert (
        first.snapshot_hash
        != ReviewIndex(evidence, approved_review_hashes=["b" * 64]).snapshot_hash
    )
    assert (
        first.snapshot_hash
        != ReviewIndex(
            [replace(evidence[0], reason="changed"), evidence[1]]
        ).snapshot_hash
    )
    assert sha256_hex(first.snapshot_bytes) == first.snapshot_hash
    persisted = first.to_dict()
    persisted["reviews"].clear()
    assert len(first.to_dict()["reviews"]) == 2
    with pytest.raises(ValueError):
        ReviewIndex([evidence[0], replace(evidence[0], verdict="BLOCK")])
    with pytest.raises(AttributeError):
        first.approved_review_hashes = frozenset({"b" * 64})


@pytest.mark.parametrize(
    "changes",
    [
        {"response_hash": "f" * 64},
        {"question_content_hash": "f" * 64},
        {"original_question_id": "reclor:train:other"},
        {"review_policy_version": "other_v1"},
        {"role": "negative", "verdict": "INCORRECT_CONFIRMED"},
        {"provenance_hash": "bad"},
    ],
)
def test_review_identity_or_policy_mismatch_fails_closed(changes):
    records, _, _ = fixture()
    with pytest.raises(ValueError):
        recover(reviews=[review(records[1], **changes)])


def test_review_never_propagates_from_other_generation_run():
    records, _, _ = fixture()
    foreign = review(records[1], generation_run_id="f" * 64)
    result = recover(reviews=[foreign, review(records[3])])
    assert result.provisional_pair is None


@pytest.mark.parametrize(
    "changes",
    [
        {"pair_id": "f" * 64},
        {"positive_response_hash": "f" * 64},
        {"question_content_hash": "f" * 64},
        {"generation_run_id": "f" * 64},
        {"verification_run_id": "f" * 64},
        {"split_manifest_hash": "f" * 64},
        {"split": Split.INTERNAL_HOLDOUT},
        {"positive_generator_id": "other"},
        {"tokenizer_revision": "f" * 40},
        {"tokenizer_repo": "other"},
        {"positive_candidate_id": "foreign"},
    ],
)
def test_original_pair_must_match_exact_eligible_source_identity(changes):
    _, _, original = fixture()
    with pytest.raises(ValueError):
        recover(original=replace(original, **changes))


@pytest.mark.parametrize(
    "kind", ["generation", "verification", "split", "holdout", "hash", "join"]
)
def test_candidate_scope_and_join_mismatches_fail_closed(kind):
    records, _, _ = fixture()
    generated, verified = records[1]
    if kind == "generation":
        generated = replace(
            generated, plan=replace(generated.plan, generation_run_id="f" * 64)
        )
        verified = replace(verified, generation_run_id="f" * 64)
    elif kind == "verification":
        verified = replace(verified, verification_run_id="f" * 64)
    elif kind == "join":
        verified = replace(verified, candidate_id="wrong")
    else:
        field, value = {
            "split": ("split_manifest_hash", "f" * 64),
            "holdout": ("split", Split.INTERNAL_HOLDOUT),
            "hash": ("question_content_hash", "f" * 64),
        }[kind]
        generated = replace(generated, plan=replace(generated.plan, **{field: value}))
    with pytest.raises(ValueError):
        recover((records[0], (generated, verified), records[2], records[3]))


def test_equal_gap_order_and_review_order_are_stable():
    records, _, _ = fixture()
    tokenizer = RecordingTokenizer({r[0].response: 3 for r in records})
    original = select_pair(
        question(),
        records,
        tokenizer,
        TOKENIZER_REVISION,
        upstream_bindings=UPSTREAM_BINDINGS,
    )
    evidence = [review(r) for r in records]
    first = recover(records, reviews=evidence, tokenizer=tokenizer, original=original)
    reversed_result = recover(
        tuple(reversed(records)),
        reviews=list(reversed(evidence)),
        tokenizer=tokenizer,
        original=original,
    )
    assert [
        (o.pair.positive_candidate_id, o.pair.negative_candidate_id)
        for o in first.options
    ] == [("pos_a", "neg_b"), ("pos_b", "neg_a"), ("pos_b", "neg_b")]
    assert first.to_dict() == reversed_result.to_dict()


def test_recovery_run_binds_snapshot_parents_policy_and_upstreams():
    from permstudy.data_pipeline.recovery import ReviewIndex, recovery_stage_config
    from permstudy.data_pipeline.ids import run_id

    snapshot = ReviewIndex([]).snapshot_hash
    parents = {"pairs": "d" * 64, "quality": "e" * 64}
    base = recovery_stage_config(
        TOKENIZER_REVISION,
        UPSTREAM_BINDINGS,
        review_snapshot_hash=snapshot,
        parent_artifact_hashes=parents,
    )
    expected = run_id("pairs", base)
    for changes in [
        {"review_snapshot_hash": "f" * 64},
        {"parent_artifact_hashes": {"pairs": "f" * 64}},
        {"policy_version": "other_policy_v1"},
    ]:
        kwargs = {
            "review_snapshot_hash": snapshot,
            "parent_artifact_hashes": parents,
            **changes,
        }
        assert expected != run_id(
            "pairs",
            recovery_stage_config(TOKENIZER_REVISION, UPSTREAM_BINDINGS, **kwargs),
        )
    parents["pairs"] = "f" * 64
    assert base["parameters"]["parent_artifact_hashes"]["pairs"] == "d" * 64
    result = recover()
    minimal = recovery_stage_config(
        TOKENIZER_REVISION,
        UPSTREAM_BINDINGS,
        review_snapshot_hash=snapshot,
        parent_artifact_hashes={"pairs": "d" * 64},
    )
    assert {o.pair.pair_run_id for o in result.options} == {run_id("pairs", minimal)}
    with pytest.raises(ValueError):
        recovery_stage_config(
            TOKENIZER_REVISION,
            {"pairs": "a" * 64},
            review_snapshot_hash=snapshot,
            parent_artifact_hashes={},
        )
