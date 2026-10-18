"""Conservative, review-bound alternatives to an immutable original pair.

Recovery stages review candidates; even an approved result does not release data
for training or export. Human trust is supplied independently as artifact hashes.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import re

from .canonical import canonical_json_bytes, sha256_hex
from .ids import run_id
from .pairs import (
    PairIntegrityError,
    VerifiedCandidate,
    _eligible_candidates,
    _validate_question_scope,
    build_dedup_groups,
    pair_stage_config,
    select_pair,
)
from .schema import PairRecord, QuestionRecord, Split, VerificationStatus


REVIEW_POLICY_VERSION = "candidate_reasoning_and_label_quality_v1"
RECOVERY_VERSION = "candidate_backup_recovery_v1"
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_VERDICTS = {
    "positive": {"PASS", "BLOCK", "UNSURE"},
    "negative": {"INCORRECT_CONFIRMED", "FALSE_INCORRECT", "UNSURE"},
}


def _hash(value, field):
    if not isinstance(value, str) or not _HASH.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase SHA256 digest")


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text")


@dataclass(frozen=True)
class CandidateReview:
    generation_run_id: str
    verification_run_id: str
    original_question_id: str
    question_content_hash: str
    candidate_id: str
    response_hash: str
    role: str
    verdict: str
    review_policy_version: str
    authority: str
    provenance_hash: str
    reason: str

    def __post_init__(self):
        for field, value in asdict(self).items():
            _text(value, field)
        for field in (
            "generation_run_id",
            "verification_run_id",
            "question_content_hash",
            "response_hash",
            "provenance_hash",
        ):
            _hash(getattr(self, field), field)
        if self.role not in _VERDICTS or self.verdict not in _VERDICTS[self.role]:
            raise ValueError("review role/verdict mismatch")
        if self.authority not in {"ai_screen", "proposal", "human"}:
            raise ValueError("invalid review authority")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True, init=False)
class ReviewIndex:
    """Canonical immutable snapshot of evidence and independently trusted hashes."""

    reviews: tuple[CandidateReview, ...]
    review_policy_version: str
    approved_review_hashes: frozenset[str]
    snapshot_bytes: bytes
    snapshot_hash: str

    def __init__(
        self,
        reviews: Sequence[CandidateReview],
        *,
        review_policy_version=REVIEW_POLICY_VERSION,
        approved_review_hashes: Collection[str] = (),
    ):
        _text(review_policy_version, "review_policy_version")
        if isinstance(reviews, (str, bytes)) or not isinstance(reviews, Sequence):
            raise TypeError("reviews must be a sequence")
        if isinstance(approved_review_hashes, (str, bytes)) or not isinstance(
            approved_review_hashes, Collection
        ):
            raise TypeError("approved_review_hashes must be a collection")
        for digest in approved_review_hashes:
            _hash(digest, "approved review hash")
        seen = {}
        for review in reviews:
            if not isinstance(review, CandidateReview):
                raise TypeError("reviews must contain CandidateReview records")
            if review.review_policy_version != review_policy_version:
                raise ValueError("review policy mismatch")
            key = (
                review.generation_run_id,
                review.verification_run_id,
                review.candidate_id,
                review.role,
                review.authority,
                review.review_policy_version,
            )
            if key in seen and seen[key] != review:
                raise ValueError("conflicting duplicate review identity")
            seen[key] = review
        object.__setattr__(
            self,
            "reviews",
            tuple(
                sorted(seen.values(), key=lambda r: canonical_json_bytes(r.to_dict()))
            ),
        )
        object.__setattr__(self, "review_policy_version", review_policy_version)
        object.__setattr__(
            self, "approved_review_hashes", frozenset(approved_review_hashes)
        )
        object.__setattr__(self, "snapshot_bytes", canonical_json_bytes(self.to_dict()))
        object.__setattr__(self, "snapshot_hash", sha256_hex(self.snapshot_bytes))

    def to_dict(self):
        return {
            "review_policy_version": self.review_policy_version,
            "approved_review_hashes": sorted(self.approved_review_hashes),
            "reviews": [r.to_dict() for r in self.reviews],
        }


def recovery_stage_config(
    tokenizer_revision,
    upstream_bindings,
    *,
    review_snapshot_hash,
    parent_artifact_hashes,
    policy_version=REVIEW_POLICY_VERSION,
):
    """Bind review policy, evidence and all parents to the ordinary pair contract."""
    _hash(review_snapshot_hash, "review_snapshot_hash")
    _text(policy_version, "policy_version")
    if isinstance(parent_artifact_hashes, Mapping):
        for key, value in parent_artifact_hashes.items():
            _text(key, "parent artifact role")
            _hash(value, "parent artifact hash")
        parents = {k: parent_artifact_hashes[k] for k in sorted(parent_artifact_hashes)}
    elif isinstance(parent_artifact_hashes, Collection) and not isinstance(
        parent_artifact_hashes, (str, bytes)
    ):
        for value in parent_artifact_hashes:
            _hash(value, "parent artifact hash")
        parents = sorted(set(parent_artifact_hashes))
    else:
        raise TypeError("parent_artifact_hashes must be a mapping or collection")
    config = pair_stage_config(tokenizer_revision, upstream_bindings)
    config["parameters"].update(
        {
            "recovery_version": RECOVERY_VERSION,
            "review_policy_version": policy_version,
            "review_snapshot_hash": review_snapshot_hash,
            "parent_artifact_hashes": parents,
        }
    )
    return config


@dataclass(frozen=True)
class RecoveryOption:
    pair: PairRecord
    rank: int
    positive_status: str
    negative_status: str
    positive_approved: bool
    negative_approved: bool
    positive_member_keys: tuple[tuple[str, str], ...]
    negative_member_keys: tuple[tuple[str, str], ...]
    positive_review_hashes: tuple[str, ...]
    negative_review_hashes: tuple[str, ...]
    review_snapshot_hash: str

    def to_dict(self):
        payload = asdict(self)
        payload["pair"] = self.pair.to_dict()
        return payload


@dataclass(frozen=True)
class RecoveryResult:
    options: tuple[RecoveryOption, ...]
    provisional_pair: PairRecord | None
    approved_pair: PairRecord | None
    strict_minimum_confirmed: bool
    reasons: tuple[str, ...]
    exclusions: tuple[dict, ...]
    review_snapshot_hash: str

    def to_dict(self):
        return {
            "options": [o.to_dict() for o in self.options],
            "provisional_pair": self.provisional_pair.to_dict()
            if self.provisional_pair
            else None,
            "approved_pair": self.approved_pair.to_dict()
            if self.approved_pair
            else None,
            "strict_minimum_confirmed": self.strict_minimum_confirmed,
            "reasons": list(self.reasons),
            "exclusions": [dict(e) for e in self.exclusions],
            "review_snapshot_hash": self.review_snapshot_hash,
        }


def _group_evidence(group, reviews):
    positive = group.verification_status is VerificationStatus.CORRECT
    good, bad = (
        ("PASS", "BLOCK") if positive else ("INCORRECT_CONFIRMED", "FALSE_INCORRECT")
    )
    matched = [
        r
        for r in reviews.reviews
        if (r.generation_run_id, r.candidate_id) in group.member_keys
    ]
    hashes = tuple(sorted({r.provenance_hash for r in matched}))
    blocked = [r for r in matched if r.verdict == bad]
    if blocked:
        return (
            bad,
            False,
            hashes,
            {
                "response_hash": group.response_hash,
                "role": "positive" if positive else "negative",
                "status": bad,
                "proposal_origin": all(r.authority == "proposal" for r in blocked),
                "review_hashes": list(hashes),
            },
        )
    # An uncertain/conflicting member cannot be silently replaced by a looser pass.
    if any(r.verdict == "UNSURE" for r in matched):
        return "UNSURE", False, hashes, None
    trusted = [
        r
        for r in matched
        if r.authority == "human"
        and r.provenance_hash in reviews.approved_review_hashes
    ]
    qualified = any(
        r.verdict == good and r.authority == "ai_screen" for r in matched
    ) or bool(trusted)
    return good if qualified else "UNREVIEWED", bool(trusted), hashes, None


def _validate_reviews(records, eligible, reviews):
    by_key = {
        (c.plan.generation_run_id, c.plan.candidate_id): (c, v) for c, v in records
    }
    eligible_by_key = {e.key: e for e in eligible}
    for review in reviews.reviews:
        key = (review.generation_run_id, review.candidate_id)
        if key not in by_key:
            continue
        candidate, verification = by_key[key]
        if (
            review.verification_run_id != verification.verification_run_id
            or review.original_question_id != candidate.plan.original_question_id
            or review.question_content_hash != candidate.plan.question_content_hash
        ):
            raise PairIntegrityError("review candidate/question/run identity mismatch")
        if key not in eligible_by_key:
            continue
        item = eligible_by_key[key]
        role = (
            "positive"
            if verification.verification_status is VerificationStatus.CORRECT
            else "negative"
        )
        if review.response_hash != item.response_hash or review.role != role:
            raise PairIntegrityError("review response/role identity mismatch")


def _validate_original(
    question, original, records, eligible, tokenizer, revision, upstream_bindings
):
    if not isinstance(original, PairRecord):
        raise TypeError("original_pair must be a PairRecord")
    original.validate()
    if original.split is not Split.TRAIN or any(
        c.plan.split is not Split.TRAIN for c, _ in records
    ):
        raise PairIntegrityError("recovery requires TRAIN split")
    by_id = {e.candidate.plan.candidate_id: e for e in eligible}
    try:
        positive = by_id[original.positive_candidate_id]
        negative = by_id[original.negative_candidate_id]
    except KeyError as exc:
        raise PairIntegrityError(
            "original pair must reference eligible candidates"
        ) from exc
    rebuilt = select_pair(
        question,
        (
            (positive.candidate, positive.verification),
            (negative.candidate, negative.verification),
        ),
        tokenizer,
        revision,
        upstream_bindings=upstream_bindings,
    )
    if rebuilt is None or replace(original, pair_run_id=rebuilt.pair_run_id) != rebuilt:
        raise PairIntegrityError(
            "original pair semantic/content/lineage identity mismatch"
        )


def recover_pair(
    question: QuestionRecord,
    verified_candidates: Sequence[VerifiedCandidate],
    tokenizer,
    tokenizer_revision,
    *,
    original_pair: PairRecord,
    reviews: ReviewIndex,
    upstream_bindings,
    parent_artifact_hashes,
) -> RecoveryResult:
    """Enumerate all surviving replacements; stage at most one qualified pair."""
    if not isinstance(question, QuestionRecord):
        raise TypeError("question must be a QuestionRecord")
    if not isinstance(reviews, ReviewIndex):
        raise TypeError("reviews must be a ReviewIndex")
    question.validate()
    config = recovery_stage_config(
        tokenizer_revision,
        upstream_bindings,
        review_snapshot_hash=reviews.snapshot_hash,
        parent_artifact_hashes=parent_artifact_hashes,
        policy_version=reviews.review_policy_version,
    )
    records = tuple(verified_candidates)
    _validate_question_scope(question, records)
    eligible = _eligible_candidates(records)
    groups = build_dedup_groups(records)
    _validate_original(
        question,
        original_pair,
        records,
        eligible,
        tokenizer,
        tokenizer_revision,
        upstream_bindings,
    )
    _validate_reviews(records, eligible, reviews)
    by_key = {e.key: (e.candidate, e.verification) for e in eligible}
    survivors, exclusions = [], []
    for group in groups:
        status, approved, hashes, exclusion = _group_evidence(group, reviews)
        if exclusion:
            exclusions.append(exclusion)
        else:
            survivors.append((group, status, approved, hashes))
    positives = [
        g for g in survivors if g[0].verification_status is VerificationStatus.CORRECT
    ]
    negatives = [
        g for g in survivors if g[0].verification_status is VerificationStatus.INCORRECT
    ]
    options = []
    for positive in positives:
        for negative in negatives:
            pg, ps, pa, ph = positive
            ng, ns, na, nh = negative
            if (pg.response_hash, ng.response_hash) == (
                original_pair.positive_response_hash,
                original_pair.negative_response_hash,
            ):
                continue
            if pg.response_hash == ng.response_hash:
                continue
            pair = select_pair(
                question,
                (by_key[pg.representative_key], by_key[ng.representative_key]),
                tokenizer,
                tokenizer_revision,
                upstream_bindings=upstream_bindings,
            )
            pair = replace(pair, pair_run_id=run_id("pairs", config))
            options.append(
                RecoveryOption(
                    pair,
                    0,
                    ps,
                    ns,
                    pa,
                    na,
                    pg.member_keys,
                    ng.member_keys,
                    ph,
                    nh,
                    reviews.snapshot_hash,
                )
            )
    options.sort(
        key=lambda o: (
            abs(o.pair.positive_token_count - o.pair.negative_token_count),
            o.pair.positive_candidate_id,
            o.pair.negative_candidate_id,
        )
    )
    options = tuple(replace(o, rank=i) for i, o in enumerate(options, 1))
    qualified = next(
        (
            o
            for o in options
            if o.positive_status == "PASS"
            and o.negative_status == "INCORRECT_CONFIRMED"
        ),
        None,
    )
    strict = qualified is not None and qualified.rank == 1
    approved = (
        qualified.pair
        if strict and qualified.positive_approved and qualified.negative_approved
        else None
    )
    reasons = []
    if not positives:
        reasons.append("NO_ALT_POSITIVE")
    if not negatives:
        reasons.append("NO_ALT_NEGATIVE")
    if not options:
        reasons.append("EXHAUSTED")
    if any(
        o.positive_status in {"UNREVIEWED", "UNSURE"}
        or o.negative_status in {"UNREVIEWED", "UNSURE"}
        for o in options
    ):
        reasons.append("UNREVIEWED_ALTERNATIVES")
    if qualified:
        reasons.append("PROVISIONAL_ELIGIBLE")
    if approved:
        reasons.append("APPROVED_NOT_RELEASED")
    if any(e["proposal_origin"] for e in exclusions):
        reasons.append("PROPOSAL_SAFETY_HOLD")
    return RecoveryResult(
        options,
        qualified.pair if qualified else None,
        approved,
        strict,
        tuple(reasons),
        tuple(exclusions),
        reviews.snapshot_hash,
    )
