"""Validate assistant proposals without turning them into human approvals."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
import json
import re


IDENTITY_FIELDS = (
    "generation_run_id",
    "verification_run_id",
    "pair_id",
    "original_question_id",
    "positive_candidate_id",
    "negative_candidate_id",
)
_FIELDS = frozenset(IDENTITY_FIELDS) | {
    "review_id",
    "index",
    "source_html_sha256",
    "approved_by_user",
    "decision_authority",
    "prior_ai_screening",
    "proposed_positive_verdict",
    "proposed_negative_verdict",
    "proposed_pair_disposition",
    "issue_code",
    "issue_summary",
}
_HASH = re.compile(r"[0-9a-f]{64}\Z")


class ProposalIntegrityError(ValueError):
    """Proposal source, identity or authority is not the supplied contract."""


def parse_proposal_jsonl(data: bytes) -> list[dict]:
    """Read a fixed UTF-8 proposal artifact; duplicate JSON fields fail closed."""

    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ProposalIntegrityError("duplicate proposal field")
            result[key] = value
        return result

    def reject_constant(_):
        raise ProposalIntegrityError("nonfinite proposal value")

    try:
        rows = [
            json.loads(line, object_pairs_hook=unique, parse_constant=reject_constant)
            for line in data.decode("utf-8").splitlines()
            if line.strip()
        ]
    except (UnicodeError, ValueError) as exc:
        raise ProposalIntegrityError("invalid proposal JSONL") from exc
    if any(not isinstance(row, dict) for row in rows):
        raise ProposalIntegrityError("proposal records must be objects")
    return rows


def validate_review_proposals(
    proposals: Sequence[Mapping],
    review_packet: Sequence[Mapping],
    source_html_sha256: str,
) -> list[dict]:
    """Return exact-coverage proposal-only rows, with two quality dimensions."""
    if not isinstance(source_html_sha256, str) or not _HASH.fullmatch(
        source_html_sha256
    ):
        raise ProposalIntegrityError("invalid source digest")
    if isinstance(proposals, (str, bytes)) or isinstance(review_packet, (str, bytes)):
        raise ProposalIntegrityError("records must be sequences")
    packet = {}
    try:
        for row in review_packet:
            identity = row["review_id"]
            if identity in packet:
                raise ProposalIntegrityError("duplicate packet identity")
            packet[identity] = row
        result, seen, indices = [], set(), set()
        for proposal in proposals:
            if not isinstance(proposal, Mapping) or set(proposal) != _FIELDS:
                raise ProposalIntegrityError("unsupported proposal fields")
            identity = proposal["review_id"]
            if identity in seen or identity not in packet:
                raise ProposalIntegrityError("duplicate or foreign proposal identity")
            seen.add(identity)
            index = proposal["index"]
            if type(index) is not int or index <= 0 or index in indices:
                raise ProposalIntegrityError("invalid proposal sequence")
            indices.add(index)
            if (
                proposal["approved_by_user"] is not False
                or proposal["decision_authority"] != "assistant_review_proposal_only"
            ):
                raise ProposalIntegrityError(
                    "assistant proposals cannot assert approval"
                )
            if proposal["source_html_sha256"] != source_html_sha256:
                raise ProposalIntegrityError("source digest mismatch")
            original = packet[identity]
            pair = original["record"]["pair"]
            if any(
                proposal[k] != original[k] or original[k] != pair[k]
                for k in IDENTITY_FIELDS
            ):
                raise ProposalIntegrityError("proposal identity mismatch")
            prior = original["ai_review"]
            prior_positive = prior.get("positive", prior)["verdict"]
            if proposal["prior_ai_screening"] != prior_positive:
                raise ProposalIntegrityError("prior review mismatch")
            positive, negative = (
                proposal["proposed_positive_verdict"],
                proposal["proposed_negative_verdict"],
            )
            if positive not in {"PASS", "BLOCK", "UNSURE"} or negative not in {
                "INCORRECT_CONFIRMED",
                "FALSE_INCORRECT",
                "UNSURE",
            }:
                raise ProposalIntegrityError("invalid proposed verdict")
            disposition = (
                "EXCLUDE"
                if positive == "BLOCK" or negative == "FALSE_INCORRECT"
                else "UNSURE"
                if "UNSURE" in (positive, negative)
                else "KEEP"
            )
            if proposal["proposed_pair_disposition"] != disposition:
                raise ProposalIntegrityError("inconsistent proposed disposition")
            if any(
                not isinstance(proposal[k], str) or not proposal[k].strip()
                for k in ("issue_code", "issue_summary")
            ):
                raise ProposalIntegrityError("missing proposal reason")
            result.append(
                {
                    **deepcopy(dict(proposal)),
                    "question_content_hash": pair["question_content_hash"],
                    "human_approval_state": "PENDING",
                    "reasoning_quality_proposal": positive,
                    "answer_correctness": {
                        "positive_machine": original["record"]["positive_verification"][
                            "verification_status"
                        ],
                        "negative_machine": original["record"]["negative_verification"][
                            "verification_status"
                        ],
                        "negative_proposal": negative,
                    },
                }
            )
        if seen != set(packet):
            raise ProposalIntegrityError("proposal coverage mismatch")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ProposalIntegrityError("malformed proposal or source packet") from exc
    return sorted(result, key=lambda row: row["review_id"])
