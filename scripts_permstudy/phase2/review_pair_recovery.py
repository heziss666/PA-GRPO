"""Offline candidate-review import and replay over the existing selector.

AI annotations never become human authority. A signed original adjudication is
trusted only when its artifact SHA256 is supplied independently by the caller.
"""

from collections import Counter
from pathlib import Path

from permstudy.data_pipeline.canonical import canonical_json_bytes, sha256_hex
from permstudy.data_pipeline.ids import run_id
from permstudy.data_pipeline.recovery import CandidateReview, REVIEW_POLICY_VERSION
from permstudy.data_pipeline.review_proposals import (
    parse_proposal_jsonl,
    validate_review_proposals,
)
from scripts_permstudy.data import _common as io
from scripts_permstudy.phase2 import recover_pairs as recovery

IMPORT_VERSION = "candidate_review_import_replay_v1"
_KEY = (
    "generation_run_id",
    "verification_run_id",
    "candidate_id",
    "question_content_hash",
    "response_hash",
    "role",
    "review_policy_version",
)
_DECISION_FIELDS = {
    "review_id",
    "verdict",
    "answer_correctness",
    "reasoning_quality",
    "reason_code",
    "reason",
    "authority",
    "approved_by_user",
}


def review_id(row):
    return sha256_hex(canonical_json_bytes({k: row[k] for k in _KEY}))


def import_ai_reviews(rows, queue, provenance_hash):
    if not io.HASH.fullmatch(provenance_hash):
        raise io.IntegrityError()
    lookup = {review_id(row): row for row in queue}
    if len(lookup) != len(queue):
        raise io.IntegrityError()
    result = []
    seen = set()
    for row in rows:
        if (
            set(row) != _DECISION_FIELDS
            or row["authority"] != "ai_screen"
            or row["approved_by_user"] is not False
            or row["review_id"] not in lookup
            or row["review_id"] in seen
        ):
            raise io.IntegrityError()
        seen.add(row["review_id"])
        source = lookup[row["review_id"]]
        if (
            source["split"] != "train"
            or source["review_policy_version"] != REVIEW_POLICY_VERSION
            or source.get("review_id", row["review_id"]) != row["review_id"]
            or any(
                not isinstance(row[k], str) or not row[k].strip()
                for k in ("reason_code", "reason")
            )
        ):
            raise io.IntegrityError()
        answer, quality, verdict = (
            row["answer_correctness"],
            row["reasoning_quality"],
            row["verdict"],
        )
        if answer not in {"CORRECT", "INCORRECT", "UNSURE"} or quality not in {
            "PASS",
            "BLOCK",
            "UNSURE",
        }:
            raise io.IntegrityError()
        positive = source["role"] == "positive"
        valid = (
            (
                verdict == "PASS"
                and answer == "CORRECT"
                and quality == "PASS"
                or verdict == "BLOCK"
                and (answer == "INCORRECT" or quality == "BLOCK")
                or verdict == "UNSURE"
                and (answer == "UNSURE" or quality == "UNSURE")
            )
            if positive
            else (
                verdict == "INCORRECT_CONFIRMED"
                and answer == "INCORRECT"
                or verdict == "FALSE_INCORRECT"
                and answer == "CORRECT"
                or verdict == "UNSURE"
                and answer == "UNSURE"
            )
        )
        if not valid:
            raise io.IntegrityError()
        result.append(
            CandidateReview(
                source["generation_run_id"],
                source["verification_run_id"],
                source["original_question_id"],
                source["question_content_hash"],
                source["candidate_id"],
                source["response_hash"],
                source["role"],
                verdict,
                source["review_policy_version"],
                "ai_screen",
                provenance_hash,
                f"{row['reason_code']}: {row['reason']} [answer={answer}; reasoning={quality}]",
            )
        )
    if seen != set(lookup):
        raise io.IntegrityError()
    return sorted(result, key=lambda r: (r.generation_run_id, r.candidate_id, r.role))


def validate_signoff(signed, proposals, proposal_hash, *, artifact_hash, approved_hash):
    fields = {
        "schema_version",
        "authority",
        "confirmation",
        "confirmation_source",
        "proposals_sha256",
        "source_html_sha256",
        "approved_by_user",
        "decisions",
    }
    if (
        not approved_hash
        or approved_hash != artifact_hash
        or not io.HASH.fullmatch(approved_hash)
        or set(signed) != fields
        or signed["schema_version"] != "pair_proposal_user_signoff_v1"
        or signed["authority"] != "human"
        or signed["approved_by_user"] is not True
        or signed["proposals_sha256"] != proposal_hash
        or any(
            not isinstance(signed[k], str) or not signed[k].strip()
            for k in ("confirmation", "confirmation_source")
        )
    ):
        raise io.IntegrityError()
    lookup = {p["review_id"]: p for p in proposals}
    seen = set()
    identity = (
        "review_id",
        "pair_id",
        "generation_run_id",
        "verification_run_id",
        "original_question_id",
        "question_content_hash",
        "positive_candidate_id",
        "negative_candidate_id",
    )
    for decision in signed["decisions"]:
        if set(decision) != {
            *identity,
            "positive_verdict",
            "negative_verdict",
            "pair_disposition",
            "reason",
        }:
            raise io.IntegrityError()
        p = lookup.get(decision["review_id"])
        if (
            p is None
            or decision["review_id"] in seen
            or signed["source_html_sha256"] != p["source_html_sha256"]
        ):
            raise io.IntegrityError()
        seen.add(decision["review_id"])
        if (
            any(decision[k] != p[k] for k in identity)
            or any(
                decision[k] != p["proposed_" + k]
                for k in ("positive_verdict", "negative_verdict", "pair_disposition")
            )
            or decision["reason"] != p["issue_summary"]
        ):
            raise io.IntegrityError()
    if seen != set(lookup):
        raise io.IntegrityError()
    return signed["decisions"]


def validate_queue_records(queue, cohorts):
    actual = {
        (c.plan.generation_run_id, c.plan.candidate_id): (cohort, c, v)
        for cohort in cohorts
        for records in cohort["joined"].values()
        for c, v in records
    }
    for row in queue:
        key = (row["generation_run_id"], row["candidate_id"])
        if key not in actual:
            raise io.IntegrityError()
        cohort, c, v = actual[key]
        q = cohort["questions"][c.plan.original_question_id]
        p = cohort["pairs"].get(row["original_pair_id"])
        if (
            p is None
            or p.original_question_id != q.original_question_id
            or row["candidate"] != c.to_dict()
            or row["question"] != q.to_dict()
            or row["verification"] != v.to_dict()
            or row["original_question_id"] != q.original_question_id
            or row["question_content_hash"] != q.question_content_hash
            or row["verification_run_id"] != v.verification_run_id
            or row["response_hash"] != recovery._response_hash(c)
            or row["split"] != "train"
            or c.plan.split.value != "train"
            or row["split_manifest_hash"] != c.plan.split_manifest_hash
            or c.finish_reason == "length"
            or v.verification_status.value not in {"correct", "incorrect"}
            or row["role"]
            != ("positive" if v.verification_status.value == "correct" else "negative")
        ):
            raise io.IntegrityError()


def _read_rows(root, ref):
    # Raw assistant decisions use strict JSON; persisted queues also verify their record hashes.
    if not ref.relative_path.endswith(".jsonl"):
        raise io.IntegrityError()
    raw = io.rooted(root, ref.relative_path).read_bytes()
    rows = parse_proposal_jsonl(raw)
    if any("record_hash" in row for row in rows):
        rows = [
            {k: v for k, v in row.items() if k != "record_hash"}
            for row in io.scan_jsonl(io.rooted(root, ref.relative_path)).records
        ]
    return rows


def replay(
    root, inputs_path, inputs_sha256, *, approved_signoff_sha256=None, tokenizer=None
):
    path = io.rooted(root, inputs_path)
    if (
        not io.HASH.fullmatch(inputs_sha256)
        or sha256_hex(path.read_bytes()) != inputs_sha256
    ):
        raise io.IntegrityError()
    inputs = io.read_json(path)
    if (
        set(inputs)
        != {
            "schema_version",
            "scope",
            "parent_summary",
            "review_queue",
            "ai_results",
            "signoff",
        }
        or inputs["schema_version"] != "candidate_review_replay_inputs_v1"
    ):
        raise io.IntegrityError()
    refs = {
        k: recovery._reference(root, inputs[k])
        for k in ("scope", "parent_summary", "review_queue")
    }
    ai_refs = [recovery._reference(root, raw) for raw in inputs["ai_results"]]
    if len({r.relative_path for r in ai_refs}) != len(ai_refs):
        raise io.IntegrityError()
    scope, source_refs = recovery.load_scope(
        root, refs["scope"].relative_path, refs["scope"].sha256
    )
    parent = io.read_json(io.rooted(root, refs["parent_summary"].relative_path))
    if parent["scope_sha256"] != refs["scope"].sha256:
        raise io.IntegrityError()
    parent_queue_ref = recovery._reference(root, parent["queue_artifact"])
    parent_queue = _read_rows(root, parent_queue_ref)
    source_queue = {review_id(r): r for r in parent_queue}
    queue = _read_rows(root, refs["review_queue"])
    for row in queue:
        base = source_queue.get(review_id(row))
        if base is None or any(row.get(k) != v for k, v in base.items()):
            raise io.IntegrityError()
    if len({review_id(r) for r in queue}) != len(queue):
        raise io.IntegrityError()
    proposals = _read_rows(root, recovery._reference(root, parent["proposal_artifact"]))
    decisions = []
    trust = ()
    if inputs["signoff"] is not None:
        signed_ref = recovery._reference(root, inputs["signoff"])
        refs["signoff"] = signed_ref
        decisions = validate_signoff(
            io.read_json(io.rooted(root, signed_ref.relative_path)),
            proposals,
            parent["proposal_artifact"]["sha256"],
            artifact_hash=signed_ref.sha256,
            approved_hash=approved_signoff_sha256,
        )
        trust = (signed_ref.sha256,)
    elif approved_signoff_sha256:
        raise io.IntegrityError()
    cohorts = [recovery.load_cohort(root, item) for item in scope["cohorts"]]
    recovery.validate_cohort_questions(cohorts)
    packet = _read_rows(root, recovery._reference(root, scope["review_packet"]))
    recovery.validate_packet_records(packet, cohorts)
    source_proposals = _read_rows(root, recovery._reference(root, scope["proposals"]))
    validated = validate_review_proposals(
        source_proposals, packet, scope["review_html"]["sha256"]
    )
    if canonical_json_bytes(validated) != canonical_json_bytes(proposals):
        raise io.IntegrityError()
    validate_queue_records(queue, cohorts)
    reviews = []
    seen = set()
    queue_by_id = {review_id(r): r for r in queue}
    raw_decisions = []
    for ref in ai_refs:
        rows = _read_rows(root, ref)
        ids = [r["review_id"] for r in rows]
        if (
            len(set(ids)) != len(ids)
            or seen.intersection(ids)
            or not set(ids) <= set(queue_by_id)
        ):
            raise io.IntegrityError()
        reviews.extend(
            import_ai_reviews(rows, [queue_by_id[i] for i in ids], ref.sha256)
        )
        seen.update(ids)
        raw_decisions.extend(rows)
    if seen != set(queue_by_id):
        raise io.IntegrityError()
    all_candidates = {
        c.plan.key: (c, v)
        for cohort in cohorts
        for joined in cohort["joined"].values()
        for c, v in joined
    }
    for decision in decisions:
        for role in ("positive", "negative"):
            c, v = all_candidates[
                (decision["generation_run_id"], decision[role + "_candidate_id"])
            ]
            if (
                c.plan.original_question_id != decision["original_question_id"]
                or c.plan.question_content_hash != decision["question_content_hash"]
                or v.verification_run_id != decision["verification_run_id"]
            ):
                raise io.IntegrityError()
            reviews.append(
                recovery._review(
                    c,
                    v,
                    role,
                    decision[role + "_verdict"],
                    "human",
                    trust[0],
                    decision["reason"],
                )
            )
    if tokenizer is None:
        from scripts_permstudy.data.build_reasoning_pairs import (
            load_tokenizer,
            validate_tokenizer,
        )

        tokenizer = load_tokenizer(recovery.phase2.PAIR_TOKENIZER_REVISION, root)
        validate_tokenizer(tokenizer, recovery.phase2.PAIR_TOKENIZER_REVISION)
    batch = run_id(
        "pair_recovery_review_replay",
        dict(
            import_version=IMPORT_VERSION,
            inputs_sha256=inputs_sha256,
            approved_signoff_sha256=approved_signoff_sha256,
        ),
    )
    prefix = f"phase2/pair_recovery_review/{batch}"
    results = []
    confirmed = []
    provisional = []
    exhausted = []
    next_queue = []
    shared = [*refs.values(), *ai_refs, parent_queue_ref, io.artifact(root, path)]
    for cohort in cohorts:
        cohort["replay_inputs_hash"] = inputs_sha256
        cohort["input_refs"] = [
            *shared,
            *[recovery._reference(root, scope[k]) for k in recovery._INPUT_ROLES],
        ]
        cohort["proposals_hash"] = scope["proposals"]["sha256"]
        original = {
            d["pair_id"]: d["pair_disposition"]
            for d in decisions
            if d["pair_id"] in cohort["pairs"]
        }
        result = recovery.process_cohort(
            root,
            cohort,
            proposals,
            refs["scope"].sha256,
            tokenizer,
            imported_reviews=reviews,
            approved_review_hashes=trust,
            original_decisions=original,
        )
        io.load_manifest(root, result["manifest_path"], "pairs")
        pairs_dir = Path(result["manifest_path"]).parent.as_posix()
        confirmed.extend(
            _read_rows(
                root,
                io.artifact(
                    root, io.rooted(root, pairs_dir + "/confirmed_originals.jsonl")
                ),
            )
        )
        provisional.extend(
            _read_rows(
                root,
                io.artifact(
                    root, io.rooted(root, pairs_dir + "/provisional_pairs.jsonl")
                ),
            )
        )
        outcomes = _read_rows(
            root,
            io.artifact(root, io.rooted(root, pairs_dir + "/recovery_results.jsonl")),
        )
        candidate_queue = {(r["candidate_id"], r["role"]): r for r in result["queue"]}
        for outcome in outcomes:
            if outcome["provisional_pair"] is not None:
                continue
            if "EXHAUSTED" in outcome["reasons"]:
                exhausted.append(outcome)
                continue
            for option in outcome["options"]:
                if "UNSURE" in (option["positive_status"], option["negative_status"]):
                    continue
                ids = [
                    (option["pair"][role + "_candidate_id"], role)
                    for role in ("positive", "negative")
                    if option[role + "_status"] == "UNREVIEWED"
                ]
                if ids:
                    next_queue.extend(candidate_queue[key] for key in ids)
                    break
        results.append({k: v for k, v in result.items() if k != "queue"})
    if len({p["original_question_id"] for p in provisional}) != len(provisional):
        raise io.IntegrityError()
    next_by_id = {review_id(r): r for r in next_queue}
    next_queue = [{**next_by_id[k], "review_id": k} for k in sorted(next_by_id)]
    outputs = {
        name: recovery._persist_rows(root, f"{prefix}/{name}.jsonl", rows).to_dict()
        for name, rows in (
            ("confirmed-originals", confirmed),
            ("provisional-replacements", provisional),
            (
                "pending-signoff",
                [
                    {
                        "pair": p,
                        "status": "AI_QUALIFIED_AWAITING_HUMAN_SIGNOFF",
                        "training_authorized": False,
                    }
                    for p in provisional
                ],
            ),
            ("next-review-queue", next_queue),
            ("exhausted", exhausted),
        )
    }
    for ref in (*source_refs, *shared):
        io.verify_artifact_ref(root, ref)
    summary = dict(
        status="AI_REVIEW_REPLAY_COMPLETE_NO_RELEASE",
        run_id=batch,
        parent_run_id=parent["run_id"],
        scope_sha256=refs["scope"].sha256,
        inputs_sha256=inputs_sha256,
        original_decision_counts=dict(
            Counter(d["pair_disposition"] for d in decisions)
        ),
        ai_candidate_verdict_counts=dict(Counter(r["verdict"] for r in raw_decisions)),
        ai_reviewed_candidates=len(raw_decisions),
        originals_confirmed=len(confirmed),
        replacement_provisional=len(provisional),
        replacement_human_approved=0,
        next_priority_candidates=len(next_queue),
        exhausted_questions=len(exhausted),
        training_authorized=False,
        sources_unchanged=True,
        cohorts=results,
        artifacts=outputs,
    )
    io.persist_bytes(root, f"{prefix}/summary.json", canonical_json_bytes(summary), 1)
    return summary


def build_parser():
    parser = io.parser("review_pair_recovery")
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--inputs-sha256", required=True)
    parser.add_argument("--approved-signoff-sha256")
    return parser


def main(argv=None):
    return io.execute(
        build_parser,
        lambda args, root: io.checked(
            replay,
            root,
            args.inputs,
            args.inputs_sha256,
            approved_signoff_sha256=args.approved_signoff_sha256,
            integrity=True,
        ),
        argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
