"""CPU-only, immutable candidate recovery; never a training release.

Inputs are explicitly SHA-pinned private artifacts. Assistant proposals supply
only conservative safety holds. This command accepts no human-trust override.
"""

from collections import Counter, defaultdict
import json

from permstudy.data_pipeline.canonical import (
    canonical_json_bytes,
    normalize_text_v1,
    sha256_hex,
)
from permstudy.data_pipeline.ids import run_id
from permstudy.data_pipeline import pairs
from permstudy.data_pipeline.recovery import (
    CandidateReview,
    ReviewIndex,
    REVIEW_POLICY_VERSION,
    RECOVERY_VERSION,
    recover_pair,
    recovery_stage_config,
)
from permstudy.data_pipeline.recovery_equivalence import (
    equivalence_hold,
    EQUIVALENCE_POLICY_VERSION,
)
from permstudy.data_pipeline.review_proposals import (
    parse_proposal_jsonl,
    validate_review_proposals,
)
from permstudy.data_pipeline.schema import ArtifactRef, PairRecord, Source, Split
from permstudy.data_pipeline.verification.math import (
    extract_math_gold,
    extract_math_candidate,
)
from scripts_permstudy.data import _common as io
from scripts_permstudy.phase2 import run_real_smoke as phase2


SCOPE_SCHEMA = "pair_recovery_scope_v1"
_INPUT_ROLES = ("proposals", "review_packet", "review_html", "execution_report")
_COHORT_ROLES = (
    "verification_manifest",
    "pairs_manifest",
    "quality_report",
    "inspection",
)


def _persist_rows(root, path, rows):
    # Normalize nested tuples before immutable replay comparison by existing I/O.
    payload = [r.to_dict() if hasattr(r, "to_dict") else r for r in rows]
    return io.persist_records(root, path, json.loads(canonical_json_bytes(payload)))


def _reference(root, raw):
    ref = io.checked(ArtifactRef.from_dict, raw, integrity=True)
    io.rooted(root, ref.relative_path)
    io.verify_artifact_ref(root, ref)
    return ref


def load_scope(root, reference, digest):
    path = io.rooted(root, reference)
    if not io.HASH.fullmatch(digest) or sha256_hex(path.read_bytes()) != digest:
        raise io.IntegrityError()
    scope = io.read_json(path)
    if (
        set(scope)
        != {"schema_version", "cohorts", "protected_artifacts", *_INPUT_ROLES}
        or scope["schema_version"] != SCOPE_SCHEMA
        or not isinstance(scope["cohorts"], list)
        or not scope["cohorts"]
    ):
        raise io.IntegrityError()
    refs = [_reference(root, scope[role]) for role in _INPUT_ROLES]
    labels = set()
    for cohort in scope["cohorts"]:
        if set(cohort) != {"label", *_COHORT_ROLES} or not isinstance(
            cohort["label"], str
        ):
            raise io.IntegrityError()
        if not cohort["label"] or cohort["label"] in labels:
            raise io.IntegrityError()
        labels.add(cohort["label"])
        refs.extend(_reference(root, cohort[role]) for role in _COHORT_ROLES)
    refs.extend(_reference(root, raw) for raw in scope["protected_artifacts"])
    return scope, tuple(refs)


def _unique_rows(rows, key):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise io.IntegrityError()
    return result


def load_cohort(root, item):
    refs = {role: _reference(root, item[role]) for role in _COHORT_ROLES}
    verification = io.load_manifest(
        root, refs["verification_manifest"].relative_path, "verification"
    )
    generation, split, plan, questions, candidates, _, verified = (
        phase2._load_real_verification(root, verification, phase2.load_phase2_split)
    )
    manifest = io.load_manifest(root, refs["pairs_manifest"].relative_path, "pairs")
    bindings = {
        "generation": generation["output_manifest_hash"],
        "verification": verification["output_manifest_hash"],
    }
    if manifest["upstream_bindings"] != bindings:
        raise io.IntegrityError()
    records = io.records(root, manifest, "pairs.jsonl", PairRecord)
    pair_map = {p.pair_id: p for p in records}
    if len(pair_map) != len(records) or len(
        {p.original_question_id for p in records}
    ) != len(records):
        raise io.IntegrityError()
    inspection = _unique_rows(
        io.read_json(io.rooted(root, refs["inspection"].relative_path)), "review_index"
    )
    inspection = list(inspection.values())
    by_pair = {r["pair"]["pair_id"]: r for r in inspection}
    quality = io.read_json(io.rooted(root, refs["quality_report"].relative_path))
    notes = _unique_rows(quality["notes"], "pair_id")
    if (
        len(by_pair) != len(inspection)
        or set(pair_map) != set(by_pair)
        or set(pair_map) != set(notes)
        or quality["generation_run_id"] != plan.generation_run_id
        or quality["verification_run_id"] != verification["run_id"]
    ):
        raise io.IntegrityError()
    qmap = {q.original_question_id: q for q in questions}
    cmap = {c.plan.key: c for c in candidates}
    vmap = {(v.generation_run_id, v.candidate_id): v for v in verified}
    joined = defaultdict(list)
    for key, v in vmap.items():
        joined[v.original_question_id].append((cmap[key], v))
    for pid, pair in pair_map.items():
        row, note = by_pair[pid], notes[pid]
        q = qmap[pair.original_question_id]
        if (
            pair.pair_run_id != manifest["run_id"]
            or pair.verification_run_id != verification["run_id"]
            or pair.generation_run_id != plan.generation_run_id
            or pair.split is not Split.TRAIN
            or pair.split_manifest_hash != split["split_manifest_hash"]
            or row["pair"] != pair.to_dict()
            or row["question"] != q.to_dict()
            or row["review_index"] != note["review_index"]
        ):
            raise io.IntegrityError()
        for field in (
            "generation_run_id",
            "verification_run_id",
            "original_question_id",
            "positive_candidate_id",
            "negative_candidate_id",
        ):
            if note[field] != pair.to_dict()[field]:
                raise io.IntegrityError()
        if note["outcome"] not in {"RETAIN_PROVISIONAL", "QUARANTINE", "NEEDS_REVIEW"}:
            raise io.IntegrityError()
        for role in ("positive", "negative"):
            key = (pair.generation_run_id, getattr(pair, role + "_candidate_id"))
            if (
                row[role] != cmap[key].to_dict()
                or row[role + "_verification"] != vmap[key].to_dict()
            ):
                raise io.IntegrityError()
    return dict(
        label=item["label"],
        refs=refs,
        generation=generation,
        verification=verification,
        pairs_manifest=manifest,
        questions=qmap,
        joined=joined,
        pairs=pair_map,
        quality=quality,
        inspection=by_pair,
    )


def validate_packet_records(packet, cohorts):
    actual = {}
    quality = {}
    for cohort in cohorts:
        quality.update(
            {n["pair_id"]: n for n in cohort.get("quality", {}).get("notes", [])}
        )
        for pid, row in cohort["inspection"].items():
            if pid in actual:
                raise io.IntegrityError()
            actual[pid] = row
    for entry in packet:
        if actual.get(entry["pair_id"]) != entry["record"]:
            raise io.IntegrityError()
        if quality and quality.get(entry["pair_id"]) != entry["ai_review"]:
            raise io.IntegrityError()


def validate_cohort_questions(cohorts):
    questions = [
        pair.original_question_id
        for cohort in cohorts
        for pair in cohort["pairs"].values()
    ]
    if len(questions) != len(set(questions)):
        raise io.IntegrityError()


def _response_hash(candidate):
    return sha256_hex(normalize_text_v1(candidate.response).encode("utf-8"))


def _review(candidate, verification, role, verdict, authority, provenance_hash, reason):
    return CandidateReview(
        candidate.plan.generation_run_id,
        verification.verification_run_id,
        candidate.plan.original_question_id,
        candidate.plan.question_content_hash,
        candidate.plan.candidate_id,
        _response_hash(candidate),
        role,
        verdict,
        REVIEW_POLICY_VERSION,
        authority,
        provenance_hash,
        reason,
    )


def _review_evidence(data, proposals):
    candidates = {
        c.plan.key: (c, v) for rows in data["joined"].values() for c, v in rows
    }
    evidence = {}

    def add(c, v, role, verdict, authority, provenance, reason):
        record = _review(c, v, role, verdict, authority, provenance, reason)
        key = (c.plan.key, role, authority)
        previous = evidence.get(key)
        if previous is not None and previous != record:
            # Duplicate evidence must agree. Same-source targeted false-label
            # annotations supplement, but cannot erase a conflicting verdict.
            if previous.verdict != record.verdict:
                raise io.IntegrityError()
            return
        evidence[key] = record

    quality_hash = data["refs"]["quality_report"].sha256
    for note in data["quality"]["notes"]:
        for role in ("positive", "negative"):
            detail = note.get(role)
            if detail is None:
                continue
            c, v = candidates[(note["generation_run_id"], note[role + "_candidate_id"])]
            add(
                c,
                v,
                role,
                detail["verdict"],
                "ai_screen",
                quality_hash,
                detail.get("reason")
                or detail.get("reason_code")
                or "existing quality review",
            )
    for finding in data["quality"].get("additional_targeted_negative_findings", []):
        pair = data["pairs"][finding["pair_id"]]
        if (
            finding.get("original_question_id", pair.original_question_id)
            != pair.original_question_id
            or finding["review_index"]
            != data["inspection"][pair.pair_id]["review_index"]
        ):
            raise io.IntegrityError()
        c, v = candidates[(pair.generation_run_id, pair.negative_candidate_id)]
        add(
            c,
            v,
            "negative",
            finding["verdict"],
            "ai_screen",
            quality_hash,
            finding.get("reason") or finding["reason_code"],
        )
    proposal_hash = data.get("proposals_hash", "0" * 64)
    for proposal in proposals:
        if not any(
            p.generation_run_id == proposal["generation_run_id"]
            for p in data["pairs"].values()
        ):
            continue
        for role in ("positive", "negative"):
            verdict = proposal["proposed_" + role + "_verdict"]
            if verdict in {"PASS", "INCORRECT_CONFIRMED"}:
                continue  # Unsigned favourable suggestions cannot qualify candidates.
            c, v = candidates[
                (proposal["generation_run_id"], proposal[role + "_candidate_id"])
            ]
            add(
                c,
                v,
                role,
                verdict,
                "proposal",
                proposal_hash,
                proposal["issue_summary"],
            )
    return candidates, evidence, add


def process_cohort(
    root,
    data,
    proposals,
    scope_hash,
    tokenizer,
    *,
    imported_reviews=(),
    approved_review_hashes=(),
    original_decisions=None,
):
    """One immutable generation/verification namespace; no cross-run pooling."""
    candidates, evidence, add = _review_evidence(data, proposals)
    decisions = dict(original_decisions or {})
    if not set(decisions) <= set(data["pairs"]) or any(
        v not in {"KEEP", "EXCLUDE", "UNSURE"} for v in decisions.values()
    ):
        raise io.IntegrityError()
    scoped = sorted(
        (n for n in data["quality"]["notes"] if n["outcome"] != "RETAIN_PROVISIONAL"),
        key=lambda n: n["original_question_id"],
    )
    failed = [
        n for n in scoped if decisions.get(n["pair_id"]) not in {"KEEP", "UNSURE"}
    ]
    holds = []
    for note in scoped:
        question = data["questions"][note["original_question_id"]]
        if question.source is not Source.MATH:
            continue
        gold = extract_math_gold(question.solution)
        if gold.boxed_text is None:
            raise io.IntegrityError()
        for item in pairs._eligible_candidates(
            data["joined"][question.original_question_id]
        ):
            if item.verification.verification_status.value != "incorrect":
                continue
            prediction = extract_math_candidate(item.candidate.response)
            reason = equivalence_hold(
                question.problem, gold.boxed_text, prediction.boxed_text or ""
            )
            if reason:
                holds.append(
                    dict(
                        generation_run_id=item.candidate.plan.generation_run_id,
                        verification_run_id=item.verification.verification_run_id,
                        original_question_id=question.original_question_id,
                        question_content_hash=question.question_content_hash,
                        candidate_id=item.candidate.plan.candidate_id,
                        response_hash=item.response_hash,
                        reason=reason,
                        policy_version=EQUIVALENCE_POLICY_VERSION,
                        status="DIAGNOSTIC_HOLD_NOT_RELABELLED",
                    )
                )
    holds.sort(key=lambda h: (h["original_question_id"], h["candidate_id"]))
    hold_bytes = canonical_json_bytes(holds)
    holds_hash = sha256_hex(hold_bytes)
    for hold in holds:
        c, v = candidates[(hold["generation_run_id"], hold["candidate_id"])]
        if (c.plan.key, "negative", "proposal") not in evidence:
            add(
                c,
                v,
                "negative",
                "FALSE_INCORRECT",
                "proposal",
                holds_hash,
                hold["reason"],
            )
    trusted = frozenset(approved_review_hashes)
    keep_keys = {
        (p.generation_run_id, cid, role)
        for pid, p in data["pairs"].items()
        if decisions.get(pid) == "KEEP"
        for role, cid in (
            ("positive", p.positive_candidate_id),
            ("negative", p.negative_candidate_id),
        )
    }
    local_generation = {p.generation_run_id for p in data["pairs"].values()}
    for item in imported_reviews:
        if item.generation_run_id not in local_generation:
            continue
        key = (item.generation_run_id, item.candidate_id)
        if key not in candidates:
            raise io.IntegrityError()
        c, v = candidates[key]
        role = "positive" if v.verification_status.value == "correct" else "negative"
        if (
            c.plan.split is not Split.TRAIN
            or item.verification_run_id != v.verification_run_id
            or item.original_question_id != c.plan.original_question_id
            or item.question_content_hash != c.plan.question_content_hash
            or item.response_hash != _response_hash(c)
            or item.role != role
            or item.review_policy_version != REVIEW_POLICY_VERSION
            or (item.authority == "human" and item.provenance_hash not in trusted)
        ):
            raise io.IntegrityError()
        # Only an independently signed KEEP adjudication may resolve its exact
        # previous uncertain annotation. Hard exclusions/diagnostic holds stay.
        if (
            item.authority == "human"
            and (*key, role) in keep_keys
            and item.verdict in {"PASS", "INCORRECT_CONFIRMED"}
        ):
            for oldkey, old in tuple(evidence.items()):
                if oldkey[:2] == (key, role) and old.verdict == "UNSURE":
                    del evidence[oldkey]
        index_key = (key, role, item.authority)
        if index_key in evidence and evidence[index_key] != item:
            raise io.IntegrityError()
        evidence[index_key] = item
    reviews = ReviewIndex(tuple(evidence.values()), approved_review_hashes=trusted)
    confirmed_originals = []
    for pid, disposition in sorted(decisions.items()):
        if disposition != "KEEP":
            continue
        original = data["pairs"][pid]
        groups = pairs.build_dedup_groups(data["joined"][original.original_question_id])
        from permstudy.data_pipeline.recovery import _group_evidence

        states = []
        for role in ("positive", "negative"):
            key = (
                original.generation_run_id,
                getattr(original, role + "_candidate_id"),
            )
            group = next(g for g in groups if key in g.member_keys)
            states.append(_group_evidence(group, reviews)[:2])
        if states != [("PASS", True), ("INCORRECT_CONFIRMED", True)]:
            raise io.IntegrityError()
        confirmed_originals.append(
            dict(
                pair=original.to_dict(),
                status="HUMAN_CONFIRMED_ORIGINAL_NOT_RELEASED",
                approved_review_hashes=sorted(trusted),
                training_authorized=False,
            )
        )
    bindings = {
        "generation": data["generation"]["output_manifest_hash"],
        "verification": data["verification"]["output_manifest_hash"],
    }
    parents = {
        "original_pairs": data["pairs_manifest"]["output_manifest_hash"],
        "quality_report": data["refs"]["quality_report"].sha256,
        "scope": scope_hash,
        "equivalence_holds": holds_hash,
        "equivalence_policy": sha256_hex(EQUIVALENCE_POLICY_VERSION.encode()),
    }
    if original_decisions is not None:
        parents["original_adjudications"] = sha256_hex(canonical_json_bytes(decisions))
    if "replay_inputs_hash" in data:
        if not io.HASH.fullmatch(data["replay_inputs_hash"]):
            raise io.IntegrityError()
        parents["review_replay_inputs"] = data["replay_inputs_hash"]
    config = recovery_stage_config(
        phase2.PAIR_TOKENIZER_REVISION,
        bindings,
        review_snapshot_hash=reviews.snapshot_hash,
        parent_artifact_hashes=parents,
    )
    identity = run_id("pairs", config)
    prefix = f"pairs/{identity}"
    results, options, provisional, approved, queue = [], [], [], [], {}
    existing_pending = {}
    counts = Counter(
        before_auto=len(data["pairs"]),
        before_screened=sum(
            n["outcome"] == "RETAIN_PROVISIONAL" for n in data["quality"]["notes"]
        ),
        scoped_failed_questions=len(failed),
        potential_questions=0,
        combinations=0,
        replacement_provisional=0,
        replacement_approved=0,
        after_approved=0,
        equivalence_holds=len(holds),
    )
    for note in failed:
        original = data["pairs"][note["pair_id"]]
        question = data["questions"][original.original_question_id]
        result = recover_pair(
            question,
            data["joined"][original.original_question_id],
            tokenizer,
            phase2.PAIR_TOKENIZER_REVISION,
            original_pair=original,
            reviews=reviews,
            upstream_bindings=bindings,
            parent_artifact_hashes=parents,
        )
        counts["potential_questions"] += bool(result.options)
        counts["combinations"] += len(result.options)
        counts.update(result.reasons)
        results.append(
            dict(
                original_pair_id=original.pair_id,
                original_question_id=original.original_question_id,
                original_failure=note,
                **result.to_dict(),
            )
        )
        if result.provisional_pair:
            provisional.append(result.provisional_pair)
        if result.approved_pair:
            approved.append(result.approved_pair)
        for option in result.options:
            options.append(dict(original_pair_id=original.pair_id, **option.to_dict()))
            for role in ("positive", "negative"):
                if getattr(option, role + "_status") == "UNSURE":
                    cid = getattr(option.pair, role + "_candidate_id")
                    existing_pending[(original.generation_run_id, cid, role)] = dict(
                        generation_run_id=original.generation_run_id,
                        verification_run_id=original.verification_run_id,
                        original_question_id=original.original_question_id,
                        candidate_id=cid,
                        role=role,
                        status="UNSURE",
                        review_snapshot_hash=reviews.snapshot_hash,
                        review_provenance_hashes=getattr(
                            option, role + "_review_hashes"
                        ),
                    )
                if getattr(option, role + "_status") != "UNREVIEWED":
                    continue
                cid = getattr(option.pair, role + "_candidate_id")
                c, v = candidates[(original.generation_run_id, cid)]
                key = (
                    original.generation_run_id,
                    original.verification_run_id,
                    cid,
                    role,
                )
                if key not in queue:
                    queue[key] = dict(
                        generation_run_id=original.generation_run_id,
                        verification_run_id=original.verification_run_id,
                        original_question_id=original.original_question_id,
                        question_content_hash=original.question_content_hash,
                        split=original.split.value,
                        split_manifest_hash=original.split_manifest_hash,
                        original_pair_id=original.pair_id,
                        original_failure=note,
                        candidate_id=cid,
                        response_hash=_response_hash(c),
                        role=role,
                        question=question.to_dict(),
                        candidate=c.to_dict(),
                        verification=v.to_dict(),
                        review_policy_version=REVIEW_POLICY_VERSION,
                        recovery_run_id=identity,
                        review_snapshot_hash=reviews.snapshot_hash,
                        human_approval_state="PENDING",
                        suggested_verdict=None,
                        member_candidate_keys=getattr(option, role + "_member_keys"),
                        option_ranks=[],
                        review_provenance_hashes=getattr(
                            option, role + "_review_hashes"
                        ),
                    )
                queue[key]["option_ranks"].append(option.rank)
    counts["replacement_provisional"] = len(provisional)
    counts["replacement_approved"] = counts["after_approved"] = len(approved)
    counts["new_candidate_reviews_required"] = len(queue)
    counts["review_pending"] = len(queue)
    counts["replaceable_candidates"] = counts["potential_questions"]
    counts["existing_uncertain_candidates"] = len(existing_pending)
    if original_decisions is not None:
        counts["original_confirmed"] = len(confirmed_originals)
        counts["original_unsure_hold"] = sum(v == "UNSURE" for v in decisions.values())
    if approved:
        raise io.IntegrityError()  # This CLI has no human-signoff input.
    parent_refs = {
        ref.relative_path: ref
        for ref in (*data["refs"].values(), *data.get("input_refs", ()))
    }
    refs = list(parent_refs.values()) + [
        io.persist_bytes(
            root,
            f"{prefix}/review_snapshot.json",
            reviews.snapshot_bytes,
            len(reviews.reviews),
        ),
        io.persist_bytes(
            root, f"{prefix}/equivalence_holds.json", hold_bytes, len(holds)
        ),
        _persist_rows(root, f"{prefix}/recovery_results.jsonl", results),
        _persist_rows(root, f"{prefix}/recovery_options.jsonl", options),
        _persist_rows(
            root,
            f"{prefix}/existing_review_pending.jsonl",
            [existing_pending[k] for k in sorted(existing_pending)],
        ),
        _persist_rows(
            root,
            f"{prefix}/replacement_review_queue.jsonl",
            [queue[k] for k in sorted(queue)],
        ),
        _persist_rows(root, f"{prefix}/provisional_pairs.jsonl", provisional),
        _persist_rows(root, f"{prefix}/pairs.jsonl", approved),
    ]
    if original_decisions is not None:
        refs.append(
            _persist_rows(
                root, f"{prefix}/confirmed_originals.jsonl", confirmed_originals
            )
        )
    io.persist_manifest(
        root,
        "pairs",
        config,
        refs,
        {"pairs": len(approved), "provisional": len(provisional)},
        {
            "generation": data["verification"]["upstream_manifests"]["generation"][
                "relative_path"
            ],
            "verification": data["refs"]["verification_manifest"].relative_path,
        },
        extra={"training_authorized": False, "status": "RECOVERY_REVIEW_PENDING"},
    )
    return dict(
        label=data["label"],
        run_id=identity,
        counts=dict(counts),
        manifest_path=f"{prefix}/manifest.json",
        queue=[queue[k] for k in sorted(queue)],
    )


def run_recovery(root, scope_path, scope_hash, *, tokenizer=None):
    scope, protected_refs = load_scope(root, scope_path, scope_hash)

    def read(role):
        return io.rooted(root, scope[role]["relative_path"]).read_bytes()

    packet = parse_proposal_jsonl(read("review_packet"))
    proposals = io.checked(
        validate_review_proposals,
        parse_proposal_jsonl(read("proposals")),
        packet,
        scope["review_html"]["sha256"],
        integrity=True,
    )
    cohorts = [load_cohort(root, item) for item in scope["cohorts"]]
    validate_cohort_questions(cohorts)
    validate_packet_records(packet, cohorts)
    if tokenizer is None:
        from scripts_permstudy.data.build_reasoning_pairs import (
            load_tokenizer,
            validate_tokenizer,
        )

        tokenizer = load_tokenizer(phase2.PAIR_TOKENIZER_REVISION, root)
        validate_tokenizer(tokenizer, phase2.PAIR_TOKENIZER_REVISION)
    identity = run_id(
        "pair_recovery_batch",
        {
            "scope_sha256": scope_hash,
            "recovery_version": RECOVERY_VERSION,
            "equivalence_policy": EQUIVALENCE_POLICY_VERSION,
        },
    )
    prefix = f"phase2/pair_recovery/{identity}"
    proposal_ref = _persist_rows(
        root, f"{prefix}/review_proposals_pending.jsonl", proposals
    )
    results = []
    for data in cohorts:
        data["proposals_hash"] = scope["proposals"]["sha256"]
        data["input_refs"] = [
            io.artifact(root, io.rooted(root, scope_path)),
            *(_reference(root, scope[role]) for role in _INPUT_ROLES),
        ]
        result = process_cohort(root, data, proposals, scope_hash, tokenizer)
        # Re-load with the existing loader, not a recovery-only manifest parser.
        io.load_manifest(root, result["manifest_path"], "pairs")
        results.append(result)
    for ref in protected_refs:
        io.verify_artifact_ref(root, ref)
    queue = [row for result in results for row in result["queue"]]
    if len(
        {
            (
                r["generation_run_id"],
                r["verification_run_id"],
                r["candidate_id"],
                r["role"],
            )
            for r in queue
        }
    ) != len(queue):
        raise io.IntegrityError()
    queue_ref = _persist_rows(root, f"{prefix}/replacement_review_queue.jsonl", queue)
    summary = dict(
        status="RECOVERY_IMPLEMENTED_REVIEW_PENDING_NO_RELEASE",
        run_id=identity,
        scope_sha256=scope_hash,
        proposals=len(proposals),
        proposal_counts=dict(
            Counter(r["proposed_pair_disposition"] for r in proposals)
        ),
        human_approvals=0,
        training_authorized=False,
        sources_unchanged=True,
        cohorts=[
            {k: v for k, v in result.items() if k != "queue"} for result in results
        ],
        new_candidate_reviews_required=len(queue),
        proposal_artifact=proposal_ref.to_dict(),
        queue_artifact=queue_ref.to_dict(),
    )
    io.persist_bytes(root, f"{prefix}/summary.json", canonical_json_bytes(summary), 1)
    return summary


def build_parser():
    parser = io.parser("recover_pairs")
    parser.add_argument("--scope", required=True)
    parser.add_argument("--scope-sha256", required=True)
    return parser


def main(argv=None):
    return io.execute(
        build_parser,
        lambda args, root: io.checked(
            run_recovery, root, args.scope, args.scope_sha256, integrity=True
        ),
        argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
