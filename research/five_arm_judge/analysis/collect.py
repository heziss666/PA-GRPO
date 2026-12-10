"""Extract only aggregate statistics from the archived run and public predictions."""
import argparse
from collections import Counter
import hashlib
import json
from math import sqrt
from pathlib import Path
import tarfile

MODES = ("local_only", "global_only", "eis", "alc", "pa_controlled")
GROUPS = ("gpt", "claude", "rewardbench")


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def training(root, mode, extras):
    count = rows = constant = 0
    correct_min = correct_max = wrong_min = wrong_max = 0
    moment = Counter()
    seen = set()
    for step in range(1, 126):
        s = read(root / "arms" / mode / "attempt_1/steps" / f"{step}.json")
        n = len(s["pairs"])
        assert s["step"] == step and n == (8 if step < 125 else 5)
        assert not seen.intersection(s["pairs"]) and s["rows"] == 16*n
        seen.update(s["pairs"])
        m = s["metrics"]
        assert m["actor/successful_optimizer_steps"] == 1 and not m["actor/skipped_optimizer_steps"]
        z = round(n*m["adv/zero_pair_std_fraction"])
        assert abs(n*m["adv/zero_pair_std_fraction"]-z) < 1e-5
        constant += z
        for k in ("global","local","final"):
            moment[k] += s["rows"]*m[f"adv/{k}_rms"]**2
        # A constant base-reward question has 8 double-correct, double-wrong
        # or double-invalid slots. These upper bounds hold within each step.
        cap_c = s["slots"].get("consistent_correct",0)//8
        cap_w = s["slots"].get("consistent_wrong",0)//8
        cap_i = s["rewards"].get("-1.3",0)//16
        if mode != "pa_controlled":
            correct_min += max(0,z-cap_w-cap_i)
            correct_max += min(z,cap_c)
            wrong_min += max(0,z-cap_c-cap_i)
            wrong_max += min(z,cap_w)
        count += n
        rows += s["rows"]
    assert len(seen) == count == 997 and rows == 15952
    rms = {k:sqrt(v/rows) for k,v in moment.items()}
    result = dict(questions=count, rows=rows, constant_reward=constant,
                  mixed_reward=count-constant, rms=rms,
                  slot_counts=extras["slot_counts"])
    if mode != "pa_controlled":
        result.update(all_correct_bounds=[correct_min,correct_max],
                      all_valid_wrong_bounds=[wrong_min,wrong_max])
        # With equal order sizes, clipped lambda = min(2*abs(B),1).
        # On saturated questions abs(B) <= 1 from total variance.
        mean, sat = extras["lambda_mean"], extras["lambda_saturated"]
        lower = (sat + (mean-sat)**2/(1-sat))/4
        upper = min(rms["global"]**2, sat+(mean-sat)/4)
        result.update(between_rms_bounds=[sqrt(lower),sqrt(upper)],
                      within_rms_bounds=[sqrt(max(0,rms["global"]**2-upper)),
                                         sqrt(max(0,rms["global"]**2-lower))])
    if mode == "alc":
        for k in ("lambda_mean","lambda_quantiles","lambda_saturated","local_correction_rms"):
            result[k] = extras[k]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_archive", type=Path)
    parser.add_argument("public_eval", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    dest = args.destination
    dest.mkdir(exist_ok=True,parents=True)
    root = args.training_archive
    extras = read(root/"reports/algorithm_and_resume.json")
    train = {m:training(root,m,extras[m]) for m in MODES}
    dev = read(root/"dev/paired_results.json")["methods"]
    ref = read(args.public_eval/"results.json")
    expected = {(r["group"],r["id"]):(r["qid"],r["subset"]) for r in
                map(json.loads,(args.public_eval/"pairs.jsonl").read_bytes().splitlines())}
    assert len(expected)==3605
    counts = {m:{g:Counter() for g in GROUPS} for m in ("base",*MODES)}
    subset_counts = {
        m:{g:{s:Counter() for s in ref["metrics"][m][g]["subsets"]} for g in GROUPS}
        for m in counts
    }
    paired = {"global_only": {}, "pa_controlled": {}}
    seen = {m:set() for m in counts}
    with tarfile.open(args.public_eval/"public_predictions.tgz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            _,mode,_ = member.name.split("/")
            for r in json.load(archive.extractfile(member)):
                key = r["group"],r["id"]
                assert key not in seen[mode] and expected[key]==(r["qid"],r["subset"])
                seen[mode].add(key)
                a,b = r["choices"]
                assert a in ("A","B",None) and b in ("A","B",None)
                outcome = (a or "X") + (b or "X")
                counts[mode][key[0]][outcome] += 1
                subset_counts[mode][key[0]][r["subset"]][outcome] += 1
                if mode in paired:
                    paired[mode][key] = outcome
    for mode,groups in counts.items():
        assert seen[mode] == expected.keys()
        for g,c in groups.items():
            n = sum(c.values())
            assert n == ref["metrics"][mode][g]["all"]["pairs"]
            assert c["AB"]/n == ref["metrics"][mode][g]["all"]["cca"]
            avg = sum(v*((a=="A")+(b=="B")) for (a,b),v in c.items())/(2*n)
            assert avg == ref["metrics"][mode][g]["all"]["mean_accuracy"]
            for subset, sc in subset_counts[mode][g].items():
                metrics = ref["metrics"][mode][g]["subsets"][subset]
                size = sum(sc.values())
                assert size == metrics["pairs"] and sc["AB"]/size == metrics["cca"]
                assert sum(v*((a=="A")+(b=="B")) for (a,b),v in sc.items())/(2*size) == metrics["mean_accuracy"]
                assert sum(k.count("X")*v for k,v in sc.items())/(2*size) == metrics["invalid"]
    lost = {g:Counter() for g in GROUPS}
    gained = Counter()
    for key, before in paired["global_only"].items():
        after = paired["pa_controlled"][key]
        if before == "AB" and after != "AB":
            lost[key[0]]["invalid" if "X" in after else after] += 1
        if before != "AB" and after == "AB":
            gained[key[0]] += 1
    for group in GROUPS:
        assert gained[group] - sum(lost[group].values()) == (
            counts["pa_controlled"][group]["AB"] - counts["global_only"][group]["AB"]
        )
    write(dest/"aggregate.json",dict(training=train,dev=dev,public_counts=counts,
          public_metrics=ref["metrics"],pa_minus_global=ref["PA_minus_Global_CCA"],
          public_subset_counts=subset_counts, pa_cca_transitions={
              g:{"lost":lost[g], "gained":gained[g]} for g in GROUPS
          }))
    files = [root/"reports/algorithm_and_resume.json",root/"dev/paired_results.json",
             args.public_eval/"results.json",args.public_eval/"public_predictions.tgz"]
    write(dest/"input_digests.json",{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files})


if __name__ == "__main__":
    main()
