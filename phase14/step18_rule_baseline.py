"""
Phase 14 - A second baseline: a simple failure-seeking rule (no neural network).

"""
import argparse, csv, json, random
from collections import OrderedDict, defaultdict
from pathlib import Path

DANGER = ["EGO_BRAKE", "ADV_SPEED", "SAFETY_DIST", "EGO_INIT_DIST"]
LOW_SHARE = 0.2
GAP_ORDER = ["ADV2_DIST.gap", "ADV3_DIST.gap"]


def read_csv(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase2-dir", type=Path, required=True)
    ap.add_argument("--phase7-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("rule"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--sample-seed", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    slots = [r["slot"] for r in read_csv(a.phase2_dir / "vae_slots.csv")]
    roles = defaultdict(list)
    for r in read_csv(a.phase2_dir / "vae_roles.csv"):
        if r["role"] == "input":
            roles[int(r["template_id"])].append(r)
    split = {int(r["template_id"]): r["split"] for r in read_csv(a.phase7_dir / "split_templates.csv")}
    temps = sorted(t for t, s in split.items() if s == a.split)
    seeds = list(range(a.seed_start, a.seed_start + a.n))

    rows, jl, bad = [], [], 0
    for t in temps:
        inputs = {r["slot"]: r for r in roles[t]}
        tslots = [s for s in slots if s in inputs]
        order = [s for s in tslots if s not in GAP_ORDER] + [s for s in GAP_ORDER if s in tslots]
        rng = random.Random(a.sample_seed * 100003 + t)
        for sd in seeds:
            z, params = OrderedDict(), OrderedDict()
            for s in order:
                u = rng.random()
                z[s] = u * LOW_SHARE if s in DANGER else u
            for s in order:
                inp = inputs[s]
                lo, hi = float(inp["lo"]), float(inp["hi"])
                x = lo + z[s] * (hi - lo)
                if not (lo - 1e-9 <= x <= hi + 1e-9):
                    bad += 1
                if s.endswith(".gap"):
                    params[inp["name"]] = params[inp["depends_on"]] + x
                else:
                    params[inp["name"]] = x
            rows.append(OrderedDict([("template_id", t), ("seed", sd), ("sampler", "rule")] +
                                    [("z:" + s, round(z[s], 6) if s in z else "") for s in slots] +
                                    [("params", json.dumps({k: round(v, 6) for k, v in params.items()}))]))
            jl.append(OrderedDict([("template_id", t), ("seed", sd), ("params", OrderedDict((k, round(v, 6)) for k, v in params.items()))]))

    with open(a.out / "generated_rule.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(a.out / "generated_rule.jsonl", "w") as f:
        for r in jl:
            f.write(json.dumps(r) + "\n")
    summ = OrderedDict()
    for s in slots:
        v = [r["z:" + s] for r in rows if r["z:" + s] != ""]
        if v:
            summ[s] = OrderedDict([("values", len(v)), ("mean", round(sum(v) / len(v), 4)), ("rule", "lowest fifth" if s in DANGER else "full range")])
    json.dump(OrderedDict([("phase", "14 - rule baseline"), ("danger_slots", DANGER), ("low_share", LOW_SHARE),
                           ("templates", temps), ("run_seeds", [seeds[0], seeds[-1]]),
                           ("sample_seed_rule", "sample_seed * 100003 + template_id (Python random.Random)"),
                           ("checks", OrderedDict([("scenes", len(jl)), ("expected", len(temps) * a.n), ("values_outside_range", bad)])),
                           ("slot_summary", summ)]), open(a.out / "generation_rule.json", "w"), indent=1)
    print("generated {} rule scenes: {} templates x {} seeds (run seeds {}-{})".format(len(jl), len(temps), a.n, seeds[0], seeds[-1]))
    print("danger slots (lowest fifth of the range): {}; all other slots uniform over the full range".format(", ".join(DANGER)))
    print("CHECKS")
    print("  {} every template has {} scenes".format("PASS" if len(jl) == len(temps) * a.n else "FAIL", a.n))
    print("  {} every value inside the template's range".format("PASS" if bad == 0 else "FAIL"))
    for s, v in summ.items():
        print("  {:<16} n {:>4}  mean {:.3f}  ({})".format(s, v["values"], v["mean"], v["rule"]))
    print("Written: generated_rule.jsonl, generated_rule.csv, generation_rule.json in {}".format(a.out))


if __name__ == "__main__":
    main()