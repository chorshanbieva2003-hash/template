"""
Phase 13 - Evaluate the VAE against the baseline (Scenic's random sampling).

"""
import argparse, csv, importlib.util, json, math, random, statistics, sys
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

BOOT = 2000
SEED = 0
DUP = 1e-3            # normalised distance below which two scenes count as duplicates


def load_step8(path):
    spec = importlib.util.spec_from_file_location("step8_baseline", str(path))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def read_csv(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def last_runs(path):
    last = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                last[(int(r["template_id"]), int(r["seed"]))] = r
    return last


def binom_two_sided(k, n):
    """exact two-sided binomial test p-value for k successes in n trials with p = 0.5 (McNemar)."""
    if n == 0:
        return 1.0
    pk = [math.comb(n, i) / 2.0 ** n for i in range(n + 1)] if hasattr(math, "comb") else None
    if pk is None:
        from math import factorial
        pk = [factorial(n) / (factorial(i) * factorial(n - i)) / 2.0 ** n for i in range(n + 1)]
    obs = pk[k]
    return min(1.0, sum(p for p in pk if p <= obs + 1e-12))


class RunSet:
    def __init__(self, name, dataset, runs, keys, s8):
        rows = {(int(r["template_id"]), int(r["seed"])): r for r in read_csv(dataset)}
        lr = last_runs(runs)
        self.name = name
        self.rows = {k: rows[k] for k in keys if k in rows}
        self.runs = {k: lr[k] for k in keys if k in lr}
        missing = [k for k in keys if k not in self.rows or k not in self.runs]
        if missing:
            sys.exit("{}: {} of the {} scenes are missing (first: {})".format(name, len(missing), len(keys), missing[0]))
        self.slots = [c[2:] for c in next(iter(rows.values())) if c.startswith("z:")]
        self.s8 = s8

    def z(self, k):
        r = self.rows[k]
        return [float(r["z:" + s]) for s in self.slots if r["has:" + s] == "1" and r["z:" + s] not in ("", None)]

    def start_cell(self, k):
        ego = next((o for o in (self.runs[k].get("objects") or []) if o.get("role") == "ego"), None)
        if ego and ego.get("position"):
            return (int(ego["position"][0] // self.s8.CELL_M), int(ego["position"][1] // self.s8.CELL_M))
        return None


def metrics(S, keys, base=None):
    s8 = S.s8
    n = len(keys)
    st = Counter(S.runs[k]["status"] for k in keys)
    cat = Counter(S.rows[k]["category"] for k in keys)
    valid = [k for k in keys if S.rows[k]["category"] == "VALID"]
    fails = [k for k in valid if S.rows[k]["outcome"] == "FAILURE"]
    ft = Counter(s8.failure_type(S.rows[k]) for k in fails)
    temps = sorted({k[0] for k in keys})
    gen = [k for k in keys if S.runs[k]["status"] not in ("generation_rejected", "generation_error")]
    spawned = [k for k in gen if S.runs[k]["status"] != "spawn_failed"]
    w = lambda a, b: [round(v, 4) if v is not None else None for v in s8.wilson(a, b)]
    M = OrderedDict()
    M["runs"] = n
    M["executability"] = OrderedDict([("scene_generated", w(len(gen), n)), ("spawned", w(len(spawned), n)),
                                      ("ran_to_the_end", w(st.get("completed", 0), n)), ("status", dict(st))])
    M["validity"] = OrderedDict([("validity_rate", w(cat.get("VALID", 0), n)), ("inconsistency_rate", w(cat.get("INCONSISTENT", 0), n)),
                                 ("invalidity_rate", w(cat.get("INVALID", 0), n)), ("labels", dict(Counter(S.rows[k]["label"] for k in keys)))])
    M["failures"] = OrderedDict([("valid_failures", len(fails)), ("valid_failure_yield", w(len(fails), n)),
                                 ("valid_failure_rate", w(len(fails), len(valid))),
                                 ("collisions", sum(1 for k in fails if S.rows[k]["label"] == "VALID_FAILURE_COLLISION")),
                                 ("near_misses", sum(1 for k in fails if S.rows[k]["label"] == "VALID_FAILURE_NEAR_MISS")),
                                 ("failure_types", dict(ft)), ("distinct_failure_types", len(ft)),
                                 ("templates_with_a_failure", len({k[0] for k in fails})),
                                 ("distinct_failure_situations", len({(k[0], s8.failure_type(S.rows[k])) for k in fails}))])
    # diversity and coverage per template
    per_t = OrderedDict()
    for t in temps:
        kt = [k for k in keys if k[0] == t]
        pts_all = [S.z(k) for k in kt if S.z(k)]
        pts_val = [S.z(k) for k in kt if k in set(valid) and S.z(k)]
        row = OrderedDict([("runs", len(kt)), ("valid", sum(1 for k in kt if k in set(valid))),
                           ("failures", sum(1 for k in kt if k in set(fails)))])
        for tag, pts in (("all", pts_all), ("valid", pts_val)):
            if len(pts) >= s8.MIN_VALID:
                rs, rc = s8.uniform_reference(len(pts), len(pts[0]))
                row["spread_ratio_" + tag] = s8.spread(pts) / rs
                row["coverage_ratio_" + tag] = s8.coverage(pts) / rc
            else:
                row["spread_ratio_" + tag] = row["coverage_ratio_" + tag] = None
        row["start_cells_valid"] = len({S.start_cell(k) for k in kt if k in set(valid) and S.start_cell(k)})
        per_t[t] = row
    med = lambda xs: statistics.median(xs) if xs else None
    M["diversity"] = OrderedDict((f, med([r[f] for r in per_t.values() if r[f] is not None]))
                                 for f in ("spread_ratio_all", "coverage_ratio_all", "spread_ratio_valid", "coverage_ratio_valid"))
    M["coverage"] = OrderedDict([("median_input_coverage_ratio_all", M["diversity"]["coverage_ratio_all"]),
                                 ("median_start_cells_per_template", med([r["start_cells_valid"] for r in per_t.values()])),
                                 ("distinct_failure_types", len(ft)), ("templates_with_a_failure", M["failures"]["templates_with_a_failure"])])
    # novelty relative to the baseline
    if base is not None:
        nn_new, nn_ref, dups, dups_ref = [], [], 0, 0
        for t in temps:
            kt = [k for k in keys if k[0] == t]
            B = [base.z(k) for k in kt if base.z(k)]
            V = [S.z(k) for k in kt if S.z(k)]
            if len(B) < 2 or not V:
                continue
            d = len(B[0])
            dist = lambda a, b: math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))) / math.sqrt(d)
            for v in V:
                m = min(dist(v, b) for b in B); nn_new.append(m); dups += m < DUP
            for i, b in enumerate(B):
                m = min(dist(b, c) for j, c in enumerate(B) if j != i); nn_ref.append(m); dups_ref += m < DUP
        bf = {(k[0], s8.failure_type(base.rows[k])) for k in keys if base.rows[k]["category"] == "VALID" and base.rows[k]["outcome"] == "FAILURE"}
        vf = {(k[0], s8.failure_type(S.rows[k])) for k in fails}
        bc = {(k[0], base.start_cell(k)) for k in keys if base.rows[k]["outcome"] == "FAILURE" and base.rows[k]["category"] == "VALID"}
        vc = {(k[0], S.start_cell(k)) for k in fails}
        M["novelty"] = OrderedDict([("median_nn_distance_to_baseline", med(nn_new)), ("baseline_median_nn_distance_to_itself", med(nn_ref)),
                                    ("duplicates_of_a_baseline_scene", dups), ("baseline_scenes_with_a_duplicate_in_baseline", dups_ref), ("scenes_compared", len(nn_new)),
                                    ("failure_situations_not_in_baseline", sorted([list(x) for x in vf - bf])),
                                    ("baseline_failure_situations_not_found", sorted([list(x) for x in bf - vf])),
                                    ("failure_start_cells_not_in_baseline", len(vc - bc)), ("failure_start_cells", len(vc))])
    return M, per_t


def paired(base, S, keys):
    isf = lambda R, k: R.rows[k]["category"] == "VALID" and R.rows[k]["outcome"] == "FAILURE"
    isv = lambda R, k: R.rows[k]["category"] == "VALID"
    out = OrderedDict()
    for name, fn in (("failure", isf), ("valid", isv)):
        b01 = sum(1 for k in keys if not fn(base, k) and fn(S, k))
        b10 = sum(1 for k in keys if fn(base, k) and not fn(S, k))
        out[name] = OrderedDict([("baseline_no_vae_yes", b01), ("baseline_yes_vae_no", b10),
                                 ("mcnemar_exact_p", round(binom_two_sided(min(b01, b10), b01 + b10), 4))])
    temps = sorted({k[0] for k in keys})
    by_t = {t: [k for k in keys if k[0] == t] for t in temps}
    diff = lambda ts: (sum(isf(S, k) for t in ts for k in by_t[t]) - sum(isf(base, k) for t in ts for k in by_t[t])) / sum(len(by_t[t]) for t in ts)
    rng = random.Random(SEED)
    boots = sorted(diff([rng.choice(temps) for _ in temps]) for _ in range(BOOT))
    out["yield_difference"] = OrderedDict([("vae_minus_baseline", round(diff(temps), 4)),
                                           ("bootstrap_95ci_over_templates", [round(boots[int(0.025 * BOOT)], 4), round(boots[int(0.975 * BOOT) - 1], 4)])])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step8", type=Path, required=True)
    ap.add_argument("--baseline-dataset", type=Path, required=True)
    ap.add_argument("--baseline-runs", type=Path, required=True)
    ap.add_argument("--vae", action="append", required=True, help="NAME=DATASET.csv,RUNS.jsonl (repeat for every repetition)")
    ap.add_argument("--sweep", type=Path, default=None, help="Phase 9 sweep_runs.csv (training time)")
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    s8 = load_step8(a.step8)

    specs = []
    for v in a.vae:
        name, files = v.split("=", 1); ds, rn = files.split(",")
        specs.append((name, Path(ds), Path(rn)))
    keys0 = sorted((int(r["template_id"]), int(r["seed"])) for r in read_csv(specs[0][1]))
    for name, ds, _ in specs[1:]:
        k = sorted((int(r["template_id"]), int(r["seed"])) for r in read_csv(ds))
        if k != keys0:
            sys.exit("{} does not cover the same (template, seed) pairs as {}".format(name, specs[0][0]))
    base = RunSet("baseline", a.baseline_dataset, a.baseline_runs, keys0, s8)
    sets = [RunSet(n, d, r, keys0, s8) for n, d, r in specs]
    print("evaluating {} scenes ({} templates x seeds {}-{}) per set: baseline + {}".format(
        len(keys0), len({k[0] for k in keys0}), min(k[1] for k in keys0), max(k[1] for k in keys0), ", ".join(s.name for s in sets)))

    E = OrderedDict([("scenes_per_set", len(keys0)), ("templates", sorted({k[0] for k in keys0}))])
    Mb, PTb = metrics(base, keys0)
    E["baseline"] = Mb
    per_template = [dict(set="baseline", template_id=t, **r) for t, r in PTb.items()]
    for S in sets:
        M, PT = metrics(S, keys0, base)
        M["paired_vs_baseline"] = paired(base, S, keys0)
        M["seconds_per_run"] = round(statistics.mean(S.runs[k].get("total_run_seconds") or 0 for k in keys0), 2)
        E["vae_" + S.name] = M
        per_template += [dict(set="vae_" + S.name, template_id=t, **r) for t, r in PT.items()]
    E["baseline"]["seconds_per_run"] = round(statistics.mean(base.runs[k].get("total_run_seconds") or 0 for k in keys0), 2)

    # repetitions summary
    def get(M, path):
        for p in path:
            M = M[p]
        return M[0] if isinstance(M, list) else M
    fields = OrderedDict([
        ("scene generated", ("executability", "scene_generated")), ("ran to the end", ("executability", "ran_to_the_end")),
        ("validity rate", ("validity", "validity_rate")), ("inconsistency rate", ("validity", "inconsistency_rate")),
        ("invalidity rate", ("validity", "invalidity_rate")), ("valid failures", ("failures", "valid_failures")),
        ("valid failure yield", ("failures", "valid_failure_yield")), ("valid failure rate", ("failures", "valid_failure_rate")),
        ("collisions", ("failures", "collisions")), ("near misses", ("failures", "near_misses")),
        ("distinct failure types", ("failures", "distinct_failure_types")), ("templates with a failure", ("failures", "templates_with_a_failure")),
        ("distinct failure situations", ("failures", "distinct_failure_situations")),
        ("median spread ratio (all scenes)", ("diversity", "spread_ratio_all")), ("median coverage ratio (all scenes)", ("diversity", "coverage_ratio_all")),
        ("median spread ratio (valid)", ("diversity", "spread_ratio_valid")), ("median coverage ratio (valid)", ("diversity", "coverage_ratio_valid")),
        ("median start cells per template", ("coverage", "median_start_cells_per_template")), ("seconds per run", ("seconds_per_run",))])
    table = []
    for lab, path in fields.items():
        bv = get(E["baseline"], path)
        vs = [get(E["vae_" + S.name], path) for S in sets]
        table.append(OrderedDict([("metric", lab), ("baseline", bv)] + [("vae_" + S.name, v) for S, v in zip(sets, vs)] +
                                 [("vae_mean", round(statistics.mean(vs), 4)), ("vae_sd", round(statistics.stdev(vs), 4) if len(vs) > 1 else 0.0)]))
    nov = [("median NN distance to baseline (baseline itself {:.3f})".format(E["vae_" + sets[0].name]["novelty"]["baseline_median_nn_distance_to_itself"]),
            ("novelty", "median_nn_distance_to_baseline")), ("duplicates of a baseline scene", ("novelty", "duplicates_of_a_baseline_scene")),
           ("duplicates within the baseline (reference)", ("novelty", "baseline_scenes_with_a_duplicate_in_baseline")),
           ("failure start cells (VAE)", ("novelty", "failure_start_cells")),
           ("failure start cells not in baseline", ("novelty", "failure_start_cells_not_in_baseline"))]
    for lab, path in nov:
        vs = [get(E["vae_" + S.name], path) for S in sets]
        table.append(OrderedDict([("metric", lab), ("baseline", "")] + [("vae_" + S.name, v) for S, v in zip(sets, vs)] +
                                 [("vae_mean", round(statistics.mean(vs), 4)), ("vae_sd", round(statistics.stdev(vs), 4) if len(vs) > 1 else 0.0)]))
    E["repetition_summary"] = table
    yd = [E["vae_" + S.name]["paired_vs_baseline"]["yield_difference"]["vae_minus_baseline"] for S in sets]
    E["yield_difference_over_repetitions"] = OrderedDict([("values", yd), ("mean", round(statistics.mean(yd), 4)),
                                                          ("sd", round(statistics.stdev(yd), 4) if len(yd) > 1 else 0.0)])
    if a.sweep and a.sweep.exists():
        sw = [r for r in read_csv(a.sweep) if r["config"] == "L4_H128x128_lr0.001_b0.03"]
        E["cost"] = OrderedDict([("training_seconds_selected_config_per_seed", [float(r["seconds"]) for r in sw]),
                                 ("training_seconds_whole_phase9_sweep", round(sum(float(r["seconds"]) for r in read_csv(a.sweep)), 1))])
    json.dump(E, open(a.out / "evaluation.json", "w"), indent=1, default=str)
    with open(a.out / "evaluation_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys())); w.writeheader(); w.writerows(table)
    with open(a.out / "per_template.csv", "w", newline="") as f:
        cols = list(per_template[0].keys())
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(per_template)

    # console
    print("\n{:<44} {:>10} ".format("metric", "baseline") + " ".join("{:>9}".format("vae_" + S.name) for S in sets) + "   vae mean +/- sd")
    for r in table:
        f = lambda v: "{:>9}".format("" if v == "" else (round(v, 3) if isinstance(v, float) else v))
        print("{:<44} {:>10} ".format(r["metric"][:44], f(r["baseline"])) + " ".join(f(r["vae_" + S.name]) for S in sets) +
              "   {} +/- {}".format(round(r["vae_mean"], 3), round(r["vae_sd"], 3)))
    print("\nPAIRED COMPARISON WITH THE BASELINE (same template and seed)")
    for S in sets:
        P = E["vae_" + S.name]["paired_vs_baseline"]
        print("  {}: failure +{} / -{} (McNemar p = {}), valid +{} / -{} (p = {}), yield difference {:+.4f}, 95% CI [{:+.4f}, {:+.4f}]".format(
            S.name, P["failure"]["baseline_no_vae_yes"], P["failure"]["baseline_yes_vae_no"], P["failure"]["mcnemar_exact_p"],
            P["valid"]["baseline_no_vae_yes"], P["valid"]["baseline_yes_vae_no"], P["valid"]["mcnemar_exact_p"],
            P["yield_difference"]["vae_minus_baseline"], *P["yield_difference"]["bootstrap_95ci_over_templates"]))
    print("  yield difference over repetitions: mean {:+.4f}, sd {:.4f}".format(E["yield_difference_over_repetitions"]["mean"], E["yield_difference_over_repetitions"]["sd"]))
    for S in sets:
        N = E["vae_" + S.name]["novelty"]
        print("  {}: failure situations not in baseline: {}; baseline situations not found: {}".format(
            S.name, len(N["failure_situations_not_in_baseline"]), len(N["baseline_failure_situations_not_found"])))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = ["baseline"] + ["vae_" + S.name for S in sets]
        fig, axs = plt.subplots(1, 4, figsize=(15, 3))
        for ax, (lab, path) in zip(axs, [("validity rate", ("validity", "validity_rate")), ("valid failure yield", ("failures", "valid_failure_yield")),
                                         ("valid failure rate", ("failures", "valid_failure_rate")), ("scene generated", ("executability", "scene_generated"))]):
            vals = [E[nm] for nm in names]
            m = [get(v, path) for v in vals]
            lo = [v for v in m]; ci = [E[nm][path[0]][path[1]] for nm in names]
            ax.bar(range(len(names)), m, yerr=[[a - c[1] for a, c in zip(m, ci)], [c[2] - a for a, c in zip(m, ci)]],
                   color=["grey"] + ["tab:blue"] * len(sets), capsize=3)
            ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8); ax.set_title(lab)
        fig.tight_layout(); fig.savefig(a.out / "eval_rates.png", dpi=150); plt.close(fig)
    except ImportError:
        print("matplotlib not installed: no figure")
    print("\nWritten to {}: evaluation.json, evaluation_table.csv, per_template.csv, eval_rates.png".format(a.out))


if __name__ == "__main__":
    main()