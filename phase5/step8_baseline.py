"""
Phase 5 - Baseline numbers for Scenic's own (random) sampling.

"""

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

MIN_VALID = 3            # valid runs needed for diversity values
BINS = 10                # coverage bins per slot
CELL_M = 10.0            # start-location grid cell size (m)
REF_SAMPLES = 2000       # simulations for the uniform reference values
REF_SEED = 0
Z = 1.959964             # 95 % normal quantile


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def wilson(k, n):
    if n == 0:
        return (None, None, None)
    p = k / n
    den = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / den
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return (p, max(0.0, c - h), min(1.0, c + h))


def spread(points):
    n = len(points)
    if n < 2:
        return None
    d = len(points[0])
    tot, cnt = 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            tot += math.sqrt(sum((a - b) ** 2 for a, b in zip(points[i], points[j])))
            cnt += 1
    return tot / cnt / math.sqrt(d)


def coverage(points):
    d = len(points[0])
    per_slot = []
    for k in range(d):
        bins = {min(BINS - 1, int(p[k] * BINS)) for p in points}
        per_slot.append(len(bins) / BINS)
    return sum(per_slot) / d


_ref_cache = {}


def uniform_reference(n, d):
    """Expected spread and coverage of n uniform random points in [0,1]^d."""
    key = (n, d)
    if key not in _ref_cache:
        rng = random.Random(REF_SEED + 1000 * n + d)
        reps = max(20, REF_SAMPLES // max(1, n))
        s = c = 0.0
        for _ in range(reps):
            pts = [[rng.random() for _ in range(d)] for _ in range(n)]
            s += spread(pts)
            c += coverage(pts)
        _ref_cache[key] = (s / reps, c / reps)
    return _ref_cache[key]


def failure_type(row):
    if row["label"] == "VALID_FAILURE_COLLISION":
        w = (row["first_collision_with"] or "").split(".")[0]
        return "collision: " + {"walker": "pedestrian", "static": "static geometry",
                                "traffic": "road furniture", "vehicle": "vehicle"}.get(w, w or "unknown")
    if row["label"] == "VALID_FAILURE_NEAR_MISS":
        rule = "gap" if row["reason"].startswith("gap") else "TTC"
        partner = (row["reason"].split(" to ")[-1].split(" at ")[0]).strip() if " to " in row["reason"] else "?"
        return "near miss ({}): {}".format(rule, partner)
    return None


def fmt(v, d=3):
    return "" if v is None else round(v, d)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset_runs.csv")
    parser.add_argument("--runs", default=None, help="run log, for ego start locations")
    parser.add_argument("--prefix", default="baseline", help="output name prefix (e.g. vae for the generator)")
    args = parser.parse_args()

    rows = [r for r in read_csv(args.dataset) if r["category"] != "EXCLUDED"]
    slots = [c[2:] for c in rows[0] if c.startswith("z:")]

    starts = {}
    if args.runs and Path(args.runs).is_file():
        with Path(args.runs).open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    ego = next((o for o in (r.get("objects") or []) if o.get("role") == "ego"), None)
                    if ego and ego.get("position"):
                        starts[(str(r["template_id"]), str(r["seed"]))] = (
                            int(ego["position"][0] // CELL_M), int(ego["position"][1] // CELL_M))

    def rates(rs):
        n = len(rs)
        v = [r for r in rs if r["category"] == "VALID"]
        fails = [r for r in v if r["outcome"] == "FAILURE"]
        out = {"runs": n, "valid": len(v), "inconsistent": sum(r["category"] == "INCONSISTENT" for r in rs),
               "invalid": sum(r["category"] == "INVALID" for r in rs), "failures": len(fails),
               "collisions": sum(r["label"] == "VALID_FAILURE_COLLISION" for r in v),
               "near_misses": sum(r["label"] == "VALID_FAILURE_NEAR_MISS" for r in v)}
        for name, k, m in (("validity_rate", len(v), n), ("inconsistency_rate", out["inconsistent"], n),
                           ("invalidity_rate", out["invalid"], n), ("valid_failure_rate", len(fails), len(v)),
                           ("valid_failure_yield", len(fails), n)):
            p, lo, hi = wilson(k, m)
            out[name], out[name + "_lo"], out[name + "_hi"] = p, lo, hi
        return out

    by_t = defaultdict(list)
    for r in rows:
        by_t[int(r["template_id"])].append(r)

    per_t, ratios_s, ratios_c = [], [], []
    for t in sorted(by_t):
        rs = by_t[t]
        row = {"template_id": t, "group": rs[0]["group"]}
        row.update(rates(rs))
        own = [s for s in slots if rs[0]["has:" + s] == "1"]
        valid = [r for r in rs if r["category"] == "VALID"]
        pts = [[float(r["z:" + s]) for s in own] for r in valid if all(r["z:" + s] != "" for s in own)]
        row["n_slots"] = len(own)
        row["spread"] = row["coverage"] = row["spread_ratio"] = row["coverage_ratio"] = None
        if own and len(pts) >= MIN_VALID:
            sp, cv = spread(pts), coverage(pts)
            rsp, rcv = uniform_reference(len(pts), len(own))
            row.update({"spread": sp, "coverage": cv, "spread_ratio": sp / rsp, "coverage_ratio": cv / rcv})
            ratios_s.append(sp / rsp)
            ratios_c.append(cv / rcv)
        ftypes = Counter(filter(None, (failure_type(r) for r in valid)))
        row["failure_types"] = len(ftypes)
        row["start_cells"] = len({starts[(r["template_id"], r["seed"])] for r in valid
                                  if (r["template_id"], r["seed"]) in starts}) if starts else None
        per_t.append(row)

    overall = rates(rows)
    all_ftypes = Counter(filter(None, (failure_type(r) for r in rows if r["category"] == "VALID")))

    # ---- write ----
    fields = ["template_id", "group", "runs", "valid", "inconsistent", "invalid", "failures",
              "collisions", "near_misses"]
    for m in ("validity_rate", "inconsistency_rate", "invalidity_rate", "valid_failure_rate", "valid_failure_yield"):
        fields += [m, m + "_lo", m + "_hi"]
    fields += ["n_slots", "spread", "spread_ratio", "coverage", "coverage_ratio", "failure_types", "start_cells"]
    with Path(args.prefix + "_per_template.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in per_t:
            w.writerow({k: fmt(r.get(k)) if isinstance(r.get(k), float) else r.get(k) for k in fields})

    def median(xs):
        xs = sorted(xs)
        return xs[len(xs) // 2] if xs else None
    overall_rows = []
    for m in ("validity_rate", "inconsistency_rate", "invalidity_rate", "valid_failure_rate", "valid_failure_yield"):
        overall_rows.append({"metric": m, "value": fmt(overall[m]), "ci95_lo": fmt(overall[m + "_lo"]),
                             "ci95_hi": fmt(overall[m + "_hi"])})
    overall_rows += [
        {"metric": "runs", "value": overall["runs"]}, {"metric": "valid", "value": overall["valid"]},
        {"metric": "valid failures", "value": overall["failures"]},
        {"metric": "templates with diversity values", "value": len(ratios_s)},
        {"metric": "median spread ratio (1 = uniform random)", "value": fmt(median(ratios_s))},
        {"metric": "median coverage ratio (1 = uniform random)", "value": fmt(median(ratios_c))},
        {"metric": "distinct failure types", "value": len(all_ftypes)},
        {"metric": "templates with at least one valid failure",
         "value": sum(1 for r in per_t if r["failures"] > 0)}]
    with Path(args.prefix + "_overall.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "value", "ci95_lo", "ci95_hi"])
        w.writeheader()
        w.writerows(overall_rows)
    with Path(args.prefix + "_failure_types.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["failure_type", "runs"])
        for k, v in all_ftypes.most_common():
            w.writerow([k, v])

    # ---- figures ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        out = Path(args.prefix + "_figures")
        out.mkdir(exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter([r["validity_rate"] for r in per_t], [r["valid_failure_rate"] or 0 for r in per_t],
                   s=[8 + 4 * r["valid"] for r in per_t], alpha=0.6, color="#2F5D8A")
        for r in per_t:
            if r["validity_rate"] < 0.6 or (r["valid_failure_rate"] or 0) > 0.85:
                ax.annotate(str(r["template_id"]), (r["validity_rate"], r["valid_failure_rate"] or 0), fontsize=7)
        ax.set_xlabel("validity rate")
        ax.set_ylabel("valid failure rate")
        ax.set_title("Per template (marker size = valid runs)", fontsize=10, loc="left")
        fig.tight_layout()
        fig.savefig(str(out / "validity_vs_failure.png"), dpi=150)
        plt.close(fig)
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
        axs[0].hist(ratios_s, bins=20, color="#2F7D4A", edgecolor="white")
        axs[0].axvline(1.0, color="#B03A2E", ls="--")
        axs[0].set_xlabel("spread ratio (1 = uniform random)")
        axs[0].set_ylabel("templates")
        axs[1].hist(ratios_c, bins=20, color="#2F7D4A", edgecolor="white")
        axs[1].axvline(1.0, color="#B03A2E", ls="--")
        axs[1].set_xlabel("coverage ratio (1 = uniform random)")
        fig.suptitle("Input diversity of the valid scenes per template", fontsize=10, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(str(out / "diversity_ratios.png"), dpi=150)
        plt.close(fig)
    except ImportError:
        pass

    # ---- printout ----
    line = "=" * 76
    print(line)
    print("BASELINE ({})   runs: {}   templates: {}".format(args.prefix, overall["runs"], len(per_t)))
    print(line)
    for m in ("validity_rate", "inconsistency_rate", "invalidity_rate", "valid_failure_rate", "valid_failure_yield"):
        print("  {:<22} {:.3f}   95% CI [{:.3f}, {:.3f}]".format(m, overall[m], overall[m + "_lo"], overall[m + "_hi"]))
    print("\n  valid {} of {}; valid failures {} ({} collisions, {} near misses)".format(
        overall["valid"], overall["runs"], overall["failures"], overall["collisions"], overall["near_misses"]))
    print("  templates with at least one valid failure: {} of {}".format(
        sum(1 for r in per_t if r["failures"] > 0), len(per_t)))
    print("\n  INPUT DIVERSITY ({} templates with >= {} valid runs)".format(len(ratios_s), MIN_VALID))
    print("    spread ratio   median {:.2f}  (min {:.2f}, max {:.2f})".format(median(ratios_s), min(ratios_s), max(ratios_s)))
    print("    coverage ratio median {:.2f}  (min {:.2f}, max {:.2f})".format(median(ratios_c), min(ratios_c), max(ratios_c)))
    print("\n  FAILURE TYPES ({} distinct)".format(len(all_ftypes)))
    for k, v in all_ftypes.most_common():
        print("    {:<40} {:>4}".format(k, v))
    if starts:
        cells = [r["start_cells"] for r in per_t if r["start_cells"] is not None]
        most = max(r["valid"] for r in per_t)
        print("\n  START LOCATIONS: median {} distinct {:.0f} m cells per template (of up to {} valid runs)".format(
            median(cells), CELL_M, most))
    print("\nWritten: {0}_overall.csv, {0}_per_template.csv, {0}_failure_types.csv, {0}_figures/".format(args.prefix))


if __name__ == "__main__":
    main()