"""
Phase 14 - Choose the guidance factor on the VALIDATION templates with a rule fixed in advance.

"""
import argparse, json, re
from pathlib import Path

MAX_VALIDITY_DROP = 0.02
MIN_SPREAD = 0.85
MIN_COVERAGE = 0.90
YIELD_TOLERANCE = 0.01
ALPHA = 0.05


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, required=True, help="evaluation.json of the validation sets")
    a = ap.parse_args()
    E = json.load(open(a.eval))
    base = E["baseline"]
    b_val = base["validity"]["validity_rate"][0]
    b_yield = base["failures"]["valid_failure_yield"][0]
    rows = []
    for key, S in E.items():
        m = re.match(r"vae_g(\d+(?:\.\d+)?)$", key)
        if not m:
            continue
        g = float(m.group(1))
        val = S["validity"]["validity_rate"][0]
        pv = S["paired_vs_baseline"]["valid"]
        pf = S["paired_vs_baseline"]["failure"]
        worse_sig = pv["baseline_yes_vae_no"] > pv["baseline_no_vae_yes"] and pv["mcnemar_exact_p"] < ALPHA
        spread = S["diversity"]["spread_ratio_all"]
        cov = S["diversity"]["coverage_ratio_all"]
        reasons = []
        if val < b_val - MAX_VALIDITY_DROP:
            reasons.append("validity {:.3f} more than {:.0f} points below Scenic".format(val, 100 * MAX_VALIDITY_DROP))
        if worse_sig:
            reasons.append("validity significantly worse scene by scene (p = {})".format(pv["mcnemar_exact_p"]))
        if spread < MIN_SPREAD:
            reasons.append("spread {:.3f} < {}".format(spread, MIN_SPREAD))
        if cov < MIN_COVERAGE:
            reasons.append("coverage {:.3f} < {}".format(cov, MIN_COVERAGE))
        rows.append(dict(g=g, validity=val, valid_gain=pv["baseline_no_vae_yes"], valid_loss=pv["baseline_yes_vae_no"], valid_p=pv["mcnemar_exact_p"],
                         failures=S["failures"]["valid_failures"], yld=S["failures"]["valid_failure_yield"][0],
                         coll=S["failures"]["collisions"], nm=S["failures"]["near_misses"],
                         fail_gain=pf["baseline_no_vae_yes"], fail_loss=pf["baseline_yes_vae_no"], fail_p=pf["mcnemar_exact_p"],
                         ci=S["paired_vs_baseline"]["yield_difference"]["bootstrap_95ci_over_templates"],
                         spread=spread, cov=cov, eligible=not reasons, reasons=reasons))
    if not rows:
        raise SystemExit("no sets named g<factor> in {}".format(a.eval))
    rows.sort(key=lambda r: r["g"])
    print("VALIDATION TEMPLATES: Scenic validity {:.3f}, failures {}, failure yield {:.3f}".format(
        b_val, base["failures"]["valid_failures"], b_yield))
    print("\n{:>6} {:>8} {:>12} {:>8} {:>7} {:>11} {:>14} {:>7} {:>8}  eligible".format(
        "factor", "validity", "valid +/-(p)", "failures", "yield", "coll/near", "fail +/-(p)", "spread", "coverage"))
    for r in rows:
        print("{:>6g} {:>8.3f} {:>12} {:>8} {:>7.3f} {:>11} {:>14} {:>7.3f} {:>8.3f}  {}".format(
            r["g"], r["validity"], "+{}/-{} ({})".format(r["valid_gain"], r["valid_loss"], r["valid_p"]), r["failures"], r["yld"],
            "{}/{}".format(r["coll"], r["nm"]), "+{}/-{} ({})".format(r["fail_gain"], r["fail_loss"], r["fail_p"]),
            r["spread"], r["cov"], "yes" if r["eligible"] else "no: " + "; ".join(r["reasons"])))
    print("\nyield difference vs Scenic, 95% CI over templates: " + ", ".join(
        "g{:g} [{:+.3f}, {:+.3f}]".format(r["g"], r["ci"][0], r["ci"][1]) for r in rows))
    elig = [r for r in rows if r["eligible"]]
    if not elig:
        print("\nDECISION: no factor is eligible -> guidance is not used (factor 0)")
        chosen = 0
    else:
        best = max(r["yld"] for r in elig)
        chosen = min(r["g"] for r in elig if r["yld"] >= best - YIELD_TOLERANCE)
        print("\nDECISION: factor {:g} (highest eligible yield {:.3f}; smallest eligible factor within {:.0f} point of it)".format(
            chosen, best, 100 * YIELD_TOLERANCE))
    json.dump(dict(rule=dict(max_validity_drop=MAX_VALIDITY_DROP, min_spread=MIN_SPREAD, min_coverage=MIN_COVERAGE,
                             yield_tolerance=YIELD_TOLERANCE, alpha=ALPHA),
                   baseline=dict(validity=b_val, yield_=b_yield), factors=rows, chosen=chosen),
              open(a.eval.parent / "guidance_selection.json", "w"), indent=1)
    print("Written: {}".format(a.eval.parent / "guidance_selection.json"))


if __name__ == "__main__":
    main()