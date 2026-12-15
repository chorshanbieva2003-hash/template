"""
Phase 12 - Check and log the runs of the generated scenarios.

"""
import argparse, csv, hashlib, json, math
from collections import Counter, OrderedDict
from pathlib import Path

FINAL = {"completed", "generation_rejected", "generation_error", "spawn_failed", "simulation_rejected"}


def last_records(path):
    last = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                last[(int(r["template_id"]), int(r["seed"]))] = r
    return last


def read_labels(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {(int(r["template_id"]), int(r["seed"])): r for r in csv.DictReader(f)}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ego_start(r):
    for o in r.get("objects") or []:
        if o.get("role") == "ego" or o.get("index") == 0:
            return o.get("position")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--generated", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--baseline-runs", type=Path, required=True)
    ap.add_argument("--baseline-labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("."))
    a = ap.parse_args()

    gen = OrderedDict()
    with open(a.generated, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                g = json.loads(line)
                gen[(int(g["template_id"]), int(g["seed"]))] = g["params"]
    runs, base = last_records(a.runs), last_records(a.baseline_runs)
    lab, blab = read_labels(a.labels), read_labels(a.baseline_labels)
    with open(a.runs, encoding="utf-8") as f:
        n_lines = sum(1 for l in f if l.strip())

    S = OrderedDict()
    S["files"] = OrderedDict((str(p), sha256(p)) for p in (a.runs, a.generated, a.labels, a.baseline_runs, a.baseline_labels))
    keys = list(gen)
    temps = sorted({t for t, _ in keys})
    missing = [k for k in keys if k not in runs]
    nonfinal = [k for k in keys if k in runs and runs[k].get("status") not in FINAL]
    S["completeness"] = OrderedDict([("generated_scenes", len(keys)), ("templates", temps), ("run_records_in_log", n_lines),
                                     ("scenes_with_a_run", len(keys) - len(missing)), ("missing", [list(k) for k in missing]),
                                     ("final_status_not_reached", [[k[0], k[1], runs[k].get("status")] for k in nonfinal]),
                                     ("scenes_with_a_label", sum(1 for k in keys if k in lab))])

    # parameters applied
    applied, not_applied, no_scene, maxdiff = 0, [], 0, 0.0
    for k in keys:
        r = runs.get(k)
        if r is None:
            continue
        if r.get("params") is None:
            no_scene += 1; continue                     # generation rejected: no scene, nothing to compare
        ok = True
        for name, v in gen[k].items():
            got = r["params"].get(name)
            try:
                d = abs(float(got) - float(v))
            except (TypeError, ValueError):
                d = float("inf")
            maxdiff = max(maxdiff, d)
            if d > 1e-6 * max(1.0, abs(float(v))):
                ok = False
        if ok and r.get("generated_params_applied", True):
            applied += 1
        else:
            not_applied.append(list(k))
    S["parameters_applied"] = OrderedDict([("scenes_with_a_scene", applied + len(not_applied)), ("applied", applied),
                                           ("not_applied", not_applied), ("no_scene_generated", no_scene),
                                           ("max_abs_difference", maxdiff if maxdiff != float("inf") else "n/a")])

    # pairing with the baseline (same template and seed)
    same_w = same_pos = both = 0
    dist = []
    for k in keys:
        r, b = runs.get(k), base.get(k)
        if not r or not b or r.get("params") is None or b.get("params") is None:
            continue
        both += 1
        if r["params"].get("weather") == b["params"].get("weather"):
            same_w += 1
        p, q = ego_start(r), ego_start(b)
        if p and q:
            dd = math.hypot(p[0] - q[0], p[1] - q[1]); dist.append(dd)
            if dd < 0.01:
                same_pos += 1
    S["pairing_with_baseline"] = OrderedDict([("scenes_generated_in_both", both), ("same_weather", same_w), ("same_ego_start_position", same_pos),
                                              ("median_ego_start_distance_m", round(sorted(dist)[len(dist) // 2], 3) if dist else None),
                                              ("note", "same weather and start position = the comparison with the baseline is paired")])

    # statuses and labels
    st_g = Counter(runs[k]["status"] for k in keys if k in runs)
    st_b = Counter(base[k]["status"] for k in keys if k in base)
    lb_g = Counter(lab[k]["label"] for k in keys if k in lab)
    lb_b = Counter(blab[k]["label"] for k in keys if k in blab)
    def rates(L):
        n = sum(L.values()); v = sum(c for l, c in L.items() if l.startswith("VALID"))
        f = sum(c for l, c in L.items() if l.startswith("VALID_FAILURE"))
        return OrderedDict([("runs", n), ("valid", v), ("valid_failures", f),
                            ("validity_rate", round(v / n, 4) if n else None),
                            ("valid_failure_rate", round(f / v, 4) if v else None),
                            ("valid_failure_yield", round(f / n, 4) if n else None)])
    S["status"] = OrderedDict([("generated", dict(st_g)), ("baseline_same_scenes", dict(st_b))])
    S["labels"] = OrderedDict([("generated", dict(lb_g)), ("baseline_same_scenes", dict(lb_b))])
    S["preview_rates"] = OrderedDict([("generated", rates(lb_g)), ("baseline_same_scenes", rates(lb_b)),
                                      ("note", "first look only; the comparison with confidence intervals is the next phase")])
    tsec = [runs[k].get("total_run_seconds") or 0 for k in keys if k in runs]
    S["time"] = OrderedDict([("worker_seconds_total", round(sum(tsec), 1)), ("mean_seconds_per_run", round(sum(tsec) / len(tsec), 2) if tsec else None),
                             ("mean_compile_seconds", round(sum(runs[k].get("compile_seconds") or 0 for k in keys if k in runs) / max(1, len(tsec)), 2))])
    a.out.mkdir(parents=True, exist_ok=True)
    json.dump(S, open(a.out / "check_summary.json", "w"), indent=1)

    with open(a.out / "paired_runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["template_id", "seed", "baseline_status", "generated_status", "baseline_label", "generated_label",
                    "baseline_weather", "generated_weather", "ego_start_distance_m", "generated_params"])
        for k in keys:
            r, b = runs.get(k, {}), base.get(k, {})
            p, q = ego_start(r) if r else None, ego_start(b) if b else None
            w.writerow([k[0], k[1], b.get("status"), r.get("status"), blab.get(k, {}).get("label"), lab.get(k, {}).get("label"),
                        (b.get("params") or {}).get("weather"), (r.get("params") or {}).get("weather"),
                        round(math.hypot(p[0] - q[0], p[1] - q[1]), 3) if p and q else "", json.dumps(gen[k])])

    c = S["completeness"]; pa = S["parameters_applied"]; pr = S["pairing_with_baseline"]
    print("CHECKS")
    print("  {} every generated scene has a run record ({} of {})".format("PASS" if not missing else "FAIL", c["scenes_with_a_run"], len(keys)))
    print("  {} every run reached a final status".format("PASS" if not nonfinal else "FAIL ({})".format(len(nonfinal))))
    print("  {} every run is labelled ({} of {})".format("PASS" if c["scenes_with_a_label"] == len(keys) else "FAIL", c["scenes_with_a_label"], len(keys)))
    print("  {} generated parameters applied in every generated scene ({} of {}; largest difference {})".format(
        "PASS" if not pa["not_applied"] else "FAIL", pa["applied"], pa["scenes_with_a_scene"], pa["max_abs_difference"]))
    print("\nPAIRING WITH THE BASELINE (same template and seed, {} scenes generated in both)".format(pr["scenes_generated_in_both"]))
    print("  same weather: {}   same ego start position: {}   median start distance: {} m".format(
        pr["same_weather"], pr["same_ego_start_position"], pr["median_ego_start_distance_m"]))
    print("\nSTATUS            generated  baseline")
    for s in sorted(set(st_g) | set(st_b)):
        print("  {:<20} {:>6} {:>9}".format(s, st_g.get(s, 0), st_b.get(s, 0)))
    print("\nLABEL                          generated  baseline")
    for l in sorted(set(lb_g) | set(lb_b)):
        print("  {:<30} {:>6} {:>9}".format(l, lb_g.get(l, 0), lb_b.get(l, 0)))
    g, b = S["preview_rates"]["generated"], S["preview_rates"]["baseline_same_scenes"]
    print("\nPREVIEW (first look; full comparison next phase)")
    for k_ in ("validity_rate", "valid_failure_rate", "valid_failure_yield"):
        print("  {:<22} generated {}   baseline {}".format(k_, g[k_], b[k_]))
    print("\nWritten: check_summary.json, paired_runs.csv")


if __name__ == "__main__":
    main()