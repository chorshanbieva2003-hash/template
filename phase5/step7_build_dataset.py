"""
Phase 5 - Build the labelled dataset: one row per run.

"""

import argparse
import csv
import hashlib
import json
from collections import Counter, OrderedDict
from datetime import datetime, timezone
from pathlib import Path

TECHNICAL_PARAMS = {"address", "port", "timeout", "render", "record", "map",
                    "map_options", "carla_map", "timestep", "verifaiSamplerType",
                    "weather"}
LABEL_COLUMNS = ["status", "category", "outcome", "label", "reason", "time_limit",
                 "no_adversary", "states", "ego_max_speed", "min_gap", "min_gap_with",
                 "min_gap_step", "min_ttc", "min_ttc_with", "min_ttc_step",
                 "interaction_step", "collision_episodes", "first_collision_step",
                 "first_collision_with"]
RUN_COLUMNS = ["generation_iterations", "generation_seconds", "simulation_seconds",
               "simulated_seconds", "total_run_seconds", "termination_type",
               "termination_reason"]
TOL = 1e-9


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--phase2-dir", type=Path, required=True,
                        help="folder with base_groups.csv, vae_roles.csv, vae_slots.csv, vae_templates.csv")
    parser.add_argument("--out", type=Path, default=Path("dataset_runs.csv"))
    parser.add_argument("--info", type=Path, default=Path("dataset_info.json"))
    args = parser.parse_args()

    p2 = args.phase2_dir
    files = {"runs": args.runs, "labels": args.labels,
             "base_groups": p2 / "base_groups.csv", "vae_roles": p2 / "vae_roles.csv",
             "vae_slots": p2 / "vae_slots.csv", "vae_templates": p2 / "vae_templates.csv"}
    for k, f in files.items():
        if not Path(f).is_file():
            raise SystemExit("Missing {}: {}".format(k, f))

    # ---- inputs ----
    runs = OrderedDict()
    with args.runs.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                runs[(int(r["template_id"]), int(r["seed"]))] = r   # last line wins
    labels = {(int(r["template_id"]), int(r["seed"])): r for r in read_csv(args.labels)}
    groups = {int(r["template_id"]): r["group"] for r in read_csv(files["base_groups"])}
    slots = [r["slot"] for r in read_csv(files["vae_slots"])]
    vt = {int(r["template_id"]): r for r in read_csv(files["vae_templates"])}
    cond_cols = [c for c in read_csv(files["vae_templates"])[0]
                 if not c.startswith(("has:", "lo:", "hi:")) and c not in ("template_id", "group")]
    inputs = {}
    for r in read_csv(files["vae_roles"]):
        if r["role"] == "input":
            inputs.setdefault(int(r["template_id"]), []).append(r)

    param_names = sorted({k for r in runs.values() if r.get("params")
                          for k in r["params"] if k not in TECHNICAL_PARAMS})

    # ---- rows ----
    rows, problems = [], []
    for (t, s), r in sorted(runs.items()):
        lab = labels.get((t, s))
        if lab is None:
            problems.append("no label for template {} seed {}".format(t, s))
            continue
        row = OrderedDict([("template_id", t), ("seed", s), ("group", groups.get(t, ""))])
        for c in LABEL_COLUMNS:
            row[c] = lab.get(c, "")
        for c in RUN_COLUMNS:
            row[c] = r.get(c, "")
        P = r.get("params") or {}
        row["weather"] = P.get("weather", "")
        for c in cond_cols:
            row["cond:" + c] = vt[t][c]
        row["n_inputs"] = vt[t]["n_inputs"]
        by_slot = {i["slot"]: i for i in inputs.get(t, [])}
        for sl in slots:
            has = vt[t]["has:" + sl] == "1"
            row["has:" + sl] = int(has)
            x = z = ""
            if has and P:
                i = by_slot[sl]
                if sl.endswith(".gap"):
                    x = P[i["name"]] - P[i["depends_on"]]
                else:
                    x = P[i["name"]]
                lo, hi = float(vt[t]["lo:" + sl]), float(vt[t]["hi:" + sl])
                z = (x - lo) / (hi - lo)
                if not (-TOL <= z <= 1 + TOL):
                    problems.append("t{} s{} {}: value {} outside [{}, {}]".format(t, s, sl, x, lo, hi))
                x, z = round(x, 6), round(min(1.0, max(0.0, z)), 6)
            row["x:" + sl] = x
            row["z:" + sl] = z
        for name in param_names:
            v = P.get(name, "")
            row["param:" + name] = round(v, 6) if isinstance(v, float) else v
        rows.append(row)

    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- info ----
    cats = Counter(r["category"] for r in rows)
    outs = Counter(r["outcome"] for r in rows if r["category"] == "VALID")
    info = OrderedDict([
        ("created_utc", datetime.now(timezone.utc).isoformat()),
        ("rows", len(rows)), ("templates", len({r["template_id"] for r in rows})),
        ("categories", dict(cats)), ("valid_outcomes", dict(outs)),
        ("sources", {k: {"file": str(v), "sha256_16": sha(v)} for k, v in files.items()}),
        ("column_groups", OrderedDict([
            ("ids", ["template_id", "seed", "group"]),
            ("labels", LABEL_COLUMNS), ("run", RUN_COLUMNS + ["weather"]),
            ("condition", ["cond:" + c for c in cond_cols] + ["n_inputs"]),
            ("vae_inputs", "has:/x:/z: per slot: " + ", ".join(slots)),
            ("scenario_parameters", ["param:" + n for n in param_names])])),
        ("notes", ["z: = (x - lo) / (hi - lo) with the template's interval from Phase 2",
                   "x:/z: are empty when the run produced no scene (generation rejected/error)",
                   "the last run-log line of a (template, seed) is authoritative"]),
    ])
    with args.info.open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    # ---- printout and checks ----
    line = "=" * 74
    print(line)
    print("DATASET   rows: {}   templates: {}   columns: {}".format(
        len(rows), info["templates"], len(rows[0])))
    print(line)
    for c in ("VALID", "INCONSISTENT", "INVALID", "EXCLUDED"):
        if cats[c]:
            extra = "  ({})".format(", ".join("{} {}".format(k, v) for k, v in outs.most_common())) if c == "VALID" else ""
            print("  {:<13} {:>5}{}".format(c, cats[c], extra))
    with_inputs = [r for r in rows if r["category"] == "VALID" and any(r["x:" + s] != "" for s in slots)]
    print("\n  valid runs with VAE inputs: {}".format(len(with_inputs)))
    print("  VAE slots: {}; scenario parameter columns: {}".format(len(slots), len(param_names)))
    print("\nCHECKS")
    checks = [
        (len(rows) == len(runs), "one row per (template, seed) in the run log ({})".format(len(rows))),
        (not any(p.startswith("no label") for p in problems), "every run has a label"),
        (not any("outside" in p for p in problems), "every normalised input lies in [0, 1]"),
        (all((r["x:" + s] != "") <= (r["has:" + s] == 1) for r in rows for s in slots),
         "values only in slots the template has"),
        (all(r["x:" + s] != "" for r in rows if r["status"] not in ("generation_rejected", "generation_error")
             for s in slots if r["has:" + s] == 1),
         "every generated scene has a value in each of its slots"),
    ]
    for ok, text in checks:
        print("  {} {}".format("PASS" if ok else "FAIL", text))
    for p in problems[:10]:
        print("     " + p)
    print("\nWritten: {}, {}".format(args.out, args.info))


if __name__ == "__main__":
    main()