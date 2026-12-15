"""
Phase 4 - Hand check of the automatic labels.

    python step6_hand_check.py --evaluate
"""

import argparse
import csv
import importlib.util
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

SAMPLE_PER_LABEL = 5
SAMPLE_NO_SIGNALS = 2      # per label for runs without raw signals
FOCUS_PER_GROUP = 3
RANDOM_SEED = 42
OUT_DIR = Path("hand_check")
SHEET = OUT_DIR / "hand_check_sheet.csv"
ADJACENT_LANE_TEMPLATES = {15, 58, 60, 62}

SIGNAL_LABELS = {"VALID_SUCCESS", "VALID_FAILURE_COLLISION", "VALID_FAILURE_NEAR_MISS",
                 "INCONSISTENT_NO_EXECUTION", "INCONSISTENT_NO_INTERACTION",
                 "INVALID_SETUP_COLLISION"}


def load_labeller(path):
    spec = importlib.util.spec_from_file_location("labeller", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_csv(path):
    """Read a CSV written by this script or re-saved by Excel: accepts comma
    or semicolon separators (Excel in Italian/German locales uses ';') and
    UTF-8 with or without BOM, or Windows-1252."""
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    first = text.splitlines()[0] if text else ""
    delimiter = ";" if first.count(";") > first.count(",") else ","
    return list(csv.DictReader(text.splitlines(), delimiter=delimiter))


# ---------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------

def draw_sample(rows):
    rng = random.Random(RANDOM_SEED)
    chosen, keys = [], set()

    def take(pool, n, stratum):
        pool = [r for r in pool if (r["template_id"], r["seed"]) not in keys]
        for r in rng.sample(pool, min(n, len(pool))):
            keys.add((r["template_id"], r["seed"]))
            chosen.append(dict(r, stratum=stratum))

    by_label = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(r)
    for label in sorted(by_label):
        if label.startswith("EXCLUDED"):
            continue
        n = SAMPLE_PER_LABEL if label in SIGNAL_LABELS else SAMPLE_NO_SIGNALS
        take(by_label[label], n, "label: " + label)

    near = by_label.get("VALID_FAILURE_NEAR_MISS", [])
    take([r for r in near if int(r["template_id"]) in ADJACENT_LANE_TEMPLATES],
         FOCUS_PER_GROUP, "focus: close pass, templates 15/58/60/62")

    def gap_at_trigger(r):
        m = re.search(r"gap ([\d.]+) m < 1\.0", r["reason"])
        return float(m.group(1)) if m else None
    take([r for r in near if gap_at_trigger(r) is not None and gap_at_trigger(r) >= 0.9],
         FOCUS_PER_GROUP, "focus: marginal vehicle gap 0.9-1.0 m")
    take([r for r in near if r["reason"].startswith("TTC")],
         FOCUS_PER_GROUP, "focus: TTC near miss")
    take([r for r in by_label.get("VALID_SUCCESS", []) if r["time_limit"] == "True"],
         FOCUS_PER_GROUP, "focus: success that ended at the time limit")

    chosen.sort(key=lambda r: (r["label"], int(r["template_id"]), int(r["seed"])))
    return chosen


# ---------------------------------------------------------------------
# Pictures
# ---------------------------------------------------------------------

def key_step(row):
    if row["label"] == "VALID_FAILURE_COLLISION" and row["first_collision_step"]:
        return int(float(row["first_collision_step"]))
    m = re.search(r"at step (\d+)", row["reason"])
    if m:
        return int(m.group(1))
    if row.get("min_gap_step"):
        return int(float(row["min_gap_step"]))
    return 0


def draw(row, raw, lab, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    traj = raw["trajectory"]
    dt = raw.get("timestep", 0.1)
    k = min(key_step(row), len(traj) - 1)
    colors = {"Car": "#D68910", "Pedestrian": "#B03A2E", "Bicycle": "#7D3C98"}

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6),
                           gridspec_kw={"width_ratios": [1.25, 1, 1]})

    # 1. top-down view
    a = ax[0]
    n_obj = len(traj[0]["objects"])
    for i in range(n_obj):
        xs = [s["objects"][i]["position"][0] for s in traj]
        ys = [s["objects"][i]["position"][1] for s in traj]
        o = traj[0]["objects"][i]
        c = "#2F5D8A" if o["role"] == "ego" else colors.get(o["class"], "#777777")
        a.plot(xs, ys, color=c, lw=1.2, label="ego" if o["role"] == "ego" else o["class"])
        a.plot(xs[0], ys[0], "o", color=c, ms=4)
    state = traj[k]
    ego = next(o for o in state["objects"] if o["role"] == "ego")
    others = [o for o in state["objects"] if o is not ego]
    nearest = min(others, key=lambda o: lab.gap(ego, o)) if others else None
    for o, c in ((ego, "#2F5D8A"),) + (((nearest, "#B03A2E"),) if nearest else ()):
        a.add_patch(Polygon(lab.rectangle(o), closed=True, fill=True, alpha=0.5,
                            facecolor=c, edgecolor="black", lw=0.8))
    if nearest is not None:
        cx, cy = ego["position"][0], ego["position"][1]
        a.set_xlim(cx - 30, cx + 30)
        a.set_ylim(cy - 30, cy + 30)
    a.set_aspect("equal")
    a.set_title("top-down view; rectangles at step {} (t = {:.1f} s)".format(k, k * dt), fontsize=9)
    a.legend(fontsize=7, loc="upper right")

    # 2. ego speed
    t = [s["sim_time"] for s in traj]
    v = [next(o for o in s["objects"] if o["role"] == "ego")["speed"] or 0 for s in traj]
    ax[1].plot(t, v, color="#2F5D8A")
    ax[1].axvline(k * dt, color="#B03A2E", lw=1)
    first_contact = {}
    for c in raw.get("collisions", []):
        if c.get("step") is not None:
            key = c.get("other_actor_id")
            if key not in first_contact or c["step"] < first_contact[key][0]:
                first_contact[key] = (c["step"], str(c.get("other_actor_type")))
    for step, kind in first_contact.values():
        ax[1].axvline(step * dt, color="#D68910", lw=1.2, ls="--")
        ax[1].text(step * dt, ax[1].get_ylim()[1], " " + kind.split(".")[-1], rotation=90,
                   va="top", ha="left", fontsize=7, color="#9C640C")
    ax[1].set_xlabel("simulated time [s]")
    ax[1].set_ylabel("ego speed [m/s]")
    ax[1].set_title("ego speed (red: key moment, orange: first contact per object)", fontsize=9)

    # 3. gap to nearest road user
    gaps = []
    for s in traj:
        e = next(o for o in s["objects"] if o["role"] == "ego")
        g = [lab.gap(e, o) for o in s["objects"] if o is not e and o.get("class") in lab.ROAD_USERS]
        gaps.append(min(g) if g else None)
    if any(g is not None for g in gaps):
        ax[2].plot(t, [g if g is not None else float("nan") for g in gaps], color="#2F7D4A")
        ax[2].axhline(lab.GAP_VEHICLE, ls="--", color="#999999", lw=0.8)
        ax[2].axhline(lab.GAP_PEDESTRIAN, ls=":", color="#999999", lw=0.8)
        ax[2].text(t[-1], lab.GAP_VEHICLE, " vehicle {} m".format(lab.GAP_VEHICLE), fontsize=7, va="bottom", ha="right")
        ax[2].text(t[-1], lab.GAP_PEDESTRIAN, " pedestrian {} m".format(lab.GAP_PEDESTRIAN), fontsize=7, va="top", ha="right")
        ax[2].axvline(k * dt, color="#B03A2E", lw=1)
        ax[2].set_ylim(0, min(30, max(g for g in gaps if g is not None) + 1))
    else:
        ax[2].text(0.5, 0.5, "no other road user\n(ego only or static objects)",
                   ha="center", va="center", transform=ax[2].transAxes)
    ax[2].set_xlabel("simulated time [s]")
    ax[2].set_ylabel("gap to nearest road user [m]")
    ax[2].set_title("gap (estimated rectangles)", fontsize=9)

    fig.suptitle("template {}  seed {}  |  {}  |  {}".format(
        row["template_id"], row["seed"], row["label"], row["reason"][:90]), fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(str(path), dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------

def prepare(args):
    lab = load_labeller(args.label_script)
    rows = read_csv(args.labels)
    log_reason = {}
    if args.runs and Path(args.runs).exists():
        with Path(args.runs).open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    msg = r.get("rejection_reason") or r.get("error") or ""
                    log_reason[(str(r["template_id"]), str(r["seed"]))] = str(msg)[:200]

    sample = draw_sample(rows)
    OUT_DIR.mkdir(exist_ok=True)
    out = []
    for i, r in enumerate(sample, 1):
        picture = ""
        raw_path = Path(args.raw_dir) / "template_{:03d}_seed_{:06d}.json".format(
            int(r["template_id"]), int(r["seed"]))
        if r["label"] in SIGNAL_LABELS and raw_path.is_file():
            with raw_path.open(encoding="utf-8") as f:
                raw = json.load(f)
            picture = "{:02d}_t{:03d}_s{:02d}_{}.png".format(
                i, int(r["template_id"]), int(r["seed"]), r["label"])
            draw(r, raw, lab, OUT_DIR / picture)
        out.append({
            "no": i, "template_id": r["template_id"], "seed": r["seed"],
            "stratum": r["stratum"], "category": r.get("category", ""), "label": r["label"],
            "reason": r["reason"] or log_reason.get((r["template_id"], r["seed"]), ""),
            "min_gap": r.get("min_gap", ""), "min_ttc": r.get("min_ttc", ""),
            "time_limit": r.get("time_limit", ""), "picture": picture,
            "verdict": "", "correct_label": "", "comment": ""})
        print("{:>3}  t{:>3} s{:>2}  {:<28} {}".format(
            i, r["template_id"], r["seed"], r["label"], picture or "(no picture: check the reason)"))

    with SHEET.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("\n{} runs sampled, {} pictures in {}\\".format(
        len(out), sum(1 for r in out if r["picture"]), OUT_DIR))
    print("Fill in {}: verdict = correct / wrong / unsure; if wrong, correct_label.".format(SHEET))
    print("Then run:  python step6_hand_check.py --evaluate")


def evaluate():
    if not SHEET.exists():
        raise SystemExit(
            "No {} in this folder yet.\n"
            "First prepare the hand check (creates the pictures and the sheet):\n"
            "  python step6_hand_check.py --labels run_labels.csv "
            "--runs ..\\phase3\\pilot_20.jsonl --raw-dir ..\\phase3\\raw_pilot_20\n"
            "then fill in the sheet, then run --evaluate again.".format(SHEET))
    rows = read_csv(SHEET)
    rows = [{k.strip(): (v or "") for k, v in r.items() if k} for r in rows]
    done = [r for r in rows if r.get("verdict", "").strip()]
    print("checked {} of {} runs".format(len(done), len(rows)))
    per = defaultdict(Counter)
    for r in done:
        per[r["label"]][r["verdict"].strip().lower()] += 1
    print("\n{:<30} {:>8} {:>6} {:>7} {:>9}".format("label", "correct", "wrong", "unsure", "agreement"))
    tot = Counter()
    for label in sorted(per):
        c = per[label]
        tot.update(c)
        judged = c["correct"] + c["wrong"]
        print("{:<30} {:>8} {:>6} {:>7} {:>9}".format(
            label, c["correct"], c["wrong"], c["unsure"],
            "{:.0%}".format(c["correct"] / judged) if judged else "-"))
    judged = tot["correct"] + tot["wrong"]
    print("{:<30} {:>8} {:>6} {:>7} {:>9}".format(
        "TOTAL", tot["correct"], tot["wrong"], tot["unsure"],
        "{:.0%}".format(tot["correct"] / judged) if judged else "-"))
    wrong = [r for r in done if r["verdict"].strip().lower() in ("wrong", "unsure")]
    if wrong:
        print("\nwrong / unsure:")
        for r in wrong:
            print("  t{} s{}: {} -> {}  ({})".format(
                r["template_id"], r["seed"], r["label"], r["correct_label"] or "?", r["comment"]))
    by_stratum = defaultdict(Counter)
    for r in done:
        by_stratum[r["stratum"]][r["verdict"].strip().lower()] += 1
    print("\nby sampling group:")
    for s in sorted(by_stratum):
        c = by_stratum[s]
        print("  {:<48} correct {}, wrong {}, unsure {}".format(s, c["correct"], c["wrong"], c["unsure"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", default="run_labels.csv")
    parser.add_argument("--runs", default=None, help="run log, for messages of runs without raw signals")
    parser.add_argument("--raw-dir", default="raw_pilot_20")
    parser.add_argument("--label-script", default=str(Path(__file__).with_name("step5_label_runs.py")))
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.evaluate:
        evaluate()
    else:
        prepare(args)


if __name__ == "__main__":
    main()