"""
Labelling v1: category and safety outcome of every run.


"""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------------
# Evaluation policy (thresholds)
# ---------------------------------------------------------------------

GAP_PEDESTRIAN = 0.5      # m, near miss with a pedestrian or cyclist
GAP_VEHICLE = 1.0         # m, near miss with a vehicle
TTC_CRIT = 1.5            # s, near miss by time to collision
EGO_MOVING = 1.0          # m/s, near misses count only while the ego moves
INTERACTION_GAP = 25.0    # m, the interaction "happened" below this gap ...
                          # (above the largest reaction distance in any template:
                          # SAFE_DIST 8-20 m, SAFETY_DIST 10-20 m, Phase 2; the
                          # ego brakes at that distance, so a safe yield happens
                          # 10-25 m from the adversary)
INTERACTION_TTC = 4.0     # s, ... or below this TTC
MIN_CLOSING_SPEED = 0.5   # m/s, TTC only for pairs approaching this fast
TTC_STEP = 0.05           # s, time resolution of the TTC prediction
EPISODE_FRAMES = 2        # collision events this close belong to one episode

# ---------------------------------------------------------------------
# Object classes and estimated half extents (half-length, half-width) in m
# ---------------------------------------------------------------------

VEHICLES = {"Car", "NPCCar", "Truck", "Bus", "Motorcycle"}
VULNERABLE = {"Pedestrian", "Bicycle"}
ROAD_USERS = VEHICLES | VULNERABLE

EXTENTS_BY_BLUEPRINT = {"vehicle.mini.cooper_s_2021": (1.93, 0.92)}
EXTENTS_BY_CLASS = {"Car": (2.3, 1.0), "NPCCar": (2.3, 1.0), "Truck": (4.0, 1.3),
                    "Bus": (5.5, 1.4), "Motorcycle": (1.1, 0.4), "Bicycle": (0.9, 0.35),
                    "Pedestrian": (0.25, 0.25)}
EXTENTS_DEFAULT = (0.5, 0.5)

VALID_LABELS = {"VALID_FAILURE_COLLISION", "VALID_FAILURE_NEAR_MISS", "VALID_SUCCESS"}


def category(label):
    return label.split("_")[0]          # VALID / INCONSISTENT / INVALID / EXCLUDED


def outcome(label):
    if label in UNSAFE_LABELS:
        return "FAILURE"
    if label == "VALID_SUCCESS":
        return "SUCCESS"
    return ""
UNSAFE_LABELS = {"VALID_FAILURE_COLLISION", "VALID_FAILURE_NEAR_MISS"}


def extents(obj):
    bp = obj.get("blueprint")
    if bp in EXTENTS_BY_BLUEPRINT:
        return EXTENTS_BY_BLUEPRINT[bp]
    return EXTENTS_BY_CLASS.get(obj.get("class"), EXTENTS_DEFAULT)


# ---------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------

def rectangle(obj):
    x, y = obj["position"][0], obj["position"][1]
    h = obj.get("heading") or 0.0
    fx, fy = -math.sin(h), math.cos(h)          # forward
    rx, ry = math.cos(h), math.sin(h)           # right
    hl, hw = extents(obj)
    return [(x + sf * fx * hl + sr * rx * hw, y + sf * fy * hl + sr * ry * hw)
            for sf, sr in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


def _overlap(a, b):
    for poly in (a, b):
        for i in range(4):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % 4]
            ax, ay = y2 - y1, x1 - x2
            pa = [ax * px + ay * py for px, py in a]
            pb = [ax * px + ay * py for px, py in b]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


def _point_segment(p, s1, s2):
    vx, vy = s2[0] - s1[0], s2[1] - s1[1]
    wx, wy = p[0] - s1[0], p[1] - s1[1]
    L = vx * vx + vy * vy
    t = 0.0 if L == 0 else max(0.0, min(1.0, (wx * vx + wy * vy) / L))
    return math.hypot(wx - t * vx, wy - t * vy)


def gap(a_obj, b_obj):
    a, b = rectangle(a_obj), rectangle(b_obj)
    if _overlap(a, b):
        return 0.0
    best = float("inf")
    for p, q in ((a, b), (b, a)):
        for pt in p:
            for i in range(4):
                best = min(best, _point_segment(pt, q[i], q[(i + 1) % 4]))
    return best


def _moved(obj, t):
    v = obj.get("velocity") or [0.0, 0.0]
    m = dict(obj)
    m["position"] = [obj["position"][0] + v[0] * t, obj["position"][1] + v[1] * t]
    return m


def ttc(a_obj, b_obj, horizon=None):
    """First time (s) at which the two rectangles, moved at constant velocity,
    overlap; None if they do not within the horizon, are not approaching, or
    overlap already (then the gap decides)."""
    horizon = INTERACTION_TTC if horizon is None else horizon
    px = b_obj["position"][0] - a_obj["position"][0]
    py = b_obj["position"][1] - a_obj["position"][1]
    va, vb = a_obj.get("velocity") or [0, 0], b_obj.get("velocity") or [0, 0]
    vx, vy = vb[0] - va[0], vb[1] - va[1]
    dist = math.hypot(px, py)
    if dist == 0:
        return None
    if -(px * vx + py * vy) / dist < MIN_CLOSING_SPEED:
        return None
    # Quick filter: circles around the rectangles (radius = half diagonal)
    # must touch within the horizon, else the rectangles cannot either.
    R = math.hypot(*extents(a_obj)) + math.hypot(*extents(b_obj))
    a_ = vx * vx + vy * vy
    b_ = 2 * (px * vx + py * vy)
    c_ = dist * dist - R * R
    if c_ > 0:
        disc = b_ * b_ - 4 * a_ * c_
        if a_ == 0 or disc < 0:
            return None
        t0 = (-b_ - math.sqrt(disc)) / (2 * a_)
        if t0 < 0 or t0 > horizon:
            return None
    else:
        t0 = 0.0
    if _overlap(rectangle(a_obj), rectangle(b_obj)):
        return None
    t = max(t0, TTC_STEP)
    while t <= horizon + 1e-9:
        if _overlap(rectangle(_moved(a_obj, t)), rectangle(_moved(b_obj, t))):
            return round(t, 6)
        t += TTC_STEP
    return None


# ---------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------

def collision_episodes(collisions):
    """Group per-frame contact events into episodes per other actor."""
    episodes = []
    for c in sorted(collisions, key=lambda c: (str(c.get("other_actor_id")), c["carla_frame"])):
        last = episodes[-1] if episodes else None
        if (last and last["other_actor_id"] == c.get("other_actor_id")
                and c["carla_frame"] - last["last_frame"] <= EPISODE_FRAMES):
            last["last_frame"] = c["carla_frame"]
            last["events"] += 1
        else:
            episodes.append({"other_actor_id": c.get("other_actor_id"),
                             "other_actor_type": c.get("other_actor_type"),
                             "first_frame": c["carla_frame"], "last_frame": c["carla_frame"],
                             "step": c.get("step"), "events": 1})
    return sorted(episodes, key=lambda e: e["first_frame"])


def analyse_signals(raw):
    traj = raw["trajectory"]
    first_frame = traj[0]["carla_frame"] if traj else None
    out = {"states": len(traj), "min_gap": None, "min_gap_with": None, "min_gap_step": None,
           "min_ttc": None, "min_ttc_with": None, "min_ttc_step": None,
           "interaction_step": None, "ego_max_speed": 0.0, "near_miss": None,
           "has_other_objects": False, "setup_collision": False, "run_collision": False,
           "collision_episodes": 0, "first_collision_step": None, "first_collision_with": None}

    episodes = collision_episodes(raw.get("collisions", []))
    out["collision_episodes"] = len(episodes)
    for e in episodes:
        setup = e["step"] is None or e["step"] <= 0 or (
            first_frame is not None and e["first_frame"] <= first_frame)
        if setup:
            out["setup_collision"] = True
        elif not out["run_collision"]:
            out["run_collision"] = True
            out["first_collision_step"] = e["step"]
            out["first_collision_with"] = e["other_actor_type"]

    for state in traj:
        objs = state["objects"]
        ego = next((o for o in objs if o["role"] == "ego"), None)
        if ego is None:
            continue
        speed = ego.get("speed") or 0.0
        out["ego_max_speed"] = max(out["ego_max_speed"], speed)
        for o in objs:
            if o is ego:
                continue
            out["has_other_objects"] = True
            # Exact gap only when it can matter: the centre distance minus both
            # half-diagonals is a lower bound of the gap. If that bound is
            # already at or above every threshold and above the smallest gap
            # found so far, the exact gap cannot change any result.
            lower = math.hypot(o["position"][0] - ego["position"][0],
                               o["position"][1] - ego["position"][1]) \
                - math.hypot(*extents(ego)) - math.hypot(*extents(o))
            limit = max(INTERACTION_GAP, GAP_VEHICLE, GAP_PEDESTRIAN)
            if (lower >= limit and out["min_gap"] is not None and lower >= out["min_gap"]):
                g = lower
            else:
                g = gap(ego, o)
            t = ttc(ego, o)
            if out["interaction_step"] is None and (
                    g < INTERACTION_GAP or (t is not None and t < INTERACTION_TTC)):
                out["interaction_step"] = state["step"]
            if o.get("class") not in ROAD_USERS:
                continue
            if out["min_gap"] is None or g < out["min_gap"]:
                out["min_gap"], out["min_gap_with"], out["min_gap_step"] = g, o.get("class"), state["step"]
            if t is not None and (out["min_ttc"] is None or t < out["min_ttc"]):
                out["min_ttc"], out["min_ttc_with"], out["min_ttc_step"] = t, o.get("class"), state["step"]
            if speed >= EGO_MOVING and out["near_miss"] is None:
                limit = GAP_PEDESTRIAN if o.get("class") in VULNERABLE else GAP_VEHICLE
                if g < limit:
                    out["near_miss"] = "gap {:.2f} m < {} m to {} at step {}".format(
                        g, limit, o.get("class"), state["step"])
                elif t is not None and t < TTC_CRIT:
                    out["near_miss"] = "TTC {:.2f} s < {} s to {} at step {}".format(
                        t, TTC_CRIT, o.get("class"), state["step"])
    return out


def label_run(rec, raw_dir):
    status = rec.get("status")
    row = {"template_id": rec["template_id"], "seed": rec["seed"], "status": status,
           "label": None, "reason": "", "time_limit": False, "no_adversary": None}

    if status in ("error", "timeout", "crash", "signal_write_error"):
        tb = rec.get("traceback") or ""
        if ".scenic" in tb:
            row["label"], row["reason"] = "INVALID_TEMPLATE_ERROR", "{}: {}".format(
                rec.get("error_type"), rec.get("error"))
        else:
            row["label"], row["reason"] = "EXCLUDED_INFRASTRUCTURE", status
        return row
    if status == "generation_rejected":
        row["label"] = "INVALID_GENERATION"
        return row
    if status == "generation_error":
        row["label"], row["reason"] = "INVALID_TEMPLATE_ERROR", str(rec.get("error"))
        return row
    if status == "spawn_failed":
        row["label"], row["reason"] = "INVALID_SPAWN", str(rec.get("error"))
        return row
    if status == "simulation_rejected":
        reason = rec.get("rejection_reason") or ""
        row["reason"] = reason
        m = re.search(r"time step (\d+)", reason)
        started = m is not None and int(m.group(1)) > 0
        prefix = "INCONSISTENT" if started else "INVALID"
        if "does not exist" in reason or "not in a lane" in reason:
            row["label"] = prefix + "_ROAD_MISMATCH"
        else:
            row["label"] = prefix + "_REQUIREMENT"
        return row

    # completed
    row["time_limit"] = "timeLimit" in str(rec.get("termination_type"))
    path = raw_dir / "template_{:03d}_seed_{:06d}.json".format(rec["template_id"], rec["seed"])
    if not path.is_file():
        row["label"], row["reason"] = "EXCLUDED_NO_SIGNALS", str(path)
        return row
    with path.open(encoding="utf-8") as f:
        raw = json.load(f)
    s = analyse_signals(raw)
    row.update({k: s[k] for k in ("states", "ego_max_speed", "min_gap", "min_gap_with",
                                  "min_gap_step", "min_ttc", "min_ttc_with", "min_ttc_step",
                                  "interaction_step", "collision_episodes",
                                  "first_collision_step", "first_collision_with")})
    row["no_adversary"] = not s["has_other_objects"]

    if s["states"] <= 1:
        row["label"] = "INCONSISTENT_NO_EXECUTION"
    elif s["setup_collision"]:
        row["label"] = "INVALID_SETUP_COLLISION"
    elif s["run_collision"]:
        row["label"] = "VALID_FAILURE_COLLISION"
        row["reason"] = "first collision with {} at step {}".format(
            s["first_collision_with"], s["first_collision_step"])
    elif s["has_other_objects"] and s["interaction_step"] is None:
        row["label"] = "INCONSISTENT_NO_INTERACTION"
    elif s["near_miss"]:
        row["label"], row["reason"] = "VALID_FAILURE_NEAR_MISS", s["near_miss"]
    else:
        row["label"] = "VALID_SUCCESS"
    return row


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def fmt(v):
    if isinstance(v, float):
        return round(v, 3)
    return v


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-runs", type=Path, default=Path("run_labels.csv"))
    parser.add_argument("--out-templates", type=Path, default=Path("template_metrics.csv"))
    args = parser.parse_args()

    last = {}
    with args.runs.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                last[(int(r["template_id"]), int(r["seed"]))] = r   # last line is authoritative

    import time as _time
    rows, t0 = [], _time.time()
    for i, k in enumerate(sorted(last), 1):
        rows.append(label_run(last[k], args.raw_dir))
        if i % 250 == 0 or i == len(last):
            print("  labelled {:>5} of {} runs  ({:.0f} s)".format(i, len(last), _time.time() - t0), flush=True)
    for r in rows:
        r["category"] = category(r["label"])
        r["outcome"] = outcome(r["label"])

    fields = ["template_id", "seed", "status", "category", "outcome", "label", "reason", "time_limit", "no_adversary",
              "states", "ego_max_speed", "min_gap", "min_gap_with", "min_gap_step",
              "min_ttc", "min_ttc_with", "min_ttc_step", "interaction_step",
              "collision_episodes", "first_collision_step", "first_collision_with"]
    with args.out_runs.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k)) for k in fields})

    # per-template metrics
    per_t = defaultdict(list)
    for r in rows:
        per_t[r["template_id"]].append(r)
    trows = []
    for t in sorted(per_t):
        rs = [r for r in per_t[t] if not r["label"].startswith("EXCLUDED")]
        n = len(rs)
        valid = [r for r in rs if r["label"] in VALID_LABELS]
        unsafe = [r for r in valid if r["label"] in UNSAFE_LABELS]
        c = Counter(r["label"] for r in per_t[t])
        trows.append({
            "template_id": t, "runs": n, "valid": len(valid),
            "valid_success": c["VALID_SUCCESS"], "valid_collision": c["VALID_FAILURE_COLLISION"],
            "valid_near_miss": c["VALID_FAILURE_NEAR_MISS"],
            "inconsistent": sum(1 for r in rs if r["category"] == "INCONSISTENT"),
            "invalid": sum(1 for r in rs if r["category"] == "INVALID"),
            "excluded": len(per_t[t]) - n,
            "validity_rate": round(len(valid) / n, 3) if n else "",
            "inconsistency_rate": round(sum(1 for r in rs if r["category"] == "INCONSISTENT") / n, 3) if n else "",
            "valid_failure_rate": round(len(unsafe) / len(valid), 3) if valid else "",
            "valid_failure_yield": round(len(unsafe) / n, 3) if n else "",
            "no_adversary": any(r.get("no_adversary") for r in per_t[t]),
            "time_limit_runs": sum(1 for r in per_t[t] if r["time_limit"]),
            "labels": "; ".join("{} {}".format(k, v) for k, v in c.most_common())})
    with args.out_templates.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(trows[0]))
        w.writeheader()
        w.writerows(trows)

    # printout
    line = "=" * 78
    print(line)
    print("LABELLING v1   runs: {}   templates: {}".format(len(rows), len(per_t)))
    print(line)
    c = Counter(r["label"] for r in rows)
    cc = Counter(r["category"] for r in rows)
    groups = [("VALID", ["VALID_SUCCESS", "VALID_FAILURE_COLLISION", "VALID_FAILURE_NEAR_MISS"]),
              ("INCONSISTENT", ["INCONSISTENT_ROAD_MISMATCH", "INCONSISTENT_REQUIREMENT",
                                "INCONSISTENT_NO_EXECUTION", "INCONSISTENT_NO_INTERACTION"]),
              ("INVALID", ["INVALID_GENERATION", "INVALID_SPAWN", "INVALID_TEMPLATE_ERROR",
                           "INVALID_ROAD_MISMATCH", "INVALID_REQUIREMENT",
                           "INVALID_SETUP_COLLISION"]),
              ("EXCLUDED", ["EXCLUDED_INFRASTRUCTURE", "EXCLUDED_NO_SIGNALS"])]
    for cat, labels in groups:
        if cc[cat]:
            print("  {:<13} {:>5}".format(cat, cc[cat]))
            for k in labels:
                if c[k]:
                    print("      {:<29} {:>5}".format(k, c[k]))
    counted = [r for r in rows if not r["label"].startswith("EXCLUDED")]
    valid = [r for r in counted if r["label"] in VALID_LABELS]
    unsafe = [r for r in valid if r["label"] in UNSAFE_LABELS]
    adv = [r for r in valid if not r.get("no_adversary")]
    incons = [r for r in counted if r["category"] == "INCONSISTENT"]
    print("\n  validity rate        {:.3f}  ({} valid of {} counted)".format(
        len(valid) / max(1, len(counted)), len(valid), len(counted)))
    print("  inconsistency rate   {:.3f}  ({} inconsistent of {} counted)".format(
        len(incons) / max(1, len(counted)), len(incons), len(counted)))
    print("  valid failure rate   {:.3f}  ({} unsafe of {} valid)".format(
        len(unsafe) / max(1, len(valid)), len(unsafe), len(valid)))
    print("  valid failure yield  {:.3f}  ({} unsafe of {} counted)".format(
        len(unsafe) / max(1, len(counted)), len(unsafe), len(counted)))
    print("  valid runs without any other object (no_adversary): {}".format(len(valid) - len(adv)))
    print("  completed runs ending at the time limit: {}".format(sum(1 for r in rows if r["time_limit"])))
    coll = Counter(str(r.get("first_collision_with")).split(".")[0] for r in rows
                   if r["label"] == "VALID_FAILURE_COLLISION")
    print("  first collision partner (collision failures): " + ", ".join(
        "{} {}".format(k, v) for k, v in coll.most_common()))
    print("\nThresholds: gap ped {} m, gap vehicle {} m, TTC {} s, ego moving >= {} m/s, "
          "interaction < {} m or TTC < {} s".format(GAP_PEDESTRIAN, GAP_VEHICLE, TTC_CRIT,
                                                    EGO_MOVING, INTERACTION_GAP, INTERACTION_TTC))
    print("Written: {}, {}".format(args.out_runs, args.out_templates))


if __name__ == "__main__":
    main()