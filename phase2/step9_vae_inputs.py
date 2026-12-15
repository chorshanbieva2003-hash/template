"""
Step 9 - VAE input decision.

"""

import csv
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

IN_TYPES = Path("feature_types.csv")
IN_PARAMS = Path("parameters.csv")
IN_PROFILES = Path("template_profiles.csv")
IN_GROUPS = Path("base_groups.csv")
OUT_ROLES = Path("vae_roles.csv")
OUT_SLOTS = Path("vae_slots.csv")
OUT_TEMPLATES = Path("vae_templates.csv")

RARE_SLOT = 5        # slots present in fewer templates are flagged (Step 6 threshold)
UNITS = (("SPEED", "m/s"), ("BRAKE", "0..1"), ("TIME", "s"), ("DIST", "m"))

ROAD = OrderedDict([("road segment", ["road_segment"]),
                    ("3-way intersection", ["road_3way"]),
                    ("4-way intersection", ["road_4way"]),
                    ("3- or 4-way intersection", ["road_3way", "road_4way"]),
                    ("any intersection", ["road_3way", "road_4way"])])
MANEUVER_FLAGS = OrderedDict([("straight", "man_straight"), ("left turn", "man_left"),
                              ("right turn", "man_right"), ("lane change", "man_lane_change"),
                              ("lane following", "man_lane_follow")])
ACTOR_FLAGS = OrderedDict([("vehicle", "act_vehicle"), ("pedestrian", "act_pedestrian"),
                           ("cyclist", "act_cyclist"), ("static object", "act_static")])
COND_COLS = ["road_segment", "road_3way", "road_4way"] + list(MANEUVER_FLAGS.values()) + \
            ["react_brake", "react_lane_change"] + list(ACTOR_FLAGS.values()) + ["n_other_actors"]


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fmt(v):
    if v is None or v == "":
        return ""
    v = round(float(v), 6)
    return str(int(v)) if v.is_integer() else str(v)


def unit(name):
    for key, u in UNITS:
        if key in name.upper():
            return u
    return ""


def role_of(r):
    vt, s, used, param = r["value_type"], r["sampling"], r["used"] == "True", r["exposed_as_param"] == "True"
    if s == "fixed":
        return "fixed", "no variation"
    if not used:
        return "no downstream use", "varying, but no reference path reaches the simulation (Step 4)"
    if vt == "numeric" and s in ("sampled", "sampled (dependent)") and param:
        return "input", ("own random part (gap) of a dependent param" if s == "sampled (dependent)"
                         else "sampled param, used, settable via params=")
    if vt == "numeric" and s == "derived":
        return "derived", "computed from other values; follows the inputs"
    if vt == "numeric" and s in ("sampled", "sampled (dependent)"):
        return "refactor candidate", "sampled and used, but not a param: params= cannot set it"
    if s == "implicit (require)":
        return "scenic-sampled", "placement distance sampled by Scenic, bounded by require"
    return "scenic-sampled", "{} {} chosen by Scenic (road element / position)".format(s, vt)


def main():
    for p in (IN_TYPES, IN_PARAMS, IN_PROFILES, IN_GROUPS):
        if not p.exists():
            raise SystemExit("Missing {} (run from the phase2 folder)".format(p))
    types = read_csv(IN_TYPES)
    params = {(int(r["template_id"]), r["name"]): r for r in read_csv(IN_PARAMS)}
    profiles = {int(r["template_id"]): r for r in read_csv(IN_PROFILES)}
    groups = {int(r["template_id"]): r["group"] for r in read_csv(IN_GROUPS)}
    templates = sorted(profiles)

    # ---- roles and input bounds ----
    roles, bounds = [], defaultdict(dict)          # bounds[template][slot] = (lo, hi)
    for r in types:
        role, reason = role_of(r)
        tid, slot, lo, hi = int(r["template_id"]), "", None, None
        if role == "input":
            if r["sampling"] == "sampled (dependent)":
                p = params[(tid, r["name"])]
                lo, hi = sorted([num(p["lo"]), num(p["hi"])])
                slot = r["name"] + ".gap"
            else:
                lo, hi = num(r["eff_lo"]), num(r["eff_hi"])
                slot = r["name"]
            bounds[tid][slot] = (lo, hi)
        roles.append({"template_id": tid, "source": r["source"], "part": r["part"], "name": r["name"],
                      "value_type": r["value_type"], "sampling": r["sampling"], "role": role,
                      "slot": slot, "lo": fmt(lo), "hi": fmt(hi), "depends_on": r["depends_on"],
                      "reason": reason, "raw": r["raw"]})
    with OUT_ROLES.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(roles[0]))
        w.writeheader()
        w.writerows(roles)

    # ---- slots ----
    slot_templates = defaultdict(list)
    for tid in bounds:
        for s in bounds[tid]:
            slot_templates[s].append(tid)
    slots = sorted(slot_templates, key=lambda s: (-len(slot_templates[s]), s))
    slot_rows = []
    for s in slots:
        ts = slot_templates[s]
        los = [bounds[t][s][0] for t in ts]
        his = [bounds[t][s][1] for t in ts]
        slot_rows.append({"slot": s, "unit": unit(s), "n_templates": len(ts),
                          "rare": len(ts) < RARE_SLOT, "union_lo": fmt(min(los)), "union_hi": fmt(max(his)),
                          "distinct_intervals": len({(a, b) for a, b in zip(los, his)}),
                          "kind": "gap of a dependent param" if s.endswith(".gap") else "sampled param",
                          "groups": len({groups[t] for t in ts})})
    with OUT_SLOTS.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(slot_rows[0]))
        w.writeheader()
        w.writerows(slot_rows)

    # ---- template conditions ----
    trows = []
    for tid in templates:
        p = profiles[tid]
        cond = dict.fromkeys(COND_COLS, 0)
        for flag in ROAD[p["road_context"]]:
            cond[flag] = 1
        man = p["ego_maneuver"]
        if man == "any":
            man = "straight/left turn/right turn"
        for m in man.split("/"):
            cond[MANEUVER_FLAGS[m]] = 1
        for rct in p["ego_reaction"].split("+"):
            if rct == "brake":
                cond["react_brake"] = 1
            elif rct == "lane change":
                cond["react_lane_change"] = 1
        if p["actor_mix"] != "ego only":
            for a in p["actor_mix"].split("+"):
                cond[ACTOR_FLAGS[a]] = 1
        cond["n_other_actors"] = int(p["n_other_actors"])
        row = OrderedDict([("template_id", tid), ("group", groups[tid])])
        row.update(cond)
        row["n_inputs"] = len(bounds[tid])
        for s in slots:
            row["has:" + s] = int(s in bounds[tid])
        for s in slots:
            lo, hi = bounds[tid].get(s, (None, None))
            row["lo:" + s], row["hi:" + s] = fmt(lo), fmt(hi)
        trows.append(row)
    with OUT_TEMPLATES.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(trows[0]))
        w.writeheader()
        w.writerows(trows)

    # ---- printout ----
    line = "=" * 92
    print(line)
    print("STEP 9 - VAE INPUT DECISION")
    print(line)
    print("ROLES  (all {} values; one role each)".format(len(roles)))
    rc = Counter((r["role"], r["value_type"]) for r in roles)
    order = ["input", "derived", "refactor candidate", "scenic-sampled", "no downstream use", "fixed"]
    for role in order:
        parts = ", ".join("{} {}".format(vt, n) for (ro, vt), n in sorted(rc.items()) if ro == role)
        print("  {:<20} {:>5}   ({})".format(role, sum(n for (ro, _), n in rc.items() if ro == role), parts))

    print("\nINPUT SLOTS  ({} slots; {} input values in {} templates)".format(
        len(slots), sum(len(b) for b in bounds.values()), len(bounds)))
    print("  {:<17} {:>5} {:>7} {:>16} {:>9} {:>7}  {}".format(
        "slot", "unit", "templ.", "union range", "intervals", "groups", "kind"))
    for s in slot_rows:
        print("  {:<17} {:>5} {:>7} {:>16} {:>9} {:>7}  {}{}".format(
            s["slot"], s["unit"], s["n_templates"], "{}..{}".format(s["union_lo"], s["union_hi"]),
            s["distinct_intervals"], s["groups"], s["kind"], "  (rare)" if s["rare"] else ""))
    per_t = Counter(len(bounds[t]) for t in templates)
    print("  inputs per template: " + ", ".join("{} inputs: {} templates".format(k, v)
                                                for k, v in sorted(per_t.items())))

    print("\nREFACTOR CANDIDATES (sampled and used, but params= cannot set them)")
    for r in roles:
        if r["role"] == "refactor candidate":
            print("  t{:<4} {:<22} {}".format(r["template_id"], r["name"][:22], r["raw"][:58]))

    print("\nCONDITION VECTOR  ({} columns + {} slot-mask columns)".format(len(COND_COLS), len(slots)))
    for c in COND_COLS:
        vals = [row[c] for row in trows]
        print("  {:<18} {}".format(c, "set in {} templates".format(sum(1 for v in vals if v))
                                   if c != "n_other_actors" else "values {}".format(dict(sorted(Counter(vals).items())))))
    sig = Counter(tuple(row[c] for c in COND_COLS) + tuple(row["has:" + s] for s in slots) for row in trows)
    print("  distinct condition vectors (incl. mask): {} for {} templates; largest share {}".format(
        len(sig), len(trows), max(sig.values())))
    print("  vectors unique to one template: {} (no explicit ID or group label is used, but these"
          " vectors still single out a template)".format(sum(1 for v in sig.values() if v == 1)))
    print("\nPHASE 3 REQUIREMENTS: sigmoid-bounded decoder for input slots; masked reconstruction loss;")
    print("  explicit absolute values for dependent chains; verify EGO_SPEED override reaches")
    print("  ADV_SPEED in templates " + ", ".join(str(r["template_id"]) for r in roles
                                                   if r["role"] == "derived" and r["part"] == "param"))

    print("\n" + line)
    print("CHECKS")
    print(line)
    checks = []

    def check(ok, text):
        checks.append(ok)
        print("{} {}".format("PASS" if ok else "FAIL", text))

    by = Counter(r["role"] for r in roles)
    check(len(roles) == len(types) and all(r["role"] for r in roles),
          "every value has exactly one role ({})".format(len(roles)))
    inputs = [r for r in roles if r["role"] == "input"]
    t_by = {(int(r["template_id"]), r["name"]): r for r in types}
    check(all(t_by[(r["template_id"], r["name"])]["used"] == "True" and
              t_by[(r["template_id"], r["name"])]["exposed_as_param"] == "True" for r in inputs),
          "every input is used and settable via params=")
    check(not any(r["role"] == "input" for r in roles if t_by[(r["template_id"], r["name"])]["used"] == "False"),
          "no value without downstream use is an input")
    check(all(num(r["lo"]) < num(r["hi"]) for r in inputs), "every input has bounds lo < hi")
    check(all(bounds[t] for t in templates), "every template has at least one input")
    check(all(sum(row[c] for c in ("road_segment", "road_3way", "road_4way")) >= 1 and
              sum(row[c] for c in MANEUVER_FLAGS.values()) >= 1 for row in trows),
          "every template has a road flag and a maneuver flag")
    check(len({(r["template_id"], r["slot"]) for r in inputs}) == len(inputs),
          "no template has the same slot twice")
    check(all(t_by[(r["template_id"], r["name"])]["support"] == "continuous" for r in inputs),
          "every input has continuous support")
    dep_inputs = [r for r in inputs if r["sampling"] == "sampled (dependent)"]
    role_by = {(r["template_id"], r["name"]): r for r in roles}
    check(all(len([d for d in r["depends_on"].split("|") if d]) == 1 and
              (r["template_id"], r["depends_on"]) in t_by for r in dep_inputs),
          "every dependent input has exactly one resolvable dependency ({})".format(len(dep_inputs)))
    check(all(role_by.get((r["template_id"], r["depends_on"]), {}).get("role") == "input" for r in dep_inputs),
          "the base of every gap is itself an input, so absolute values follow from generated values")
    print("     gap chains: " + ", ".join("t{} {}<-{}".format(r["template_id"], r["name"], r["depends_on"])
                                         for r in dep_inputs))
    check(by["input"] + by["derived"] + by["refactor candidate"] + by["no downstream use"] +
          by["scenic-sampled"] + by["fixed"] == len(roles), "roles add up to all values")
    print("{}/{} checks passed".format(sum(checks), len(checks)))
    print("\nWritten: {}, {}, {}".format(OUT_ROLES, OUT_SLOTS, OUT_TEMPLATES))


if __name__ == "__main__":
    main()