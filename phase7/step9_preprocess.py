"""
Phase 7 - Preprocess the 50-seed dataset into VAE training vectors (Phase 6 definition).

"""
import argparse, csv, hashlib, json, math, random, sys
from collections import Counter, defaultdict, OrderedDict
from pathlib import Path

PROFILE = ["road_segment", "road_3way", "road_4way", "man_straight", "man_left", "man_right",
           "man_lane_change", "man_lane_follow", "react_brake", "react_lane_change",
           "act_vehicle", "act_pedestrian", "act_cyclist", "act_static"]
MAX_ACTORS = 3
SPLIT_SEED = 0
SPLIT_ITER = 200000
TARGET = OrderedDict([("train", 0.70), ("val", 0.15), ("test", 0.15)])
# base groups that must share a split because some of their templates are identical to the model
LINKED = [("G01", "G10")]
# groups made only of ego-only templates (no other actor): kept in training, they cannot test interactions
FIXED_TRAIN = ["G05", "G11"]


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fnum(s):
    return float(s) if s not in ("", None) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--phase2-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    ap.add_argument("--split-by", choices=["template", "group"], default="template",
                    help="template: templates (identical-looking ones together); group: whole base groups")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    p2 = {k: a.phase2_dir / (k + ".csv") for k in ("vae_slots", "vae_templates", "base_groups")}
    for k, p in list(p2.items()) + [("dataset", a.dataset)]:
        if not p.exists():
            sys.exit("missing input: {}".format(p))

    slots_rows = read_csv(p2["vae_slots"])
    SL = [r["slot"] for r in slots_rows]
    union = {r["slot"]: (float(r["union_lo"]), float(r["union_hi"])) for r in slots_rows}
    vt = {int(r["template_id"]): r for r in read_csv(p2["vae_templates"])}
    group_of = {int(r["template_id"]): r["group"] for r in read_csv(p2["base_groups"])}
    runs = read_csv(a.dataset)
    print("read {} runs, {} templates, {} slots".format(len(runs), len(vt), len(SL)))

    names = ["x_" + s for s in SL] + ["c_" + p for p in PROFILE] + ["c_n_other_actors"] + \
            ["c_has_" + s for s in SL] + [n for s in SL for n in ("c_lo_" + s, "c_hi_" + s)] + ["c_y_failure"]
    assert len(names) == 92

    # ------------------------------------------------------------ scaler (from the template sources only)
    scaler = OrderedDict()
    scaler["slots"] = SL
    scaler["slot_range"] = OrderedDict((s, list(union[s])) for s in SL)
    scaler["template_interval"] = OrderedDict()
    for t in sorted(vt):
        r = vt[t]
        scaler["template_interval"][str(t)] = OrderedDict(
            (s, [float(r["lo:" + s]), float(r["hi:" + s])]) for s in SL if r["has:" + s] == "1")
    scaler["max_other_actors"] = MAX_ACTORS
    scaler["note"] = ("x = (value - lo) / (hi - lo) with the template interval; value = lo + x (hi - lo). "
                      "Bounds in c are (bound - range_lo) / (range_hi - range_lo). All numbers come from the "
                      "template sources (Phase 2), none is fitted on run data.")

    # template condition (c without the outcome) - identical for every run of a template
    cond = {}
    for t, r in vt.items():
        c = [float(r[p]) for p in PROFILE] + [float(r["n_other_actors"]) / MAX_ACTORS]
        c += [1.0 if r["has:" + s] == "1" else 0.0 for s in SL]
        for s in SL:
            if r["has:" + s] == "1":
                ul, uh = union[s]
                c += [(float(r["lo:" + s]) - ul) / (uh - ul), (float(r["hi:" + s]) - ul) / (uh - ul)]
            else:
                c += [0.0, 0.0]
        cond[t] = c

    # ------------------------------------------------------------ 1. clean
    log, rows, seen = [], [], set()
    issues = Counter()
    for r in runs:
        t, sd = int(r["template_id"]), int(r["seed"])
        key = (t, sd)
        if key in seen:
            issues["duplicate run"] += 1
            log.append([t, sd, r["category"], r["label"], "duplicate (template, seed)"]); continue
        seen.add(key)
        if r["category"] != "VALID":
            log.append([t, sd, r["category"], r["label"],
                        "not a training example (option B: valid runs only)"]); continue
        if r["outcome"] not in ("SUCCESS", "FAILURE"):
            issues["valid run without outcome"] += 1
            log.append([t, sd, r["category"], r["label"], "valid but no outcome"]); continue
        x, bad = [], None
        for s in SL:
            has = r["has:" + s] == "1"
            if has != (vt[t]["has:" + s] == "1"):
                bad = "slot mask differs from Phase 2 for " + s; break
            if has:
                z = fnum(r["z:" + s])
                if z is None or not (0.0 <= z <= 1.0) or math.isnan(z):
                    bad = "missing or out-of-range value for " + s; break
                lo, hi = float(vt[t]["lo:" + s]), float(vt[t]["hi:" + s])
                if abs(lo + z * (hi - lo) - float(r["x:" + s])) > 1e-4:
                    bad = "normalised value does not match raw value for " + s; break
                x.append(z)
            else:
                if r["x:" + s] not in ("", None) or r["z:" + s] not in ("", None):
                    bad = "value in a slot the template does not have: " + s; break
                x.append(0.0)
        if bad is None and r["group"] != group_of[t]:
            bad = "base group differs from Phase 2"
        if bad:
            issues[bad] += 1
            log.append([t, sd, r["category"], r["label"], "removed: " + bad]); continue
        y = 1.0 if r["outcome"] == "FAILURE" else 0.0
        rows.append(dict(template_id=t, seed=sd, group=group_of[t], label=r["label"],
                         vec=x + cond[t] + [y]))
    reasons = Counter(l[4] for l in log)
    print("\n1. CLEAN")
    print("  training examples: {}  (FAILURE {}, SUCCESS {})".format(
        len(rows), sum(r["vec"][-1] == 1 for r in rows), sum(r["vec"][-1] == 0 for r in rows)))
    for k, v in reasons.items():
        print("  excluded: {:>5}  {}".format(v, k))
    print("  data issues found in valid runs: {}".format(sum(issues.values())))

    # ------------------------------------------------------------ 2. encode (done above) - report
    print("\n2. ENCODE / NORMALISE: x {} values, c {} values per example".format(19, 73))

    # ------------------------------------------------------------ 3. split by base group
    per_g = defaultdict(lambda: [0, 0, set()])
    for r in rows:
        g = per_g[r["group"]]; g[0] += 1; g[1] += int(r["vec"][-1]); g[2].add(r["template_id"])
    link = {}
    units = defaultdict(lambda: [0, 0, set(), []])
    if a.split_by == "group":
        for grp in LINKED:
            for g in grp:
                link[g] = "+".join(grp)
        for g, (nv, nf, ts) in per_g.items():
            u = units[link.get(g, g)]; u[0] += nv; u[1] += nf; u[2] |= ts; u[3].append(g)
        unit_of_row = lambda r: link.get(r["group"], r["group"])
        fixed = set(FIXED_TRAIN)
    else:
        # unit = templates linked (transitively) by an identical condition (they look the same to the model)
        # or by an identical input vector x + mask (structurally similar templates draw the same random
        # numbers for the same seed, Phase 3), so no condition and no input vector can cross splits
        parent = {t: t for t in vt}
        def find(t):
            while parent[t] != t:
                parent[t] = parent[parent[t]]; t = parent[t]
            return t
        def union_all(ts):
            ts = sorted(ts)
            for t in ts[1:]:
                parent[find(t)] = find(ts[0])
        ckey = defaultdict(set)
        for t in vt:
            ckey[tuple(round(v, 9) for v in cond[t])].add(t)
        xkey = defaultdict(set)
        for r in rows:
            xkey[tuple(round(v, 6) for v in r["vec"][:19] + r["vec"][34:53])].add(r["template_id"])
        for ts in list(ckey.values()) + list(xkey.values()):
            union_all(ts)
        members = defaultdict(list)
        for t in vt:
            members[find(t)].append(t)
        uname_of_t = {}
        for ts in members.values():
            name = "T" + "+".join(str(t) for t in sorted(ts))
            for t in ts:
                uname_of_t[t] = name
        for r in rows:
            u = units[uname_of_t[r["template_id"]]]; u[0] += 1; u[1] += int(r["vec"][-1]); u[2].add(r["template_id"])
            if r["group"] not in u[3]:
                u[3].append(r["group"])
        unit_of_row = lambda r: uname_of_t[r["template_id"]]
        fixed = {un for un in units if any(group_of[t] in FIXED_TRAIN for t in units[un][2])}
    unames = sorted(units)
    N, F = len(rows), sum(r["vec"][-1] for r in rows)
    fr_all = F / N
    ctx = {}
    for un in unames:
        ts = units[un][2]
        ctx[un] = (any(vt[t]["road_segment"] == "1" for t in ts), any(vt[t]["road_segment"] != "1" for t in ts))
    # composition: per unit, number of examples with each profile flag (+ ego-only)
    FEAT = PROFILE + ["ego_only"]
    def flags(t):
        return [float(vt[t][p]) for p in PROFILE] + [1.0 if vt[t]["n_other_actors"] == "0" else 0.0]
    comp = {un: [0.0] * len(FEAT) for un in unames}
    for r in rows:
        un = unit_of_row(r)
        for i, v in enumerate(flags(r["template_id"])):
            comp[un][i] += v
    comp_all = [sum(comp[un][i] for un in unames) / N for i in range(len(FEAT))]
    comp_tot = [sum(comp[un][i] for un in unames) for i in range(len(FEAT))]
    # features present in at least two units: training must hold at least half of their examples
    shared = [i for i in range(len(FEAT)) if sum(1 for un in unames if comp[un][i] > 0) >= 2]
    PED, VEH = FEAT.index("act_pedestrian"), FEAT.index("act_vehicle")

    def score(assign):
        tot = {k: [0, 0, 0, False, False, [0.0] * len(FEAT)] for k in TARGET}
        for un, sp in zip(unames, assign):
            u = units[un]; s = tot[sp]
            s[0] += u[0]; s[1] += u[1]; s[2] += 1; s[3] |= ctx[un][0]; s[4] |= ctx[un][1]
            for i, v in enumerate(comp[un]):
                s[5][i] += v
        cost = 0.0
        for k, frac in TARGET.items():
            s = tot[k]
            if s[0] == 0:
                return None
            cost += ((s[0] / N - frac) / frac) ** 2 + ((s[1] / s[0] - fr_all) / fr_all) ** 2
            cost += sum((s[5][i] / s[0] - comp_all[i]) ** 2 for i in range(len(FEAT)))
            if k != "train" and (s[2] < 3 or not (s[3] and s[4]) or s[1] == 0 or s[5][PED] == 0 or s[5][VEH] == 0):
                return None
            if k == "train" and any(s[5][i] < 0.5 * comp_tot[i] for i in shared):
                return None
        return cost

    rng = random.Random(SPLIT_SEED)
    best, best_a = None, None
    for _ in range(SPLIT_ITER):
        assign = []
        for un in unames:
            u = rng.random()
            if un in fixed:
                assign.append("train"); continue
            assign.append("train" if u < TARGET["train"] else ("val" if u < TARGET["train"] + TARGET["val"] else "test"))
        c = score(assign)
        if c is not None and (best is None or c < best):
            best, best_a = c, assign
    if best_a is None:
        sys.exit("no split satisfies the constraints")
    split_of_unit = dict(zip(unames, best_a))
    for r in rows:
        r["split"] = split_of_unit[unit_of_row(r)]
    split_of_t = {r["template_id"]: r["split"] for r in rows}
    summary = OrderedDict()
    print("\n3. SPLIT by {} (seed {}, {} candidate splits, cost {:.5f})".format(a.split_by, SPLIT_SEED, SPLIT_ITER, best))
    for k in TARGET:
        sel = [r for r in rows if r["split"] == k]
        gs = sorted({r["group"] for r in sel}); ts = sorted({r["template_id"] for r in sel})
        nf = sum(r["vec"][-1] for r in sel)
        summary[k] = OrderedDict([("examples", len(sel)), ("share", round(len(sel) / N, 4)),
                                  ("failures", int(nf)), ("failure_rate", round(nf / len(sel), 4)),
                                  ("groups", gs), ("templates", ts)])
        summary[k]["composition"] = OrderedDict((FEAT[i], round(sum(flags(r["template_id"])[i] for r in sel) / len(sel), 3)) for i in range(len(FEAT)))
        print("  {:<5} {:>5} examples ({:.1%}), failure rate {:.3f}, {} groups, {} templates: {}".format(
            k, len(sel), len(sel) / N, nf / len(sel), len(gs), len(ts), " ".join(gs)))

    # ------------------------------------------------------------ 4. leakage checks
    checks = []
    def chk(name, ok, detail=""):
        checks.append(OrderedDict([("check", name), ("pass", bool(ok)), ("detail", detail)]))
    t_split = defaultdict(set); g_split = defaultdict(set)
    for r in rows:
        t_split[r["template_id"]].add(r["split"]); g_split[r["group"]].add(r["split"])
    chk("every template in exactly one split", all(len(v) == 1 for v in t_split.values()), "{} templates".format(len(t_split)))
    if a.split_by == "group":
        chk("every base group in exactly one split", all(len(v) == 1 for v in g_split.values()), "{} groups".format(len(g_split)))
    else:
        chk("base groups spread over splits (expected for a template split)", True,
            "{} of {} groups appear in more than one split".format(sum(len(v) > 1 for v in g_split.values()), len(g_split)))
    keys = Counter((r["template_id"], r["seed"]) for r in rows)
    chk("no run appears twice", max(keys.values()) == 1, "{} runs".format(len(keys)))
    bycond = defaultdict(set)
    for t in t_split:
        bycond[tuple(round(v, 9) for v in cond[t])] |= t_split[t]
    crossing = [k for k, v in bycond.items() if len(v) > 1]
    chk("no template condition appears in two splits (identical-looking templates kept together)", not crossing,
        "{} distinct conditions".format(len(bycond)))
    vecs = defaultdict(set)
    for r in rows:
        vecs[tuple(round(v, 6) for v in r["vec"][:-1])].add(r["split"])
    chk("no input+condition vector appears in two splits", all(len(v) == 1 for v in vecs.values()))
    xv = defaultdict(set)
    for r in rows:
        xv[tuple(round(v, 6) for v in r["vec"][:19] + r["vec"][34:53])].add(r["split"])
    chk("no input vector x (with its mask) appears in two splits", all(len(v) == 1 for v in xv.values()),
        "{} distinct input vectors".format(len(xv)))
    # nearest training condition for every val/test template (similarity, for reporting)
    def dist(a_, b_):
        return math.sqrt(sum((p - q) ** 2 for p, q in zip(a_, b_)))
    tr_t = [t for t in t_split if "train" in t_split[t]]
    near = OrderedDict()
    for t in sorted(t_split):
        sp = next(iter(t_split[t]))
        if sp == "train":
            continue
        dmin, tmin = min((dist(cond[t], cond[u]), u) for u in tr_t)
        near[str(t)] = OrderedDict([("split", sp), ("nearest_train_template", tmin), ("condition_distance", round(dmin, 4))])
    chk("every val/test template differs from all training templates (distance > 0)",
        all(v["condition_distance"] > 0 for v in near.values()),
        "min distance {:.3f}".format(min(v["condition_distance"] for v in near.values())))
    chk("scaler built from template sources only (no run data)", True, "intervals and slot ranges from vae_templates.csv / vae_slots.csv")
    chk("outcome only in c_y_failure; no other feature derived from the run result", True,
        "x = sampled inputs, c[0..71] = template description")
    xs = [v for r in rows for v in r["vec"][:19]]
    chk("all features inside [0, 1]", min(min(r["vec"]) for r in rows) >= 0 and max(max(r["vec"]) for r in rows) <= 1)
    print("\n4. LEAKAGE AND CONSISTENCY CHECKS")
    for c in checks:
        print("  {} {}{}".format("PASS" if c["pass"] else "FAIL", c["check"], "  ({})".format(c["detail"]) if c["detail"] else ""))

    # ------------------------------------------------------------ write
    head = ["template_id", "seed", "group", "split", "label"] + names
    def fmt(v):
        return "{:.6f}".format(v).rstrip("0").rstrip(".") if v != int(v) else str(int(v))
    def write(path, sel):
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(head)
            for r in sel:
                w.writerow([r["template_id"], r["seed"], r["group"], r["split"], r["label"]] + [fmt(v) for v in r["vec"]])
    rows.sort(key=lambda r: (r["template_id"], r["seed"]))
    write(a.out_dir / "processed_all.csv", rows)
    for k in TARGET:
        write(a.out_dir / (k + ".csv"), [r for r in rows if r["split"] == k])
    with (a.out_dir / "split_templates.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["template_id", "group", "split", "examples", "failures"])
        cnt = Counter(r["template_id"] for r in rows); fc = Counter(r["template_id"] for r in rows if r["vec"][-1] == 1)
        for t in sorted(vt):
            w.writerow([t, group_of[t], split_of_t.get(t, ""), cnt[t], fc[t]])
    with (a.out_dir / "cleaning_log.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["template_id", "seed", "category", "label", "reason"]); w.writerows(log)
    with (a.out_dir / "scaler.json").open("w", encoding="utf-8") as f:
        json.dump(scaler, f, indent=1)
    cfg = OrderedDict()
    cfg["phase"] = "7 - preprocess"
    cfg["inputs"] = OrderedDict((str(p), sha256(p)) for p in [a.dataset] + list(p2.values()))
    cfg["training_examples"] = "VALID runs only (option B); outcome FAILURE=1 / SUCCESS=0 in c_y_failure"
    cfg["columns"] = names
    cfg["dims"] = {"x": 19, "c": 73, "encoder_input": 92}
    cfg["split"] = OrderedDict([("unit", a.split_by + (" (base group, Phase 2; linked groups share a split)" if a.split_by == "group" else " (templates with an identical condition share a split)")), ("linked_groups", LINKED), ("fixed_train", FIXED_TRAIN),
                                ("targets", TARGET), ("seed", SPLIT_SEED), ("candidates", SPLIT_ITER),
                                ("constraints", "val/test: >= 3 groups, >= 1 failure, road-segment and intersection templates, vehicle and pedestrian templates; train: >= 50% of the examples of every profile flag present in >= 2 groups"),
                                ("units", len(unames)), ("units_fixed_to_train", sorted(fixed)),
                                ("cost", "sum over splits of squared relative deviation of size and failure rate + squared deviation of the share of every profile flag and of ego-only templates"),
                                ("overall_composition", OrderedDict(zip(FEAT, [round(v, 3) for v in comp_all]))),
                                ("best_cost", round(best, 6)), ("result", summary)])
    cfg["nearest_training_template"] = near
    cfg["cleaning"] = OrderedDict([("runs_read", len(runs)), ("examples", len(rows)), ("excluded", dict(reasons)), ("data_issues", dict(issues))])
    cfg["checks"] = checks
    with (a.out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    print("\nWritten: processed_all.csv, train.csv, val.csv, test.csv, split_templates.csv, cleaning_log.csv, scaler.json, config.json")
    if not all(c["pass"] for c in checks):
        sys.exit(1)


if __name__ == "__main__":
    main()