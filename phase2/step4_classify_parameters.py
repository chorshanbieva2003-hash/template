"""
Step 4 - Classification.

"""

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

IN_PARAMS = Path("parameters.csv")
IN_INLINE_DISTS = Path("inline_distributions.csv")
IN_LITERALS = Path("inline_literals.csv")
OUT = Path("feature_types.csv")

CHECK_IDS = [64, 33, 5, 73, 88]

CONTINUOUS_DISTS = {"VerifaiRange", "Range", "Normal", "TruncatedNormal",
                    "OrientedPoint in", "OrientedPoint on", "Point in", "Point on"}
DISCRETE_DISTS = {"Uniform", "Discrete", "Options", "VerifaiOptions",
                  "DiscreteRange", "VerifaiDiscreteRange"}
RANGE_DISTS = {"VerifaiRange", "Range", "DiscreteRange", "VerifaiDiscreteRange"}
DIRECT_USE = ("used_in_behavior", "used_in_actor", "used_in_require", "used_in_terminate")
DEF_USE = ("used_in_geometry", "used_in_constant", "used_in_param")

FIELDS = ["source", "template_id", "part", "name", "kind", "raw",
          "value_type", "support", "sampling", "exposed_as_param", "used",
          "eff_lo", "eff_hi", "value", "items", "depends_on", "reason"]


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def split(text):
    return [t for t in (text or "").split("|") if t]


def dist_names(text):
    return [t for t in (text or "").split("+") if t]


def is_number(text):
    try:
        float(text)
        return True
    except (TypeError, ValueError):
        return False


def rhs(raw):
    return re.sub(r"^(param\s+)?\w+\s*=\s*", "", raw)


# ---------------------------------------------------------------------
# value_type and own support (before dependencies are resolved)
# ---------------------------------------------------------------------

def value_type_of(r):
    part, kind, dists, right = r["part"], r["kind"], dist_names(r["dist"]), rhs(r["raw"])
    if part == "map/model":
        return "categorical", "map/model setting"
    if part in ("param", "constant"):
        if kind == "fixed" and not is_number(r["value"]):
            return "categorical", "fixed string"
        return "numeric", "param/constant with a numeric value"
    # geometry
    if re.search(r"\b(OrientedPoint|Point)\b", right) or ".centerline[" in right:
        return "spatial", "point or pose in the road network"
    if RANGE_DISTS & set(dists):
        return "numeric", "numeric range inside a spatial statement"
    return "categorical", "road element (intersection, lane, maneuver, route)"


def own_support(r, value_type):
    dists = dist_names(r["dist"])
    if not dists:
        return None
    if any(d in CONTINUOUS_DISTS for d in dists):
        return "continuous"
    if value_type == "numeric" and r["items"] and all(is_number(x) for x in split(r["items"])):
        return "discrete"
    return "discrete"


# ---------------------------------------------------------------------
# Main classification
# ---------------------------------------------------------------------

def classify(params, inline_dists, literals):
    rows = []
    for r in params:
        vt, vt_reason = value_type_of(r)
        rows.append({
            "source": "parameters", "template_id": int(r["template_id"]),
            "part": r["part"], "name": r["name"], "kind": r["kind"], "raw": r["raw"],
            "value_type": vt, "own_support": own_support(r, vt),
            "own_random": int(r["n_dist"] or 0) > 0,
            "deps": split(r["depends_on"]), "list_role": r.get("list_role", ""),
            "is_param": r["is_param"] == "True",
            "direct_use": sum(int(r[c] or 0) for c in DIRECT_USE),
            "def_use": sum(int(r[c] or 0) for c in DEF_USE),
            "eff_lo": r["eff_lo"], "eff_hi": r["eff_hi"], "value": r["value"],
            "items": r["items"], "depends_on": r["depends_on"], "vt_reason": vt_reason})

    by_key = {(r["template_id"], r["name"]): r for r in rows}

    # --- randomness and support through dependencies (fixed point) ---
    unresolved = []
    for r in rows:
        for dep in r["deps"]:
            if (r["template_id"], dep) not in by_key:
                unresolved.append((r["template_id"], r["name"], dep))
    for r in rows:
        r["random"] = r["own_random"]
        r["support_dep"] = r["own_support"]
    changed = True
    while changed:
        changed = False
        for r in rows:
            dep_rows = [by_key[(r["template_id"], d)] for d in r["deps"]
                        if (r["template_id"], d) in by_key]
            rand = r["own_random"] or any(d["random"] for d in dep_rows)
            sup = r["own_support"]
            if sup is None and any(d["random"] for d in dep_rows):
                sup = "continuous" if any(d["support_dep"] == "continuous"
                                          for d in dep_rows if d["random"]) else "discrete"
            if rand != r["random"] or sup != r["support_dep"]:
                r["random"], r["support_dep"] = rand, sup
                changed = True

    # --- sampling label and support ---
    for r in rows:
        dep_random = any(by_key[(r["template_id"], d)]["random"] for d in r["deps"]
                         if (r["template_id"], d) in by_key)
        if r["list_role"] == "range":
            r["sampling"], r["support"] = "implicit (require)", "continuous"
            r["reason"] = ("fixed range list; row stands for the placement distance "
                           "it bounds (sampled by Scenic, checked by require)")
        elif r["own_random"] and dep_random:
            r["sampling"], r["support"] = "sampled (dependent)", r["own_support"]
            r["reason"] = "own distribution + depends on a random value"
        elif r["own_random"]:
            r["sampling"], r["support"] = "sampled", r["own_support"]
            r["reason"] = "own distribution ({})".format(r["kind"])
        elif dep_random:
            r["sampling"], r["support"] = "derived", r["support_dep"]
            r["reason"] = "computed from a random value"
        else:
            r["sampling"], r["support"] = "fixed", "single value"
            r["reason"] = "no distribution, no random dependency"
            if r["list_role"] in ("value pair", "unused"):
                r["reason"] = "two fixed numbers ({})".format(r["list_role"])
        # A road element is one of a finite set, whatever it is computed from.
        if r["value_type"] == "categorical" and r["sampling"] != "fixed":
            r["support"] = "discrete"
        r["reason"] = r["vt_reason"] + "; " + r["reason"]

    # --- used: transitive over dependencies ---
    for r in rows:
        r["used"] = r["part"] == "map/model" or r["direct_use"] > 0
    changed = True
    while changed:
        changed = False
        for r in rows:
            if not r["used"]:
                continue
            for d in r["deps"]:
                dep = by_key.get((r["template_id"], d))
                if dep is not None and not dep["used"]:
                    dep["used"] = True
                    changed = True

    # --- consistency: Step 3 def_use counts vs reverse dependencies ---
    referenced_by = defaultdict(int)
    for r in rows:
        for d in set(r["deps"]):
            referenced_by[(r["template_id"], d)] += 1
    use_mismatch = [(r["template_id"], r["name"]) for r in rows
                    if (r["def_use"] > 0) != (referenced_by[(r["template_id"], r["name"])] > 0)]

    out = []
    for r in rows:
        out.append({
            "source": r["source"], "template_id": r["template_id"], "part": r["part"],
            "name": r["name"], "kind": r["kind"], "raw": r["raw"],
            "value_type": r["value_type"], "support": r["support"],
            "sampling": r["sampling"],
            "exposed_as_param": r["is_param"] and r["part"] != "map/model",
            "used": r["used"], "eff_lo": r["eff_lo"], "eff_hi": r["eff_hi"],
            "value": r["value"], "items": r["items"], "depends_on": r["depends_on"],
            "reason": r["reason"]})

    for r in inline_dists:
        cont = r["dist"] in CONTINUOUS_DISTS
        lo, hi = r["lo"], r["hi"]
        if is_number(lo) and is_number(hi):
            lo, hi = sorted([float(lo), float(hi)])
        out.append({
            "source": "inline_distribution", "template_id": int(r["template_id"]),
            "part": r["part"], "name": "{}:{}".format(r["statement"], r["dist"]),
            "kind": r["dist"], "raw": r["context"], "value_type": "numeric",
            "support": "continuous" if cont else "discrete", "sampling": "sampled",
            "exposed_as_param": False, "used": True, "eff_lo": lo, "eff_hi": hi,
            "value": "", "items": "", "depends_on": r["depends_on"],
            "reason": "distribution written inside a {} statement".format(r["part"])})

    for r in literals:
        out.append({
            "source": "inline_literal", "template_id": int(r["template_id"]),
            "part": r["part"], "name": "{}:{}".format(r["statement"], r["value"]),
            "kind": "fixed", "raw": r["context"], "value_type": "numeric",
            "support": "single value", "sampling": "fixed",
            "exposed_as_param": False, "used": True, "eff_lo": "", "eff_hi": "",
            "value": r["value"], "items": "", "depends_on": "",
            "reason": "number written directly in a {} statement".format(r["part"])})

    return out, unresolved, use_mismatch


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    for p in (IN_PARAMS, IN_INLINE_DISTS, IN_LITERALS):
        if not p.exists():
            raise SystemExit("Missing Step 3 output: {} (run from the phase2 folder)".format(p))
    params = read_csv(IN_PARAMS)
    inline_dists = read_csv(IN_INLINE_DISTS)
    literals = read_csv(IN_LITERALS)

    rows, unresolved, use_mismatch = classify(params, inline_dists, literals)

    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    line = "=" * 78
    print(line)
    print("STEP 4 - CLASSIFICATION")
    print(line)
    print("Rows classified: {}  ({})".format(len(rows), ", ".join(
        "{} {}".format(s, n) for s, n in Counter(r["source"] for r in rows).items())))

    # Main cross-table
    print("\nVALUE TYPE x SAMPLING (all sources)")
    samplings = ["sampled", "sampled (dependent)", "implicit (require)", "derived", "fixed"]
    print("{:<12}".format("") + "".join("{:>12}".format(s.split(" ")[0] + ("*" if "(" in s else "")) for s in samplings) + "{:>8}".format("total"))
    for vt in ("numeric", "categorical", "spatial"):
        cells = [sum(1 for r in rows if r["value_type"] == vt and r["sampling"] == s) for s in samplings]
        print("{:<12}".format(vt) + "".join("{:>12}".format(c) for c in cells) + "{:>8}".format(sum(cells)))
    print("  (sampled* = sampled (dependent), implicit* = implicit (require))")

    print("\nSUPPORT BY VALUE TYPE")
    for vt in ("numeric", "categorical", "spatial"):
        c = Counter(r["support"] for r in rows if r["value_type"] == vt)
        print("  {:<12} {}".format(vt, ", ".join("{} {}".format(k, n) for k, n in c.most_common())))

    # Groups that matter for the VAE
    num = [r for r in rows if r["value_type"] == "numeric"]
    random_num = [r for r in num if r["sampling"] != "fixed"]
    print("\nNUMERIC VALUES THAT VARY ({}), BY STATUS".format(len(random_num)))
    groups = Counter()
    for r in random_num:
        key = ("used" if r["used"] else "UNUSED",
               "param" if r["exposed_as_param"] else "not a param", r["sampling"])
        groups[key] += 1
    for (u, e, s), n in sorted(groups.items()):
        print("  {:<7} {:<12} {:<20} {:>4}".format(u, e, s, n))

    print("\nSAMPLED NUMERIC VALUES THAT ARE NOT A param (cannot be set via params=)")
    for r in random_num:
        if not r["exposed_as_param"] and r["sampling"] in ("sampled", "sampled (dependent)"):
            print("  template {:>3} {:<10} {}".format(r["template_id"], r["part"], r["raw"][:62]))

    unused = [r for r in rows if not r["used"] and r["sampling"] != "fixed"]
    print("\nVARYING VALUES WITH NO TRANSITIVE DOWNSTREAM USE: {}".format(len(unused)))
    print("  " + ", ".join("{} ({})".format(n, c) for n, c in Counter(
        "{}:{}".format(r["value_type"][:4], r["name"]) for r in unused).most_common()))

    per_t = Counter(r["template_id"] for r in random_num if r["used"])
    counts = [per_t.get(t, 0) for t in sorted({r["template_id"] for r in rows})]
    print("\nUSED VARYING NUMERIC VALUES PER TEMPLATE: min {}, max {}, mean {:.2f}".format(
        min(counts), max(counts), sum(counts) / len(counts)))

    # Automated checks
    print("\n" + line)
    print("CHECKS")
    print(line)
    checks = []

    def check(ok, text):
        checks.append(ok)
        print("{} {}".format("PASS" if ok else "FAIL", text))

    check(all(r["value_type"] and r["support"] and r["sampling"] for r in rows),
          "every row has value_type, support and sampling")
    check(not unresolved, "every dependency resolves to a value in the same template "
          "({} unresolved)".format(len(unresolved)))
    for t, n, d in unresolved[:10]:
        print("     template {} {} -> {}".format(t, n, d))
    check(not use_mismatch, "Step 3 usage counts agree with the dependency graph "
          "({} mismatches)".format(len(use_mismatch)))
    for t, n in use_mismatch[:10]:
        print("     template {} {}".format(t, n))
    check(all(r["support"] == "single value" for r in rows if r["sampling"] == "fixed"),
          "every fixed value has support 'single value'")
    check(all(r["support"] != "single value" for r in rows if r["sampling"] != "fixed"),
          "every varying value has an interval or set as support")
    check(all(r["support"] == "discrete" for r in rows
              if r["value_type"] == "categorical" and r["sampling"] != "fixed"),
          "varying categorical values are discrete")
    check(all(not r["eff_lo"] for r in rows if r["value_type"] != "numeric"),
          "only numeric values carry numeric bounds")
    check(all(r["eff_lo"] != "" for r in rows if r["source"] == "parameters"
              and r["sampling"] in ("sampled", "implicit (require)")
              and r["kind"] in ("VerifaiRange", "Range", "list")),
          "every independent range and range list has bounds")
    check(all(r["exposed_as_param"] == (r["kind"] != "" and r["part"] == "param")
              for r in rows if r["source"] == "parameters"),
          "exposed_as_param is True exactly for param rows")
    print("{}/{} checks passed".format(sum(checks), len(checks)))

    # Hand check
    print("\n" + line)
    print("HAND CHECK: templates {}".format(CHECK_IDS))
    print(line)
    print("  {:>3} {:<9} {:<19} {:<11} {:<12} {:<20} {:<5} {:<5}".format(
        "id", "part", "name", "type", "support", "sampling", "param", "used"))
    for tid in CHECK_IDS:
        for r in rows:
            if r["template_id"] == tid and r["source"] == "parameters" and r["part"] != "map/model":
                print("  {:>3} {:<9} {:<19} {:<11} {:<12} {:<20} {:<5} {:<5}".format(
                    tid, r["part"], r["name"][:19], r["value_type"], r["support"],
                    r["sampling"], "yes" if r["exposed_as_param"] else "-",
                    "yes" if r["used"] else "NO"))
        print()
    print("Written: {}".format(OUT))


if __name__ == "__main__":
    main()