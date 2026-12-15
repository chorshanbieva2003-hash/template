"""
Step 6 - Statistics and distributions.

"""

import ast
import csv
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

IN_PARAMS = Path("parameters.csv")
IN_TYPES = Path("feature_types.csv")
OUT_INTERVALS = Path("numeric_intervals.csv")
OUT_VARYING = Path("stats_varying.csv")
OUT_FIXED = Path("stats_fixed.csv")
FIG_DIR = Path("figures")

MIN_TEMPLATES = 5
RANGE_FUNCS = {"VerifaiRange", "Range", "DiscreteRange", "VerifaiDiscreteRange"}
UNITS = {"speed": "m/s", "brake": "0..1", "time": "s", "distance": "m",
         "angle": "deg", "unknown": ""}
OLD_AST = sys.version_info < (3, 8)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def fmt(v, digits=3):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    v = round(float(v), digits)
    return str(int(v)) if v.is_integer() else str(v)


def quantity(name):
    n = name.upper()
    for key, q in (("SPEED", "speed"), ("BRAKE", "brake"), ("TIME", "time"),
                   ("ANGLE", "angle"), ("DIST", "distance"),
                   ("THRESHOLD", "distance"), ("OFFSET", "distance")):
        if key in n:
            return q
    return "distance" if ":" in name else "unknown"   # inline placements


def mean(xs):
    return sum(xs) / len(xs)


def sd(xs):
    if len(xs) < 2:
        return None
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


# ---------------------------------------------------------------------
# Interval arithmetic on the parsed expression
# ---------------------------------------------------------------------

def literal(node):
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = literal(node.operand)
        return None if v is None else -v
    if OLD_AST:
        return node.n if isinstance(node, ast.Num) else None
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    return None


def interval_of(node, lookup):
    """Support [lo, hi] of an expression, or None if not computable."""
    v = literal(node)
    if v is not None:
        return (v, v)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        i = interval_of(node.operand, lookup)
        return None if i is None else (-i[1], -i[0])
    if isinstance(node, ast.Call):
        f = node.func.id if isinstance(node.func, ast.Name) else \
            node.func.attr if isinstance(node.func, ast.Attribute) else None
        if f in RANGE_FUNCS and len(node.args) == 2:
            a, b = literal(node.args[0]), literal(node.args[1])
            if a is not None and b is not None:
                return (min(a, b), max(a, b))
        return None
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
            and node.value.id == "globalParameters":
        return lookup(node.attr)
    if isinstance(node, ast.Name):
        return lookup(node.id)
    if isinstance(node, ast.BinOp):
        a, b = interval_of(node.left, lookup), interval_of(node.right, lookup)
        if a is None or b is None:
            return None
        if isinstance(node.op, ast.Add):
            return (a[0] + b[0], a[1] + b[1])
        if isinstance(node.op, ast.Sub):
            return (a[0] - b[1], a[1] - b[0])
        if isinstance(node.op, ast.Mult):
            p = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
            return (min(p), max(p))
        if isinstance(node.op, ast.Div) and not (b[0] <= 0 <= b[1]):
            p = [a[0] / b[0], a[0] / b[1], a[1] / b[0], a[1] / b[1]]
            return (min(p), max(p))
    return None


def build_intervals(params, types):
    p_by_key = {(int(r["template_id"]), r["name"]): r for r in params}
    t_by_key = {(int(r["template_id"]), r["name"]): r for r in types}
    cache = {}

    def interval(tid, name, seen=()):
        key = (tid, name)
        if key in cache:
            return cache[key]
        t = t_by_key.get(key)
        if t is None or key in seen:
            return None
        res = None
        if t["eff_lo"] and t["eff_hi"]:
            res = (num(t["eff_lo"]), num(t["eff_hi"]))
        elif t["sampling"] == "fixed" and num(t["value"]) is not None:
            res = (num(t["value"]), num(t["value"]))
        elif t["source"] == "parameters":
            raw = re.sub(r"^(param\s+)?\w+\s*=\s*", "", p_by_key[key]["raw"])
            try:
                node = ast.parse(raw, mode="eval").body
                res = interval_of(node, lambda n: interval(tid, n, seen + (key,)))
            except SyntaxError:
                res = None
        cache[key] = res
        return res

    rows = []
    for t in types:
        if t["value_type"] != "numeric" or t["sampling"] == "fixed" or t["used"] != "True":
            continue
        tid, name = int(t["template_id"]), t["name"]
        iv = interval(tid, name)
        uniform = t["sampling"] == "sampled" and bool(t["eff_lo"])
        rows.append({
            "template_id": tid, "name": name, "sampling": t["sampling"],
            "source": t["source"], "quantity": quantity(name),
            "lo": iv[0] if iv else None, "hi": iv[1] if iv else None,
            "uniform_in_template": uniform, "computable": iv is not None,
            "raw": t["raw"]})
    return rows


# ---------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------

def varying_stats(intervals):
    groups = defaultdict(list)
    for r in intervals:
        groups[(r["name"], r["sampling"])].append(r)
    out = []
    for (name, sampling), rs in groups.items():
        ok = [r for r in rs if r["computable"]]
        n = len({r["template_id"] for r in rs})
        row = {"name": name, "sampling": sampling, "quantity": quantity(name),
               "unit": UNITS[quantity(name)], "n_templates": n,
               "n_not_computable": len(rs) - len(ok),
               "reported": n >= MIN_TEMPLATES and len(ok) > 0,
               "all_uniform": all(r["uniform_in_template"] for r in rs)}
        if ok:
            lo = [r["lo"] for r in ok]
            hi = [r["hi"] for r in ok]
            mid = [(a + b) / 2 for a, b in zip(lo, hi)]
            wid = [b - a for a, b in zip(lo, hi)]
            distinct = Counter("{}..{}".format(fmt(a), fmt(b)) for a, b in zip(lo, hi))
            row.update({"union_lo": min(lo), "union_hi": max(hi),
                        "n_distinct": len(distinct),
                        "most_common": "{} ({})".format(*distinct.most_common(1)[0])})
            if row["reported"]:
                row.update({
                    "lo_min": min(lo), "lo_max": max(lo), "hi_min": min(hi), "hi_max": max(hi),
                    "mid_mean": mean(mid), "mid_sd": sd(mid), "mid_min": min(mid), "mid_max": max(mid),
                    "width_mean": mean(wid), "width_sd": sd(wid),
                    "width_min": min(wid), "width_max": max(wid)})
            else:
                row["intervals"] = "; ".join("t{}: {}..{}".format(r["template_id"], fmt(r["lo"]), fmt(r["hi"]))
                                             for r in ok)
        out.append(row)
    out.sort(key=lambda r: (-r["n_templates"], r["name"], r["sampling"]))
    return out


def fixed_stats(types):
    groups = defaultdict(list)
    for t in types:
        if t["source"] == "parameters" and t["value_type"] == "numeric" and \
                t["sampling"] == "fixed" and t["kind"] == "fixed" and t["used"] == "True":
            groups[t["name"]].append((int(t["template_id"]), num(t["value"])))
    out = []
    for name, vals in groups.items():
        xs = [v for _, v in vals]
        c = Counter(fmt(v) for v in xs)
        row = {"name": name, "quantity": quantity(name), "unit": UNITS[quantity(name)],
               "n_templates": len(vals), "reported": len(vals) >= MIN_TEMPLATES,
               "min": min(xs), "max": max(xs), "n_distinct": len(c),
               "most_common": "{} ({})".format(*c.most_common(1)[0]),
               "values": ", ".join("{} ({})".format(k, n) for k, n in c.most_common())}
        if row["reported"]:
            row.update({"mean": mean(xs), "sd": sd(xs)})
        out.append(row)
    out.sort(key=lambda r: (-r["n_templates"], r["name"]))
    return out


def write(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r[k]) if isinstance(r.get(k), float) else r.get(k, "") for k in fields})


# ---------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------

def mixture_density(rs, edges):
    """Equal-weight mixture of uniform(lo, hi) per template, binned."""
    dens = [0.0] * (len(edges) - 1)
    for r in rs:
        lo, hi = r["lo"], r["hi"]
        for i in range(len(dens)):
            a, b = edges[i], edges[i + 1]
            if hi > lo:
                dens[i] += max(0.0, min(b, hi) - max(a, lo)) / (hi - lo)
            elif a <= lo < b or (i == len(dens) - 1 and lo == b):
                dens[i] += 1.0
    width = edges[1] - edges[0]
    return [d / len(rs) / width for d in dens]


def make_figures(intervals, varying, fixed):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: figures skipped (tables are complete)")
        return []
    FIG_DIR.mkdir(exist_ok=True)
    written = []
    for g in varying:
        if not g["reported"]:
            continue
        rs = sorted([r for r in intervals if r["name"] == g["name"] and r["sampling"] == g["sampling"]
                     and r["computable"]], key=lambda r: (r["lo"], r["hi"], r["template_id"]))
        label = "{} [{}]".format(g["name"], g["unit"]) if g["unit"] else g["name"]
        fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
        fig.suptitle("{}  -  {}  ({} templates)".format(g["name"], g["sampling"], g["n_templates"]))

        a = ax[0][0]
        lw = max(0.6, min(2.0, 120.0 / len(rs)))
        for i, r in enumerate(rs):
            if r["hi"] > r["lo"]:
                a.plot([r["lo"], r["hi"]], [i, i], lw=lw, color="tab:blue")
            else:
                a.plot([r["lo"]], [i], "o", ms=3, color="tab:blue")
        a.set_title("interval per template (sorted)")
        a.set_xlabel(label)
        a.set_ylabel("template (sorted by interval)")
        a.set_yticks([])

        mids = [(r["lo"] + r["hi"]) / 2 for r in rs]
        wids = [r["hi"] - r["lo"] for r in rs]
        ax[0][1].hist(mids, bins=min(20, max(5, len(set(mids)))), color="tab:green", edgecolor="white")
        ax[0][1].set_title("midpoint")
        ax[0][1].set_xlabel(label)
        ax[0][1].set_ylabel("templates")
        ax[1][0].hist(wids, bins=min(20, max(5, len(set(wids)))), color="tab:orange", edgecolor="white")
        ax[1][0].set_title("range width (hi - lo)")
        ax[1][0].set_xlabel(label)
        ax[1][0].set_ylabel("templates")

        a = ax[1][1]
        if g["all_uniform"]:
            lo, hi = g["union_lo"], g["union_hi"]
            if hi > lo:
                edges = [lo + (hi - lo) * i / 40 for i in range(41)]
                d = mixture_density(rs, edges)
                a.bar(edges[:-1], d, width=edges[1] - edges[0], align="edge",
                      color="tab:purple", edgecolor="white")
            a.set_title("implied distribution of Scenic's own sampling")
            a.set_xlabel(label)
            a.set_ylabel("density")
        else:
            a.axis("off")
            a.text(0.5, 0.5, "values are not uniform inside a template\n"
                   "({}): only intervals are shown".format(g["sampling"]),
                   ha="center", va="center")
        fig.tight_layout()
        fname = FIG_DIR / "varying_{}_{}.png".format(
            re.sub(r"\W+", "_", g["name"]), re.sub(r"\W+", "_", g["sampling"]).strip("_"))
        fig.savefig(str(fname), dpi=120)
        plt.close(fig)
        written.append(fname)

    rep = [f for f in fixed if f["reported"]]
    if rep:
        cols = 3
        rows_n = int(math.ceil(len(rep) / float(cols)))
        fig, ax = plt.subplots(rows_n, cols, figsize=(12, 3.2 * rows_n))
        axes = [a for row in (ax if rows_n > 1 else [ax]) for a in row]
        for a, f in zip(axes, rep):
            counts = Counter(float(x.split(" (")[0]) for x in f["values"].split(", ") for _ in
                             range(int(x.split(" (")[1].rstrip(")"))))
            ks = sorted(counts)
            a.bar([str(fmt(k)) for k in ks], [counts[k] for k in ks], color="tab:gray")
            a.set_title("{} ({} templates)".format(f["name"], f["n_templates"]))
            a.set_xlabel(f["unit"])
            a.set_ylabel("templates")
        for a in axes[len(rep):]:
            a.axis("off")
        fig.suptitle("Fixed constants: value per template")
        fig.tight_layout()
        fname = FIG_DIR / "fixed_constants.png"
        fig.savefig(str(fname), dpi=120)
        plt.close(fig)
        written.append(fname)
    return written


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    for p in (IN_PARAMS, IN_TYPES):
        if not p.exists():
            raise SystemExit("Missing {} (run from the phase2 folder)".format(p))
    params, types = read_csv(IN_PARAMS), read_csv(IN_TYPES)

    intervals = build_intervals(params, types)
    varying = varying_stats(intervals)
    fixed = fixed_stats(types)

    write(OUT_INTERVALS, sorted(intervals, key=lambda r: (r["template_id"], r["name"])),
          ["template_id", "name", "sampling", "source", "quantity", "lo", "hi",
           "uniform_in_template", "computable", "raw"])
    write(OUT_VARYING, varying,
          ["name", "sampling", "quantity", "unit", "n_templates", "reported", "all_uniform",
           "n_not_computable", "union_lo", "union_hi", "lo_min", "lo_max", "hi_min", "hi_max",
           "mid_mean", "mid_sd", "mid_min", "mid_max", "width_mean", "width_sd",
           "width_min", "width_max", "n_distinct", "most_common", "intervals"])
    write(OUT_FIXED, fixed,
          ["name", "quantity", "unit", "n_templates", "reported", "mean", "sd", "min", "max",
           "n_distinct", "most_common", "values"])
    figs = make_figures(intervals, varying, fixed)

    line = "=" * 96
    print(line)
    print("STEP 6 - STATISTICS AND DISTRIBUTIONS   (groups reported if present in >= {} templates)".format(
        MIN_TEMPLATES))
    print(line)
    rep = [g for g in varying if g["reported"]]
    covered = sum(g["n_templates"] for g in rep)
    print("Varying used numeric values: {} in {} (name, mechanism) groups; {} groups reported, "
          "covering {} of {} values ({:.1f}%)".format(
              len(intervals), len(varying), len(rep), covered, len(intervals),
              100.0 * covered / len(intervals)))
    nc = [r for r in intervals if not r["computable"]]
    print("Intervals not computable: {}{}".format(len(nc), "".join(
        "\n   t{} {}: {}".format(r["template_id"], r["name"], r["raw"][:60]) for r in nc)))

    print("\nVARYING VALUES (interval per template; midpoint and width over templates)")
    hdr = "{:<15} {:<19} {:>4} {:>14} {:>16} {:>16} {:>5} {}"
    print(hdr.format("name", "mechanism", "n", "union", "midpoint m(sd)", "width m(sd)",
                     "dist", "most common"))
    for g in rep:
        print(hdr.format(
            g["name"][:15], g["sampling"][:19], g["n_templates"],
            "{}..{} {}".format(fmt(g["union_lo"], 2), fmt(g["union_hi"], 2), g["unit"]),
            "{} ({})".format(fmt(g["mid_mean"], 2), fmt(g["mid_sd"], 2)),
            "{} ({})".format(fmt(g["width_mean"], 2), fmt(g["width_sd"], 2)),
            g["n_distinct"], g["most_common"]))
    print("\nBELOW THRESHOLD (listed, no summary statistics)")
    for g in varying:
        if not g["reported"]:
            print("  {:<22} {:<19} {:>2}  {}".format(g["name"], g["sampling"], g["n_templates"],
                                                    g.get("intervals", "not computable")[:60]))

    print("\nFIXED CONSTANTS (used)")
    print("{:<17} {:>4} {:>10} {:>8} {:>8} {:>8}  {}".format(
        "name", "n", "mean", "sd", "min", "max", "values (templates)"))
    for f in fixed:
        if f["reported"]:
            print("{:<17} {:>4} {:>10} {:>8} {:>8} {:>8}  {}".format(
                f["name"], f["n_templates"], fmt(f["mean"], 2), fmt(f["sd"], 2),
                fmt(f["min"]), fmt(f["max"]), f["values"][:50]))
    print("  below threshold: " + ", ".join("{} ({})".format(f["name"], f["n_templates"])
                                            for f in fixed if not f["reported"]))

    # Checks
    print("\n" + line)
    print("CHECKS")
    print(line)
    checks = []

    def check(ok, text):
        checks.append(ok)
        print("{} {}".format("PASS" if ok else "FAIL", text))

    check(all(r["lo"] <= r["hi"] for r in intervals if r["computable"]), "every interval has lo <= hi")
    check(all(r["hi"] > r["lo"] for r in intervals if r["computable"] and r["sampling"] != "derived"),
          "every sampled/implicit interval has positive width")
    p_by = {(int(r["template_id"]), r["name"]): r for r in params}
    chain_ok = True
    for r in intervals:
        p = p_by.get((r["template_id"], r["name"]))
        if r["computable"] and r["sampling"] == "sampled (dependent)" and p and p["lo"]:
            gap = sorted([num(p["lo"]), num(p["hi"])])
            base = [x for x in intervals if x["template_id"] == r["template_id"]
                    and x["name"] == p["depends_on"].split("|")[0]]
            if base and base[0]["computable"]:
                chain_ok &= abs(r["lo"] - (base[0]["lo"] + gap[0])) < 1e-9 and \
                            abs(r["hi"] - (base[0]["hi"] + gap[1])) < 1e-9
    check(chain_ok, "dependent intervals equal base interval + gap interval")
    check(sum(g["n_templates"] for g in varying) == len(intervals),
          "every interval belongs to exactly one group")
    check(all(g["n_templates"] >= MIN_TEMPLATES for g in rep), "reported groups meet the threshold")
    print("{}/{} checks passed".format(sum(checks), len(checks)))

    print("\nWritten: {}, {}, {}, {} figure(s) in {}/".format(
        OUT_INTERVALS, OUT_VARYING, OUT_FIXED, len(figs), FIG_DIR))


if __name__ == "__main__":
    main()