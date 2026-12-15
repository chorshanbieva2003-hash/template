"""
Step 7 - Correlations and imbalance.

"""

import csv
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DATA_DIR = Path(r"C:\Users\chors\Desktop\template\scenarios\data")
IN_INTERVALS = Path("numeric_intervals.csv")
IN_VARYING = Path("stats_varying.csv")
IN_PARAMS = Path("parameters.csv")
OUT_CORR = Path("correlations.csv")
OUT_PROFILES = Path("template_profiles.csv")
OUT_IMBALANCE = Path("imbalance.csv")
FIG_DIR = Path("figures")

MIN_OVERLAP = 10          # templates that must contain both values of a pair
STRONG = 0.5              # |r| at or above this is listed as strong ...
MIN_DISTINCT = 5          # ... but only if the pair has this many distinct
                          # (a, b) value combinations; fewer = "few designs"
CORR_MECHANISMS = ("sampled", "implicit (require)")
TAB_SIZE = 4

VEHICLES = {"Car", "NPCCar", "Truck", "Bus", "Motorcycle"}
PEDESTRIANS = {"Pedestrian"}
CYCLISTS = {"Bicycle"}
STATIC = {"Object", "Prop", "Trash", "Debris", "Cone", "Barrier", "VendingMachine",
          "Chair", "Bench", "Box", "Case", "Iron", "Kiosk", "Advertisement",
          "Garbage", "Container", "Table", "Barrel", "PlasticBag", "CreasedBox",
          "TrafficLight"}
ALL_CLASSES = VEHICLES | PEDESTRIANS | CYCLISTS | STATIC

MANEUVER_NAMES = {"STRAIGHT": "straight", "LEFT_TURN": "left turn",
                  "RIGHT_TURN": "right turn", "U_TURN": "u-turn"}
DESC_RULES = [  # (label, regex), applied to the EGO clauses only; all matches kept
    ("left turn", r"\bleft[- ]turn|\bturns? left|\bturning left|\bgoes left|\bleft at\b"
                  r"|\bleft or (?:an? )?right turn"),
    ("right turn", r"\bright[- ]turn|\bturns? right|\bturning right|\bgoes right|\bright at\b"
                   r"|\bright or (?:an? )?left turn"),
    ("straight", r"\bstraight\b"),
    ("lane change", r"\blane[- ]chang(?:e|es|ing)\b|\bchanges? lanes?\b|\bbypass|\bovertak"
                    r"|\b(?:moves?|switch(?:es)?)\s+(?:to\s+)?the\s+(?:faster|slower|opposite|other|adjacent)\s+lane"
                    r"|\busing the opposite lane"),
]
# An ego clause is a sentence that starts with "Ego" (or "Both ego"), cut at the
# first word that introduces another actor, so their maneuvers are not counted.
EGO_CLAUSE_STOP = r"\b(?:while|adversary|adversaries|pedestrians?|cyclists?|cyclings?|bicycles?)\b"

HEADER_RE = re.compile(r"^#\s*([A-Za-z][A-Za-z /&-]*?)\s*#\s*$")
BANNER_RE = re.compile(r"^#{5,}\s*$")


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def fmt(v, d=3):
    if v is None:
        return ""
    v = round(float(v), d)
    return str(int(v)) if v.is_integer() else str(v)


# ---------------------------------------------------------------------
# Part A - correlations
# ---------------------------------------------------------------------

def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def correlations():
    reported = {(r["name"], r["sampling"]) for r in read_csv(IN_VARYING)
                if r["reported"] == "True" and r["sampling"] in CORR_MECHANISMS}
    values = defaultdict(dict)   # variable -> {template: value}
    for r in read_csv(IN_INTERVALS):
        key = (r["name"], r["sampling"])
        if key in reported and r["computable"] == "True":
            lo, hi = float(r["lo"]), float(r["hi"])
            tag = r["name"] if r["sampling"] == "sampled" else r["name"] + "[req]"
            values[tag + ".mid"][int(r["template_id"])] = (lo + hi) / 2
            values[tag + ".width"][int(r["template_id"])] = hi - lo
    variables = sorted(values)
    rows = []
    for a, b in combinations(variables, 2):
        if a.rsplit(".", 1)[0] == b.rsplit(".", 1)[0]:
            continue                       # midpoint vs width of the same value
        common = sorted(set(values[a]) & set(values[b]))
        row = {"var_a": a, "var_b": b, "n_overlap": len(common)}
        if len(common) < MIN_OVERLAP:
            row["status"] = "skipped: overlap < {}".format(MIN_OVERLAP)
        else:
            x = [values[a][t] for t in common]
            y = [values[b][t] for t in common]
            p = pearson(x, y)
            s = pearson(ranks(x), ranks(y))
            if p is None:
                row["status"] = "skipped: constant on overlap"
            else:
                row.update({"status": "computed", "pearson": p, "spearman": s,
                            "distinct_pairs": len(set(zip(x, y)))})
        rows.append(row)
    return variables, values, rows


# ---------------------------------------------------------------------
# Part B - template profiles
# ---------------------------------------------------------------------

def scan(line):
    out, quote, esc, depth = [], None, False, 0
    for ch in line:
        if quote:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                quote = None
                out.append(ch)
                continue
            out.append(" ")
            continue
        if ch in "'\"":
            quote = ch
            out.append(ch)
            continue
        if ch == "#":
            break
        depth += ch in "([{"
        depth -= ch in ")]}"
        out.append(ch)
    return "".join(out), depth


def statements(text):
    """Top-level statements with their section (same rule as Steps 2/3)."""
    sts, section, depth, cur = [], None, 0, None
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            m = HEADER_RE.match(s)
            if m and not BANNER_RE.match(s):
                section = re.sub(r"\s+", " ", m.group(1).strip().upper())
            continue
        indented = raw.expandtabs(TAB_SIZE)[:1] == " "
        if cur is None or (not indented and depth <= 0):
            sts.append({"section": section, "code": "", "raw": ""})
            cur, depth = len(sts) - 1, 0
        code, d = scan(raw)
        depth += d
        sts[cur]["code"] += " " + code.strip()
        sts[cur]["raw"] += "\n" + raw
    for st in sts:
        st["code"] = re.sub(r"\s+", " ", st["code"]).strip()
    return sts


def outer_maneuvers(raw):
    """ManeuverTypes of the outermost filter in a statement."""
    m = re.search(r"filter\s*\(\s*lambda\s+\w+\s*:(.*)", raw)
    if not m:
        return []
    body, depth, cut = m.group(1), 0, None
    for i, ch in enumerate(body):          # the lambda ends at the first top-level comma
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            cut = i
            break
    lam = body[:cut] if cut is not None else body
    return sorted({MANEUVER_NAMES.get(t, t.lower()) for t in re.findall(r"ManeuverType\.(\w+)", lam)})


def road_context(geo_raws):
    s = " ".join(geo_raws)
    if "network.intersections" in s:
        kinds = set(re.findall(r"is(3|4)Way", s))
        if kinds == {"3"}:
            return "3-way intersection"
        if kinds == {"4"}:
            return "4-way intersection"
        if kinds == {"3", "4"}:
            return "3- or 4-way intersection"
        return "any intersection"
    return "road segment"


def profile(tid, text, geo):
    sts = statements(text)
    desc_m = re.search(r'^description\s*=\s*["\'](.*)["\']\s*$', text, re.M)
    desc = desc_m.group(1).strip() if desc_m else ""

    behaviors = {}
    for st in sts:
        m = re.match(r"behavior\s+(\w+)\s*\(", st["code"])
        if m:
            behaviors[m.group(1)] = st["code"]

    actors, ego_code = [], ""
    for st in sts:
        m = re.match(r"(\w+)\s*=\s*(?:new\s+)?(\w+)\b", st["code"])
        if m and m.group(2) in ALL_CLASSES:
            if m.group(1) == "ego":
                ego_code = st["code"]
            else:
                actors.append(m.group(2))

    # ego behavior body, following custom behaviors it calls (one level)
    body = ""
    bm = re.search(r"with behavior (\w+)", ego_code)
    if bm:
        name = bm.group(1)
        body = behaviors.get(name, name)
        for called in re.findall(r"\bdo (\w+)\s*\(", body):
            if called in behaviors and called != name:
                body += " " + behaviors[called]
    reactions = []
    if re.search(r"\bSetBrakeAction\b|\bBrakeAction\b", body):
        reactions.append("brake")
    if "LaneChangeBehavior" in body:
        reactions.append("lane change")

    # ego maneuver by code
    context = road_context([g["raw"] for g in geo])
    ego_rows = [g for g in geo if g["name"] == "egoManeuver"] + \
               [g for g in geo if g["name"].startswith("ego") and g["name"] != "egoManeuver"
                and "ManeuverType" in g["raw"]]
    man, evidence = None, ""
    for g in ego_rows:
        found = outer_maneuvers(g["raw"])
        if found:
            man, evidence = "/".join(found), g["name"]
            break
    if man is None:
        if "lane change" in reactions:
            man, evidence = "lane change", "ego behavior (no ManeuverType filter)"
        elif context != "road segment":
            man, evidence = "any", "no ManeuverType filter, no lane change"
        else:
            man, evidence = "lane following", "ego behavior (no ManeuverType filter)"

    clauses = []
    for sentence in re.split(r"(?<=[.!?])\s+", desc.lower().strip()):
        if re.match(r"(?:both\s+)?ego\b", sentence):
            stop = re.search(EGO_CLAUSE_STOP, sentence)
            clauses.append(sentence[:stop.start()] if stop else sentence)
    ego_text = " | ".join(clauses)
    desc_labels = [lab for lab, rx in DESC_RULES if re.search(rx, ego_text)]
    desc_man = "/".join(desc_labels) if desc_labels else "-"
    if desc_man == "-":
        agree = "no ego keyword"
    elif set(desc_labels) == set(man.split("/")):
        agree = "yes"
    elif man in ("any", "lane following") or set(desc_labels) & set(man.split("/")):
        agree = "partial"
    else:
        agree = "NO"

    cats = []
    for cls, group in ((VEHICLES, "vehicle"), (PEDESTRIANS, "pedestrian"),
                       (CYCLISTS, "cyclist"), (STATIC, "static object")):
        if any(a in cls for a in actors):
            cats.append(group)
    return {"template_id": tid, "road_context": context, "ego_maneuver": man,
            "maneuver_evidence": evidence, "ego_maneuver_desc": desc_man,
            "agreement": agree, "ego_reaction": "+".join(reactions) or "none",
            "actor_mix": "+".join(cats) or "ego only", "n_other_actors": len(actors),
            "actor_classes": ", ".join("{} x{}".format(c, n) for c, n in sorted(Counter(actors).items())),
            "ego_clause": ego_text, "description": desc}


def entropy(counts):
    n = sum(counts)
    if len(counts) < 2:
        return 1.0
    h = -sum(c / n * math.log(c / n) for c in counts if c)
    return h / math.log(len(counts))


# ---------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------

def figures(variables, corr_rows, imbalance_rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: figures skipped")
        return 0
    FIG_DIR.mkdir(exist_ok=True)
    idx = {v: i for i, v in enumerate(variables)}
    n = len(variables)
    mat = [[float("nan")] * n for _ in range(n)]
    for i in range(n):
        mat[i][i] = 1.0
    for r in corr_rows:
        if r["status"] == "computed":
            i, j = idx[r["var_a"]], idx[r["var_b"]]
            mat[i][j] = mat[j][i] = r["spearman"]
    fig, ax = plt.subplots(figsize=(1 + 0.55 * n, 0.5 + 0.5 * n))
    im = ax.imshow(mat, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(variables, rotation=90, fontsize=8)
    ax.set_yticklabels(variables, fontsize=8)
    for i in range(n):
        for j in range(n):
            if not math.isnan(mat[i][j]) and i != j:
                ax.text(j, i, "{:.2f}".format(mat[i][j]), ha="center", va="center", fontsize=6)
    ax.set_title("Spearman correlation across templates\n(blank: overlap < {} or constant)".format(MIN_OVERLAP))
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout()
    fig.savefig(str(FIG_DIR / "correlation_heatmap.png"), dpi=130)
    plt.close(fig)

    dims = []
    for r in imbalance_rows:
        if r["dimension"] not in dims:
            dims.append(r["dimension"])
    fig, axes = plt.subplots(len(dims), 1, figsize=(9, 2.2 * len(dims)))
    for a, d in zip(axes, dims):
        rs = [r for r in imbalance_rows if r["dimension"] == d]
        a.barh([r["category"] for r in rs][::-1], [r["templates"] for r in rs][::-1], color="tab:blue")
        a.set_title(d, fontsize=10)
        a.set_xlabel("templates")
    fig.tight_layout()
    fig.savefig(str(FIG_DIR / "imbalance.png"), dpi=130)
    plt.close(fig)
    return 2


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    for p in (IN_INTERVALS, IN_VARYING, IN_PARAMS):
        if not p.exists():
            raise SystemExit("Missing {} (run from the phase2 folder)".format(p))
    if not DATA_DIR.is_dir():
        raise SystemExit("Data directory not found: {}".format(DATA_DIR))

    # Part A
    variables, values, corr_rows = correlations()
    corr_rows.sort(key=lambda r: (r["status"] != "computed", -abs(r.get("spearman") or 0)))
    write_csv(OUT_CORR, [dict(r, pearson=fmt(r.get("pearson")), spearman=fmt(r.get("spearman")))
                         for r in corr_rows],
              ["var_a", "var_b", "n_overlap", "status", "pearson", "spearman", "distinct_pairs"])

    # Part B
    params = read_csv(IN_PARAMS)
    geo = defaultdict(list)
    for r in params:
        if r["part"] == "geometry":
            geo[int(r["template_id"])].append(r)
    files = {int(p.stem): p for p in DATA_DIR.rglob("*.scenic") if p.stem.isdigit()}
    profiles = [profile(t, files[t].read_text(encoding="utf-8"), geo[t]) for t in sorted(files)]
    write_csv(OUT_PROFILES, profiles, ["template_id", "road_context", "ego_maneuver",
                                       "maneuver_evidence", "ego_maneuver_desc", "agreement",
                                       "ego_reaction", "actor_mix", "n_other_actors",
                                       "actor_classes", "ego_clause", "description"])
    imb = []
    dims = [("road context", "road_context"), ("ego maneuver", "ego_maneuver"),
            ("ego reaction", "ego_reaction"), ("other actors", "actor_mix"),
            ("number of other actors", "n_other_actors")]
    summary = []
    for title, key in dims:
        c = Counter(str(p[key]) for p in profiles)
        for cat, n in sorted(c.items(), key=lambda x: (-x[1], x[0])):
            imb.append({"dimension": title, "category": cat, "templates": n,
                        "share": fmt(n / float(len(profiles)))})
        summary.append((title, c))
    write_csv(OUT_IMBALANCE, imb, ["dimension", "category", "templates", "share"])
    n_figs = figures(variables, corr_rows, imb)

    # ---------------- printout ----------------
    line = "=" * 90
    print(line)
    print("STEP 7 - CORRELATIONS AND IMBALANCE")
    print(line)
    computed = [r for r in corr_rows if r["status"] == "computed"]
    print("A. CORRELATIONS  ({} variables = midpoint and width of {} groups; pairs need >= {} "
          "shared templates)".format(len(variables), len(variables) // 2, MIN_OVERLAP))
    print("   pairs: {} computed, {} skipped (overlap), {} skipped (constant)".format(
        len(computed), sum(1 for r in corr_rows if "overlap" in r["status"]),
        sum(1 for r in corr_rows if "constant" in r["status"])))
    print("\n   {:<24} {:<24} {:>4} {:>8} {:>9} {:>6}".format(
        "var_a", "var_b", "n", "pearson", "spearman", "pairs"))
    for r in computed:
        big = abs(r["spearman"]) >= STRONG or abs(r["pearson"]) >= STRONG
        mark = "" if not big else ("  <- strong" if r["distinct_pairs"] >= MIN_DISTINCT
                                   else "  (few designs)")
        print("   {:<24} {:<24} {:>4} {:>8} {:>9} {:>6}{}".format(
            r["var_a"], r["var_b"], r["n_overlap"], fmt(r["pearson"], 2),
            fmt(r["spearman"], 2), r["distinct_pairs"], mark))
    print("   ('pairs' = distinct (a, b) value combinations; strong needs |r| >= {} and"
          " >= {} combinations)".format(STRONG, MIN_DISTINCT))
    strong = [r for r in computed if r["distinct_pairs"] >= MIN_DISTINCT and
              (abs(r["spearman"]) >= STRONG or abs(r["pearson"]) >= STRONG)]
    few = [r for r in computed if r["distinct_pairs"] < MIN_DISTINCT and
           (abs(r["spearman"]) >= STRONG or abs(r["pearson"]) >= STRONG)]
    print("   strong: {}   |r| >= {} but few designs: {}".format(len(strong), STRONG, len(few)))
    print("\n   MIDPOINT vs WIDTH inside each variable (|r| = 1: one bound fixed, same information)")
    for v in sorted({x.rsplit(".", 1)[0] for x in variables}):
        mid, wid = values[v + ".mid"], values[v + ".width"]
        ts = sorted(set(mid) & set(wid))
        r = pearson([mid[t] for t in ts], [wid[t] for t in ts]) if len(ts) > 1 else None
        print("     {:<22} n={:<4} r={:>6}{}".format(v, len(ts), fmt(r, 2) if r is not None else "const",
              "   <- redundant" if r is not None and abs(r) > 0.999 else ""))

    print("\nB. IMBALANCE  ({} templates)".format(len(profiles)))
    for title, c in summary:
        counts = list(c.values())
        print("\n   {}  (categories {}, imbalance ratio {}, normalised entropy {:.2f})".format(
            title.upper(), len(c), "{:.0f}:1".format(max(counts) / float(min(counts))),
            entropy(counts)))
        for cat, n in sorted(c.items(), key=lambda x: (-x[1], x[0])):
            print("     {:<34} {:>4}  {:>5.1f}%  {}".format(cat, n, 100.0 * n / len(profiles),
                                                         "#" * int(round(40.0 * n / len(profiles)))))

    print("\n   ROAD CONTEXT x EGO MANEUVER")
    roads = sorted({p["road_context"] for p in profiles})
    mans = sorted({p["ego_maneuver"] for p in profiles})
    print("     {:<26}".format("") + "".join("{:>12}".format(m[:11]) for m in mans))
    for rc in roads:
        print("     {:<26}".format(rc) + "".join("{:>12}".format(
            sum(1 for p in profiles if p["road_context"] == rc and p["ego_maneuver"] == m) or ".")
            for m in mans))

    print("\n   CHECK: ego maneuver, code rule vs description keywords")
    ag = Counter(p["agreement"] for p in profiles)
    print("     " + ", ".join("{} {}".format(k, n) for k, n in ag.most_common()))
    for p in profiles:
        if p["agreement"] in ("NO", "partial"):
            print("     t{:<4} code={:<22} desc={:<22} [{}] {}".format(
                p["template_id"], p["ego_maneuver"], p["ego_maneuver_desc"],
                p["agreement"], p["description"][:60]))

    ego_speed = values.get("EGO_SPEED.mid", {})
    if ego_speed:
        print("\n   EGO_SPEED midpoint by ego maneuver (mean, templates)")
        for m in mans:
            xs = [ego_speed[p["template_id"]] for p in profiles
                  if p["ego_maneuver"] == m and p["template_id"] in ego_speed]
            if xs:
                print("     {:<26} {:>6.2f} m/s  ({})".format(m, sum(xs) / len(xs), len(xs)))

    print("\n" + line)
    print("CHECKS")
    print(line)
    checks = []

    def check(ok, text):
        checks.append(ok)
        print("{} {}".format("PASS" if ok else "FAIL", text))

    check(len(profiles) == len(files), "one profile per template ({})".format(len(profiles)))
    check(not any(p["agreement"] == "NO" for p in profiles),
          "no template where code rule and description contradict")
    check(all(p["ego_maneuver"] for p in profiles), "every template has an ego maneuver label")
    check(all(-1 - 1e-9 <= r["pearson"] <= 1 + 1e-9 and -1 - 1e-9 <= r["spearman"] <= 1 + 1e-9
              for r in computed), "all correlations within [-1, 1]")
    check(all(r["n_overlap"] >= MIN_OVERLAP for r in computed), "every computed pair meets the overlap rule")
    for title, c in summary:
        check(sum(c.values()) == len(profiles), "'{}' categories sum to {}".format(title, len(profiles)))
    print("{}/{} checks passed".format(sum(checks), len(checks)))
    print("\nWritten: {}, {}, {}, {} figure(s) in {}/".format(
        OUT_CORR, OUT_PROFILES, OUT_IMBALANCE, n_figs, FIG_DIR))


if __name__ == "__main__":
    main()