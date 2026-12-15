"""
Step 5 - Data quality.

"""

import csv
import difflib
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DATA_DIR = Path(r"C:\Users\chors\Desktop\template\scenarios\data")
IN_PARAMS = Path("parameters.csv")
IN_TYPES = Path("feature_types.csv")
OUT_ISSUES = Path("quality_issues.csv")
OUT_SIM = Path("quality_similarity.csv")

PAIR_THRESHOLD = 0.90        # structural similarity reported as near-duplicate
MAX_SPEED = 30.0             # m/s; above this a speed is flagged (108 km/h)
TAB_SIZE = 4

EXPECTED_SECTIONS = ["DESCRIPTION", "MAP AND MODEL", "CONSTANTS",
                     "AGENT BEHAVIORS", "SPATIAL RELATIONS",
                     "SCENARIO SPECIFICATION"]
HEADER_RE = re.compile(r"^#\s*([A-Za-z][A-Za-z /&-]*?)\s*#\s*$")
NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")

issues = []


def issue(check_id, category, severity, template_id, name, detail):
    issues.append({"check_id": check_id, "category": category,
                   "severity": severity, "template_id": template_id,
                   "name": name, "detail": detail})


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


def fmt(v):
    if v is None:
        return ""
    return str(int(v)) if float(v).is_integer() else str(v)


def quantity(name, raw):
    n = name.upper()
    if "SPEED" in n:
        return "speed"
    if "BRAKE" in n:
        return "brake"
    if "TIME" in n:
        return "time"
    if "ANGLE" in n or re.search(r"\bdeg\b", raw or ""):
        return "angle"
    if "DIST" in n or "THRESHOLD" in n or "OFFSET" in n:
        return "distance"
    if "following" in (raw or "") or re.search(r"\bby\b", raw or ""):
        return "distance"
    return "unknown"


def variant_names(a, b):
    """True if two names are spelling variants of one name: same tokens
    except one, where one token extends the other by letters only
    (SAFE_DIST / SAFETY_DIST). Numbered actors (ADV_DIST / ADV1_DIST) and
    different roles (ADV_SPEED / LEAD_SPEED) are not variants."""
    ta, tb = a.upper().split("_"), b.upper().split("_")
    if len(ta) != len(tb):
        return False
    diff = [(x, y) for x, y in zip(ta, tb) if x != y]
    if len(diff) != 1:
        return False
    x, y = sorted(diff[0], key=len)
    return y.startswith(x) and y[len(x):].isalpha()


# ---------------------------------------------------------------------
# Value-based checks (tables only)
# ---------------------------------------------------------------------

def value_checks(params, types):
    p_by_key = {(int(r["template_id"]), r["name"]): r for r in params}
    known = set(p_by_key)

    # --- M: missing / incomplete --------------------------------------
    for r in types:
        tid, name = int(r["template_id"]), r["name"]
        if r["source"] == "parameters":
            for dep in [d for d in r["depends_on"].split("|") if d]:
                if (tid, dep) not in known:
                    issue("M3", "missing", "error", tid, name,
                          "references '{}', which is not defined".format(dep))
            if r["value_type"] == "numeric" and r["sampling"] == "fixed" \
                    and r["kind"] == "fixed" and num(r["value"]) is None:
                issue("M2", "missing", "error", tid, name, "fixed numeric value is empty")
            if r["sampling"] in ("sampled", "implicit (require)") and \
                    r["kind"] in ("VerifaiRange", "Range", "list") and not r["eff_lo"]:
                issue("M2", "missing", "error", tid, name, "range without bounds")

    # --- D5: duplicate names inside a template --------------------------
    for (tid, name), n in Counter((int(r["template_id"]), r["name"]) for r in params).items():
        if n > 1:
            issue("D5", "duplicate", "error", tid, name, "assigned {} times".format(n))

    # --- V: numeric values ------------------------------------------------
    by_name = defaultdict(list)
    for r in types:
        if r["value_type"] != "numeric":
            continue
        tid, name = int(r["template_id"]), r["name"]
        p = p_by_key.get((tid, name)) if r["source"] == "parameters" else None
        q = quantity(name, r["raw"])

        # interval of the value (or of its own random part if dependent)
        lo, hi, what = None, None, "value"
        if r["eff_lo"]:
            lo, hi, what = num(r["eff_lo"]), num(r["eff_hi"]), "range"
        elif p is not None and p["lo"] and r["sampling"] == "sampled (dependent)":
            lo, hi = sorted([num(p["lo"]), num(p["hi"])])
            what = "own random part (gap)"
        elif r["sampling"] == "fixed" and num(r["value"]) is not None:
            lo = hi = num(r["value"])
        elif r["sampling"] == "fixed" and r["items"]:
            vals = [num(x) for x in r["items"].split("|")]
            if all(v is not None for v in vals):
                lo, hi, what = min(vals), max(vals), "values"

        # V1 reversed bounds as written
        if p is not None and p["lo"] and p["hi"] and r["kind"] != "list":
            if num(p["lo"]) > num(p["hi"]):
                issue("V1", "invalid", "warning", tid, name,
                      "bounds written high-to-low: {} -> sampled interval {}..{}".format(
                          p["raw"], fmt(num(p["hi"])), fmt(num(p["lo"]))))

        # V2 zero-width
        if lo is not None and lo == hi and r["sampling"] != "fixed":
            issue("V2", "invalid", "warning", tid, name,
                  "zero-width range {}..{}: behaves as a fixed value".format(fmt(lo), fmt(hi)))
        if r["sampling"] == "fixed" and r["items"] and lo is not None and lo == hi:
            issue("V2", "invalid", "info", tid, name,
                  "value pair with two equal values [{}]".format(r["items"].replace("|", ", ")))

        # V6 scaled distributions
        if p is not None and p["lo"] and r["eff_lo"] and r["kind"] != "list":
            written = sorted([num(p["lo"]), num(p["hi"])])
            if written != [num(r["eff_lo"]), num(r["eff_hi"])] and num(p["lo"]) <= num(p["hi"]):
                issue("V6", "invalid", "info", tid, name,
                      "written {}..{}, sampled {}..{} ({})".format(
                          fmt(written[0]), fmt(written[1]), r["eff_lo"], r["eff_hi"], p["raw"]))

        if lo is None:
            continue
        rng = "{}..{}".format(fmt(lo), fmt(hi)) if lo != hi else fmt(lo)

        # V3-V5 plausibility by quantity
        if q == "brake" and (lo < 0 or hi > 1):
            issue("V3", "invalid", "error", tid, name, "brake {} outside 0..1".format(rng))
        if q in ("speed", "time") and lo < 0:
            issue("V4", "invalid", "error", tid, name, "negative {} {}".format(q, rng))
        if q == "speed" and hi > MAX_SPEED:
            issue("V4", "invalid", "warning", tid, name,
                  "speed {} m/s above {} (unit?)".format(rng, fmt(MAX_SPEED)))
        if q == "distance" and lo < 0:
            placement = r["source"] == "inline_distribution" or (
                p is not None and int(p["used_in_actor"]) + int(p["used_in_geometry"]) > 0)
            if placement:
                issue("V5", "invalid", "info", tid, name,
                      "negative placement distance {} ({}): object placed behind its reference".format(rng, what))
            else:
                issue("V5", "invalid", "error", tid, name,
                      "negative threshold distance {} ({})".format(rng, what))
        if q == "angle" and (lo < -360 or hi > 360):
            issue("V4", "invalid", "warning", tid, name, "angle {} beyond +/-360 deg".format(rng))

        if r["source"] == "parameters" and r["sampling"] != "derived":
            by_name[name].append((tid, lo, hi))

    # V7 same name, different ranges across templates
    for name, vals in sorted(by_name.items()):
        distinct = Counter("{}..{}".format(fmt(lo), fmt(hi)) if lo != hi else fmt(lo)
                           for _, lo, hi in vals)
        if len(distinct) > 1:
            issue("V7", "invalid", "info", "", name,
                  "{} distinct ranges/values over {} templates: {}".format(
                      len(distinct), len(vals),
                      ", ".join("{} ({})".format(k, n) for k, n in distinct.most_common())))

    # V8 dependent chains with negative gaps
    for r in params:
        if r["part"] == "param" and r["depends_on"] and r["lo"] and num(r["lo"]) < 0:
            issue("V8", "invalid", "info", int(r["template_id"]), r["name"],
                  "chain step with negative gap: {}".format(r["raw"]))

    # --- U / C: use and controllability -------------------------------------
    for r in types:
        tid, name = int(r["template_id"]), r["name"]
        if r["used"] == "False":
            if r["sampling"] != "fixed":
                issue("U1", "unused", "warning", tid, name,
                      "{} {} value with no transitive downstream use: {}".format(
                          r["sampling"], r["value_type"], r["raw"][:70]))
            else:
                issue("U2", "unused", "info", tid, name,
                      "fixed value with no transitive downstream use: {}".format(r["raw"][:70]))
        if r["value_type"] == "numeric" and r["sampling"] in ("sampled", "sampled (dependent)") \
                and r["exposed_as_param"] == "False":
            issue("C1", "control", "warning", tid, name,
                  "sampled but not a param, params= cannot set it: {}".format(r["raw"][:70]))

    # --- N: naming ------------------------------------------------------------
    numeric = [r for r in types if r["source"] == "parameters" and r["value_type"] == "numeric"]
    names = Counter(r["name"] for r in numeric)
    mech = defaultdict(Counter)
    for r in numeric:
        mech[r["name"]]["{} {}".format(r["part"], r["sampling"])] += 1
    for name, c in sorted(mech.items()):
        if len(c) > 1:
            issue("N2", "naming", "warning", "", name,
                  "same name, different mechanisms: " + ", ".join(
                      "{} ({})".format(k, n) for k, n in c.most_common()))
    plain = sorted(names)
    for i, a in enumerate(plain):
        for b in plain[i + 1:]:
            if variant_names(a, b):
                issue("N1", "naming", "warning", "", "{} / {}".format(a, b),
                      "spelling variants of one name, used in {} / {} templates".format(
                          names[a], names[b]))
    for name in plain:
        if quantity(name, "") == "unknown":
            issue("N3", "naming", "info", "", name,
                  "quantity cannot be inferred from the name ({} templates)".format(names[name]))

    # --- M1: structural absence (summary only) --------------------------------
    templates = sorted({int(r["template_id"]) for r in types})
    varying = defaultdict(set)
    for r in types:
        if r["source"] == "parameters" and r["value_type"] == "numeric" \
                and r["sampling"] != "fixed" and r["used"] == "True":
            varying[r["name"]].add(int(r["template_id"]))
    return templates, varying


# ---------------------------------------------------------------------
# Structure-based checks (.scenic files, read-only)
# ---------------------------------------------------------------------

def skeleton(text):
    """Code without comments, blank lines and description text."""
    out = []
    for raw in text.splitlines():
        line = raw.expandtabs(TAB_SIZE).rstrip()
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if re.match(r"description\s*=", s):
            continue
        out.append(re.sub(r"\s+", " ", s))
    return out


def tokens(lines):
    return re.findall(r"[A-Za-z_]\w*|\d+(?:\.\d+)?|\S", " \n ".join(lines))


def structure_checks(files):
    texts = {t: p.read_text(encoding="utf-8") for t, p in files.items()}
    ids = sorted(texts)

    # D1 exact duplicates
    by_hash = defaultdict(list)
    for t in ids:
        by_hash[hashlib.sha256(texts[t].encode("utf-8")).hexdigest()].append(t)
    for group in by_hash.values():
        if len(group) > 1:
            for t in group:
                issue("D1", "duplicate", "warning", t, "",
                      "byte-identical to templates {}".format(group))

    # D2 identical except numbers and description
    skel = {t: skeleton(texts[t]) for t in ids}
    by_shape = defaultdict(list)
    for t in ids:
        by_shape[tuple(NUMBER_RE.sub("N", l) for l in skel[t])].append(t)
    shape_groups = [g for g in by_shape.values() if len(g) > 1]
    for g in shape_groups:
        for t in g:
            issue("D2", "duplicate", "warning", t, "",
                  "same code as templates {} except numbers/description".format(
                      [x for x in g if x != t]))

    # D3 near duplicates by token similarity
    toks = {t: tokens(skel[t]) for t in ids}
    best = {t: (None, 0.0) for t in ids}
    pairs = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            sm = difflib.SequenceMatcher(None, toks[a], toks[b], autojunk=False)
            if sm.real_quick_ratio() < 0.5 or sm.quick_ratio() < 0.5:
                continue
            r = sm.ratio()
            if r > best[a][1]:
                best[a] = (b, r)
            if r > best[b][1]:
                best[b] = (a, r)
            if r >= PAIR_THRESHOLD:
                diff_lines = sum(1 for l in difflib.ndiff(skel[a], skel[b]) if l[:1] in "+-")
                pairs.append((a, b, r, diff_lines))
    for a, b, r, n in pairs:
        issue("D3", "duplicate", "info", a, "",
              "near-duplicate of template {} (similarity {:.3f}, {} differing lines)".format(b, r, n))

    with OUT_SIM.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["template_a", "template_b", "similarity", "differing_lines"])
        for a, b, r, n in sorted(pairs, key=lambda x: -x[2]):
            w.writerow([a, b, "{:.4f}".format(r), n])
        w.writerow([])
        w.writerow(["template", "nearest_neighbour", "similarity", ""])
        for t in ids:
            w.writerow([t, best[t][0], "{:.4f}".format(best[t][1]), ""])

    # D4 identical descriptions
    desc = {}
    for t in ids:
        m = re.search(r'^description\s*=\s*["\'](.*)["\']\s*$', texts[t], re.M)
        desc[t] = re.sub(r"\s+", " ", m.group(1).strip().lower()) if m else ""
    by_desc = defaultdict(list)
    for t in ids:
        by_desc[desc[t]].append(t)
    for d, g in by_desc.items():
        if not d:
            for t in g:
                issue("D4", "duplicate", "warning", t, "", "no description string")
        elif len(g) > 1:
            for t in g:
                issue("D4", "duplicate", "info", t, "",
                      "same description as templates {}: '{}'".format(
                          [x for x in g if x != t], d[:60]))

    # S1 layout, S2 indentation
    for t in ids:
        sections = []
        for raw in texts[t].splitlines():
            m = HEADER_RE.match(raw.strip())
            if m and not re.match(r"^#{5,}\s*$", raw.strip()):
                sections.append(re.sub(r"\s+", " ", m.group(1).strip().upper()))
        if sections != EXPECTED_SECTIONS:
            issue("S1", "structure", "info", t, "",
                  "section layout: " + " > ".join(sections))
        lead = Counter()
        for raw in texts[t].splitlines():
            if raw.strip() and not raw.strip().startswith("#"):
                if raw.startswith("\t"):
                    lead["tab"] += 1
                elif raw.startswith(" "):
                    lead["space"] += 1
        if lead["tab"] and lead["space"]:
            issue("S2", "structure", "info", t, "",
                  "indentation mixes tabs ({} lines) and spaces ({} lines)".format(
                      lead["tab"], lead["space"]))

    sims = sorted(v for _, v in best.values())
    return pairs, shape_groups, sims


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    for path in (IN_PARAMS, IN_TYPES):
        if not path.exists():
            raise SystemExit("Missing {} (run from the phase2 folder)".format(path))
    if not DATA_DIR.is_dir():
        raise SystemExit("Data directory not found: {}".format(DATA_DIR))
    params, types = read_csv(IN_PARAMS), read_csv(IN_TYPES)
    files = {int(p.stem): p for p in DATA_DIR.rglob("*.scenic") if p.stem.isdigit()}

    templates, varying = value_checks(params, types)
    pairs, shape_groups, sims = structure_checks(files)

    order = {"error": 0, "warning": 1, "info": 2}
    issues.sort(key=lambda i: (i["check_id"], order[i["severity"]],
                               i["template_id"] if i["template_id"] != "" else -1, i["name"]))
    with OUT_ISSUES.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["check_id", "category", "severity",
                                          "template_id", "name", "detail"])
        w.writeheader()
        w.writerows(issues)

    line = "=" * 78
    print(line)
    print("STEP 5 - DATA QUALITY")
    print(line)
    sev = Counter(i["severity"] for i in issues)
    print("Templates: {}   Findings: {}  (error {}, warning {}, info {})".format(
        len(files), len(issues), sev["error"], sev["warning"], sev["info"]))

    titles = [
        ("M2", "incomplete rows (bounds/values missing)"),
        ("M3", "references to undefined names"),
        ("D1", "byte-identical templates"),
        ("D2", "templates identical except numbers/description"),
        ("D3", "near-duplicate pairs (similarity >= {})".format(PAIR_THRESHOLD)),
        ("D4", "shared or missing descriptions"),
        ("D5", "name assigned twice in a template"),
        ("V1", "bounds written high-to-low"),
        ("V2", "zero-width ranges / equal value pairs"),
        ("V3", "brake outside 0..1"),
        ("V4", "negative speed/time, implausible speed or angle"),
        ("V5", "negative distances (placement = info, threshold = error)"),
        ("V6", "scaled distributions (sampled range differs from written)"),
        ("V7", "same name, different ranges/values across templates"),
        ("V8", "dependent chains with negative gaps"),
        ("U1", "varying values with no transitive downstream use"),
        ("U2", "fixed values with no transitive downstream use"),
        ("C1", "sampled values not settable via params="),
        ("N1", "spelling variants of one name"),
        ("N2", "same name, different mechanisms"),
        ("N3", "quantity not inferable from name"),
        ("S1", "section layout deviations"),
        ("S2", "mixed tab/space indentation"),
    ]
    print("\n{:<4} {:<58} {:>5} {:>5} {:>5}".format("id", "check", "err", "warn", "info"))
    for cid, title in titles:
        c = Counter(i["severity"] for i in issues if i["check_id"] == cid)
        print("{:<4} {:<58} {:>5} {:>5} {:>5}".format(
            cid, title, c["error"], c["warning"], c["info"]))

    print("\nERRORS")
    errs = [i for i in issues if i["severity"] == "error"]
    print("  none" if not errs else "")
    for i in errs:
        print("  {} t{} {}: {}".format(i["check_id"], i["template_id"], i["name"], i["detail"]))

    print("\nWARNINGS (details per check; full list in {})".format(OUT_ISSUES))
    for cid in ("D1", "D2", "V1", "V2", "V4", "N1", "N2"):
        for i in issues:
            if i["check_id"] == cid and i["severity"] == "warning":
                where = "t{} ".format(i["template_id"]) if i["template_id"] != "" else ""
                print("  {} {}{}: {}".format(cid, where, i["name"], i["detail"][:100]))
    for cid in ("U1", "C1"):
        c = Counter(i["name"] for i in issues if i["check_id"] == cid)
        print("  {} {} findings: {}".format(cid, sum(c.values()), ", ".join(
            "{} ({})".format(k, n) for k, n in c.most_common())))

    print("\nSTRUCTURAL SIMILARITY")
    print("  groups identical except numbers/description: {}".format(len(shape_groups)))
    for g in shape_groups:
        print("     {}".format(g))
    print("  near-duplicate pairs (>= {}): {}".format(PAIR_THRESHOLD, len(pairs)))
    q = lambda p: sims[min(len(sims) - 1, int(p * len(sims)))]
    print("  nearest-neighbour similarity per template: min {:.3f}, median {:.3f}, max {:.3f}".format(
        sims[0], q(0.5), sims[-1]))
    print("  templates whose nearest neighbour is >= 0.90: {}/{}".format(
        sum(1 for s in sims if s >= 0.90), len(sims)))

    print("\nSTRUCTURAL ABSENCE (used varying numeric names, templates present / absent)")
    for name, ts in sorted(varying.items(), key=lambda x: -len(x[1])):
        print("  {:<17} {:>4} / {:>4}".format(name, len(ts), len(templates) - len(ts)))
    print("  -> absence means the template has no such actor/behaviour; it is not a gap"
          " (M2/M3 report real gaps)")

    print("\nWritten: {}, {}".format(OUT_ISSUES, OUT_SIM))


if __name__ == "__main__":
    main()