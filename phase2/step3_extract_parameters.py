"""
Step 3 - Parameter extraction.

"""

import ast
import copy
import csv
import random
import re
import statistics
import sys
from collections import Counter, OrderedDict
from pathlib import Path

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DATA_DIR = Path(r"C:\Users\chors\Desktop\template\scenarios\data")
OUT_PARAMS = Path("parameters.csv")
OUT_LITERALS = Path("inline_literals.csv")
OUT_INLINE_DISTS = Path("inline_distributions.csv")

# Templates printed in full for checking by hand against Step 2.
CHECK_IDS = [64, 33, 5, 73]
N_RANDOM_CHECK = 10
RANDOM_SEED = 0

TAB_SIZE = 4

DIST_FUNCS = {
    "VerifaiRange", "VerifaiDiscreteRange", "VerifaiOptions",
    "VerifaiParameter", "Range", "DiscreteRange", "Uniform", "Discrete",
    "Options", "Normal", "TruncatedNormal",
}

# Distributions whose two arguments are interval bounds.
RANGE_FUNCS = {"VerifaiRange", "Range", "DiscreteRange", "VerifaiDiscreteRange"}

DIST_CALL_RE = re.compile(r"\b(" + "|".join(sorted(DIST_FUNCS)) + r")\s*\(([^()]*)\)")
POINT_SAMPLE_RE = re.compile(r"\b(OrientedPoint|Point)\s+(in|on)\b")

ACTOR_CLASSES = {
    "Car", "NPCCar", "Truck", "Bus", "Motorcycle", "Bicycle", "Pedestrian",
    "Object", "Prop", "Trash", "Debris", "Cone", "Barrier", "VendingMachine",
    "Chair", "Bench", "Box", "Case", "Iron", "Kiosk", "Advertisement",
    "Garbage", "Container", "Table", "Barrel", "PlasticBag", "CreasedBox",
    "TrafficLight",
}

SECTION_DEFAULT = {
    "DESCRIPTION": "description",
    "MAP AND MODEL": "map/model",
    "CONSTANTS": "constant",
    "AGENT BEHAVIORS": "behavior",
    "SPATIAL RELATIONS": "geometry",
    "SCENARIO SPECIFICATION": "actor",
}

DECISIVE = {"description", "map/model", "import", "param", "behavior",
            "monitor", "require", "terminate"}

GEOMETRY_RE = re.compile(
    r"OrientedPoint|Point|lane|intersection|road|curb|sidewalk|crossing|"
    r"spot|maneuver|trajectory|centerline|network\.",
    re.IGNORECASE,
)
HEADER_RE = re.compile(r"^#\s*([A-Za-z][A-Za-z /&-]*?)\s*#\s*$")
BANNER_RE = re.compile(r"^#{5,}\s*$")
ASSIGN_RE = re.compile(r"^(param\s+)?([A-Za-z_]\w*)\s*=(?!=)")
NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")

PART_COLUMNS = ["behavior", "actor", "geometry", "require", "terminate",
                "constant", "param"]


# ---------------------------------------------------------------------
# Statement splitting and tagging (same rules as Step 2)
# ---------------------------------------------------------------------

def scan_code(line):
    """Blank string contents, cut inline comments, count bracket change."""
    out, quote, escaped, depth = [], None, False, 0
    for ch in line:
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
                out.append(ch)
                continue
            out.append(" ")
            continue
        if ch in ("'", '"'):
            quote = ch
            out.append(ch)
            continue
        if ch == "#":
            break
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        out.append(ch)
    return "".join(out), depth


def is_code(line):
    s = line.strip()
    return bool(s) and not s.startswith("#")


def split_statements(text):
    statements, section, depth, current = [], None, 0, None
    for raw in text.splitlines():
        line = raw.rstrip("\r\n")
        stripped = line.strip()
        if not is_code(line):
            m = HEADER_RE.match(stripped)
            if m and not BANNER_RE.match(stripped):
                section = re.sub(r"\s+", " ", m.group(1).strip().upper())
            continue
        indented = line.expandtabs(TAB_SIZE)[:1] == " "
        if current is None or (not indented and depth <= 0):
            current = len(statements)
            statements.append({"section": section, "lines": [], "code": ""})
            depth = 0
        code, delta = scan_code(line)
        depth += delta
        statements[current]["lines"].append(line)
        statements[current]["code"] += " " + code.strip()
    for st in statements:
        st["code"] = re.sub(r"\s+", " ", st["code"]).strip()
        st["source"] = "\n".join(st["lines"])
    return statements


def keyword_tag(code):
    if re.match(r"description\s*=", code):
        return "description"
    if re.match(r"param\s+(map|carla_map)\b", code) or re.match(r"model\b", code):
        return "map/model"
    if re.match(r"import\b", code) or re.match(r"from\b.+\bimport\b", code):
        return "import"
    for kw in ("param", "behavior", "monitor", "require", "terminate"):
        if re.match(kw + r"\b", code):
            return kw
    if re.match(r"(scenario|def|class)\b", code):
        return "other"
    m = re.match(r"([A-Za-z_]\w*)\s*=\s*(.+)$", code)
    if not m:
        first = re.match(r"(new\s+)?([A-Za-z_][\w.]*)", code)
        if first and first.group(2).split(".")[-1] in ACTOR_CLASSES:
            return "actor"
        return "other"
    name, rhs = m.group(1), m.group(2).strip()
    first = re.match(r"(new\s+)?([A-Za-z_][\w.]*)", rhs)
    first_cls = first.group(2).split(".")[-1] if first else ""
    if name == "ego" or first_cls in ACTOR_CLASSES:
        return "actor"
    if GEOMETRY_RE.search(rhs) and not re.match(r"[-+]?[\d.]", rhs):
        return "geometry"
    return "constant"


def part_of(statement):
    kw = keyword_tag(statement["code"])
    if kw in DECISIVE:
        return kw
    default = SECTION_DEFAULT.get(statement["section"])
    if default is None:
        return kw
    if default == "actor":
        return "actor" if kw == "actor" else "other"
    if default in ("description", "map/model", "behavior"):
        return default if kw in ("constant", "geometry") else kw
    return default


# ---------------------------------------------------------------------
# ast helpers (work on Python 3.7 and newer)
# ---------------------------------------------------------------------

# Python 3.7 parses literals as ast.Num / ast.Str, 3.8+ as ast.Constant.
OLD_AST = sys.version_info < (3, 8)

def number(node):
    """Return the numeric value of a literal node, else None."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = number(node.operand)
        if v is None:
            return None
        return -v if isinstance(node.op, ast.USub) else v
    if OLD_AST:                                   # Python 3.7
        return node.n if isinstance(node, ast.Num) else None
    if isinstance(node, ast.Constant):            # Python 3.8+
        v = node.value
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return v
    return None


def string(node):
    if OLD_AST:                                   # Python 3.7
        return node.s if isinstance(node, ast.Str) else None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def func_name(call):
    f = call.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v)) if abs(v) < 1e15 else str(v)
    return str(v)


def analyse_rhs(node, known_names):
    """Describe the right-hand side of an assignment."""
    info = {"kind": "expression", "dist": "", "lo": None, "hi": None,
            "value": "", "items": "", "n_dist": 0, "depends_on": ""}

    # Distribution calls anywhere inside, plus 'OrientedPoint in region'
    dists = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and func_name(sub) in DIST_FUNCS:
            dists.append(sub)
    point_in = any(
        isinstance(sub, ast.Compare)
        and isinstance(sub.left, ast.Name)
        and sub.left.id in ("OrientedPoint", "Point")
        and any(isinstance(op, ast.In) for op in sub.ops)
        for sub in ast.walk(node))
    info["n_dist"] = len(dists) + (1 if point_in else 0)
    names = [func_name(d) for d in dists] + (["OrientedPoint in"] if point_in else [])
    info["dist"] = "+".join(names)

    # Bounds when there is exactly one numeric two-argument range
    info["eff_lo"] = info["eff_hi"] = None
    if len(dists) == 1 and func_name(dists[0]) in RANGE_FUNCS and len(dists[0].args) == 2:
        lo, hi = number(dists[0].args[0]), number(dists[0].args[1])
        if lo is not None and hi is not None:
            info["lo"], info["hi"] = lo, hi
            info["eff_lo"], info["eff_hi"] = effective_bounds(node, dists[0], lo, hi)
    if len(dists) == 1 and func_name(dists[0]) in ("Uniform", "Options", "Discrete", "VerifaiOptions"):
        vals = [number(a) if number(a) is not None else string(a) for a in dists[0].args]
        if dists[0].args and all(v is not None for v in vals):
            info["items"] = "|".join(fmt(v) for v in vals)

    # Dependencies: globalParameters.X and names defined in this template
    deps = []
    for sub in ast.walk(node):
        if (isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name)
                and sub.value.id == "globalParameters"):
            deps.append(sub.attr)
        elif isinstance(sub, ast.Name) and sub.id in known_names:
            deps.append(sub.id)
    info["depends_on"] = "|".join(OrderedDict.fromkeys(deps))

    # Kind of the top-level node
    if number(node) is not None:
        info["kind"], info["value"] = "fixed", fmt(number(node))
    elif string(node) is not None:
        info["kind"], info["value"] = "fixed", string(node)
    elif isinstance(node, (ast.List, ast.Tuple)) and node.elts and \
            all(number(e) is not None for e in node.elts):
        info["kind"] = "list"
        info["items"] = "|".join(fmt(number(e)) for e in node.elts)
        info["_values"] = [number(e) for e in node.elts]   # lo/hi set only if proven range
    elif isinstance(node, ast.Call) and func_name(node) == "localPath":
        info["kind"] = "map path"
        if node.args and string(node.args[0]) is not None:
            info["value"] = string(node.args[0])
    elif isinstance(node, ast.Call) and func_name(node) in DIST_FUNCS:
        info["kind"] = func_name(node)
    return info


def literal_node(value):
    if OLD_AST:
        return ast.Num(n=value)
    return ast.Constant(value=value)


def effective_bounds(node, dist_call, lo, hi):
    """Evaluate the expression with the distribution replaced by lo and hi.

    Works for expressions made of numbers and arithmetic only, e.g.
    2 * VerifaiRange(7, 10) -> (14, 20). Returns (None, None) when the
    expression contains names (dependencies) or anything else."""
    position = list(ast.walk(node)).index(dist_call)
    results = []
    for value in (lo, hi):
        tree = copy.deepcopy(node)
        target = list(ast.walk(tree))[position]

        class Replace(ast.NodeTransformer):
            def visit_Call(self, call):
                if call is target:
                    return ast.copy_location(literal_node(value), call)
                return self.generic_visit(call)

        tree = Replace().visit(tree)
        expr = ast.fix_missing_locations(ast.Expression(body=tree))
        try:
            v = eval(compile(expr, "<bounds>", "eval"), {"__builtins__": {}}, {})
        except Exception:
            return None, None
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            return None, None
        results.append(v)
    return min(results), max(results)


def literal_args(args_text):
    """Numeric arguments of a call written as text, e.g. '10, 20' -> [10, 20]."""
    try:
        values = ast.literal_eval("(" + args_text + ",)")
    except (ValueError, SyntaxError):
        return None
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        return list(values)
    return None


def fallback_rhs(rhs_code, known_names):
    """Token-level analysis for Scenic-only syntax that ast cannot parse."""
    info = {"kind": "scenic expression", "dist": "", "lo": None, "hi": None,
            "eff_lo": None, "eff_hi": None, "value": "", "items": "",
            "n_dist": 0, "depends_on": ""}
    calls = DIST_CALL_RE.findall(rhs_code)
    points = POINT_SAMPLE_RE.findall(rhs_code)
    names = [c[0] for c in calls] + ["{} {}".format(p[0], p[1]) for p in points]
    info["dist"] = "+".join(names)
    info["n_dist"] = len(names)
    if len(calls) == 1 and calls[0][0] in RANGE_FUNCS:
        args = literal_args(calls[0][1])
        if args and len(args) == 2:
            info["lo"], info["hi"] = args
    deps = re.findall(r"globalParameters\.(\w+)", rhs_code)
    deps += [t for t in re.findall(r"(?<![\w.])([A-Za-z_]\w*)", rhs_code) if t in known_names]
    info["depends_on"] = "|".join(OrderedDict.fromkeys(deps))
    return info


def split_top_level(code, sep=","):
    """Split on separators that are not inside brackets."""
    parts, depth, current = [], 0, []
    for ch in code:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == sep and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return parts


def list_index_use(name, statements, own_index):
    """How other statements use list NAME.

    Returns ({part: set of index strings, 'all' for un-indexed use},
             True if one require statement uses both NAME[0] and NAME[1])."""
    use, proven = {}, False
    idx_re = re.compile(r"(?<![\w.]){}\s*\[\s*(-?\d+)\s*\]".format(name))
    bare_re = re.compile(r"(?<![\w.]){}\b(?!\s*\[)".format(name))
    for i, st in enumerate(statements):
        if i == own_index:
            continue
        code = st["code"]
        if st["part"] in ("param", "constant") and "=" in code:
            code = code.split("=", 1)[1]
        found = set(idx_re.findall(code))
        if bare_re.search(code):
            found.add("all")
        if found:
            use.setdefault(st["part"], set()).update(found)
        if st["part"] == "require" and {"0", "1"} <= found:
            proven = True
    return use, proven


def references(name, is_param, statements, own_index):
    """Count statements per part that reference `name`, excluding itself."""
    if is_param:
        pat = re.compile(r"globalParameters\.{}\b|(?<![\w.]){}\b".format(name, name))
    else:
        pat = re.compile(r"(?<![\w.]){}\b".format(name))
    counts, requires = Counter(), []
    for i, st in enumerate(statements):
        if i == own_index:
            continue
        code = st["code"]
        if st["part"] == "param" or st["part"] == "constant":
            code = code.split("=", 1)[1] if "=" in code else code   # RHS only
        if pat.search(code):
            counts[st["part"]] += 1
            if st["part"] == "require":
                requires.append(re.sub(r"\s+", " ", " ".join(l.strip() for l in st["lines"])))
    return counts, " || ".join(requires)


# ---------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------

def extract(tid, text):
    statements = split_statements(text)
    for st in statements:
        st["part"] = part_of(st)
        m = ASSIGN_RE.match(st["code"])
        st["name"] = m.group(2) if m else None
        st["is_param"] = bool(m and m.group(1))

    known = {st["name"] for st in statements if st["name"]}
    rows, literals, inline_dists = [], [], []

    for i, st in enumerate(statements):
        part = st["part"]

        # Numbers written directly in non-assignment statements
        if part in ("actor", "behavior", "require", "terminate", "geometry"):
            code = re.sub(r"\[[^\]]*\]", " ", st["code"])          # skip indexes
            # Numbers inside distribution calls are distribution arguments,
            # recorded in parameters.csv or inline_distributions.csv, not here.
            code = DIST_CALL_RE.sub(lambda m: m.group(1) + "()", code)
            clauses = split_top_level(code) if part == "actor" else [code]
            for clause in clauses:
                for num in NUMBER_RE.findall(clause):
                    literals.append({
                        "template_id": tid, "part": part,
                        "statement": st["name"] or st["code"].split()[0],
                        "value": num, "context": clause.strip()[:120]})

        # Distribution calls written directly in non-assignment statements
        if part in ("actor", "behavior", "require", "terminate"):
            clauses = split_top_level(st["code"]) if part == "actor" else [st["code"]]
            for clause in clauses:
                for dist, args_text in DIST_CALL_RE.findall(clause):
                    args = literal_args(args_text)
                    lo = hi = None
                    if dist in RANGE_FUNCS and args and len(args) == 2:
                        lo, hi = args
                    inline_dists.append({
                        "template_id": tid, "part": part,
                        "statement": st["name"] or st["code"].split()[0],
                        "dist": dist, "args": args_text.strip(), "lo": lo, "hi": hi,
                        "depends_on": "|".join(OrderedDict.fromkeys(
                            re.findall(r"globalParameters\.(\w+)", args_text))),
                        "context": clause.strip()[:120]})

        if part not in ("map/model", "param", "constant", "geometry") or not st["name"]:
            continue

        raw = re.sub(r"\s+", " ", " ".join(l.strip() for l in st["lines"]))
        source = re.sub(r"^param\s+", "", st["source"].lstrip())
        row = {"template_id": tid, "section": st["section"] or "",
               "part": part, "name": st["name"], "is_param": st["is_param"],
               "raw": raw, "parse_method": "ast"}
        try:
            tree = ast.parse(source)
            node = tree.body[0].value
            row.update(analyse_rhs(node, known - {st["name"]}))
        except (SyntaxError, IndexError, AttributeError):
            rhs_code = st["code"].split("=", 1)[1]
            row.update(fallback_rhs(rhs_code, known - {st["name"]}))
            row["parse_method"] = "fallback"

        counts, req_text = references(st["name"], st["is_param"], statements, i)
        for p in PART_COLUMNS:
            row["used_in_" + p] = counts.get(p, 0)
        row["require_text"] = req_text

        # Role of a numeric list, decided only by how it is used:
        #   range       one `require` uses both NAME[0] and NAME[1]
        #               -> lo/hi as written, eff_lo/eff_hi ordered
        #   value pair  used, but never as both bounds of one require
        #               (e.g. thresholds in a behavior, or only NAME[0])
        #   unused      referenced nowhere
        row["list_role"] = row["list_index_use"] = ""
        if row["kind"] == "list":
            use, proven = list_index_use(st["name"], statements, i)
            row["list_index_use"] = "; ".join(
                "{}:{}".format(p, ",".join(sorted(ix))) for p, ix in sorted(use.items()))
            values = row.get("_values") or []
            if proven and len(values) == 2:
                row["list_role"] = "range"
                row["lo"], row["hi"] = values
                row["eff_lo"], row["eff_hi"] = min(values), max(values)
            elif use:
                row["list_role"] = "value pair"
            else:
                row["list_role"] = "unused"
        rows.append(row)
    return rows, literals, inline_dists


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k)) if isinstance(r.get(k), float) else r.get(k) for k in fields})


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    if not DATA_DIR.is_dir():
        raise SystemExit("Data directory not found: {}".format(DATA_DIR))
    files = {int(p.stem): p for p in DATA_DIR.rglob("*.scenic") if p.stem.isdigit()}

    rows, literals, inline_dists = [], [], []
    for tid in sorted(files):
        r, l, d = extract(tid, files[tid].read_text(encoding="utf-8"))
        rows.extend(r)
        literals.extend(l)
        inline_dists.extend(d)

    fields = ["template_id", "section", "part", "name", "is_param", "raw", "kind",
              "dist", "lo", "hi", "eff_lo", "eff_hi", "value", "items", "n_dist",
              "depends_on"] + \
             ["used_in_" + p for p in PART_COLUMNS] + ["require_text", "list_role", "list_index_use", "parse_method"]
    write_csv(OUT_PARAMS, rows, fields)
    write_csv(OUT_LITERALS, literals, ["template_id", "part", "statement", "value", "context"])
    write_csv(OUT_INLINE_DISTS, inline_dists, ["template_id", "part", "statement", "dist",
                                               "args", "lo", "hi", "depends_on", "context"])

    # ---------------- Summary ----------------
    line = "=" * 78
    print(line)
    print("STEP 3 - PARAMETER EXTRACTION")
    print(line)
    print("Templates processed:           {}".format(len(files)))
    print("Rows in parameters.csv:        {}".format(len(rows)))
    print("Rows in inline_literals.csv:   {}".format(len(literals)))
    print("Rows in inline_distributions.csv: {}".format(len(inline_dists)))
    fallback = [r for r in rows if r["parse_method"] == "fallback"]
    print("Parsed with ast: {}, with Scenic fallback: {}".format(
        len(rows) - len(fallback), len(fallback)))
    for r in fallback:
        print("   template {:>3} {:<15} dist={:<22} depends_on={:<15} {}".format(
            r["template_id"], r["name"], r["dist"] or "-", r["depends_on"] or "-", r["raw"][:55]))

    print("\nROWS BY PART AND KIND")
    kinds = sorted({r["kind"] for r in rows})
    parts = ["map/model", "param", "constant", "geometry"]
    print("{:<16}".format("kind") + "".join("{:>11}".format(p) for p in parts))
    for k in kinds:
        print("{:<16}".format(k) + "".join(
            "{:>11}".format(sum(1 for r in rows if r["kind"] == k and r["part"] == p))
            for p in parts))

    print("\nDISTRIBUTION FUNCTIONS USED (all parts)")
    dist_counter = Counter()
    for r in rows:
        for d in r["dist"].split("+") if r["dist"] else []:
            dist_counter[(d, r["part"])] += 1
    for (d, p), n in sorted(dist_counter.items()):
        print("  {:<20} in {:<9} {:>4}".format(d, p, n))

    per_t = Counter(r["template_id"] for r in rows if r["part"] == "param")
    counts = [per_t.get(t, 0) for t in files]
    print("\nSAMPLED PARAMS PER TEMPLATE (param lines, map excluded)")
    print("  min {}, median {}, max {}, templates with none: {}".format(
        min(counts), statistics.median(counts), max(counts),
        sorted(t for t in files if per_t.get(t, 0) == 0) or "none"))

    print("\nPARAM NAMES (templates using each)")
    names = Counter(r["name"] for r in rows if r["part"] == "param")
    print("  {} distinct: ".format(len(names)) +
          ", ".join("{} ({})".format(n, c) for n, c in names.most_common()))

    print("\nCONSTANT NAMES (templates using each)")
    cnames = Counter(r["name"] for r in rows if r["part"] == "constant")
    print("  {} distinct: ".format(len(cnames)) +
          ", ".join("{} ({})".format(n, c) for n, c in cnames.most_common()))

    dep = [r for r in rows if r["part"] == "param" and r["depends_on"]]
    print("\nPARAMS THAT DEPEND ON OTHER VALUES: {}".format(len(dep)))
    for r in dep[:15]:
        print("  template {} {} <- {} : {}".format(r["template_id"], r["name"], r["depends_on"], r["raw"][:60]))
    if len(dep) > 15:
        print("  ... ({} more in parameters.csv)".format(len(dep) - 15))

    scaled = [r for r in rows if r["eff_lo"] is not None and r["kind"] not in ("list",)
              and (r["eff_lo"], r["eff_hi"]) != (min(r["lo"], r["hi"]), max(r["lo"], r["hi"]))]
    print("\nEXPRESSIONS WHOSE SAMPLED RANGE DIFFERS FROM THE WRITTEN BOUNDS: {}".format(len(scaled)))
    for r in scaled:
        print("  template {} {}: written {}..{}, sampled {}..{}  ({})".format(
            r["template_id"], r["name"], fmt(r["lo"]), fmt(r["hi"]),
            fmt(r["eff_lo"]), fmt(r["eff_hi"]), r["raw"][:50]))

    print("\nSAMPLED VALUES NOT EXPOSED AS A param")
    hidden_const = [r for r in rows if r["part"] == "constant" and r["n_dist"]]
    hidden_geo = [r for r in rows if r["part"] == "geometry"
                  and RANGE_FUNCS & set(r["dist"].split("+"))]
    print("  distributions in constants (no `param` keyword): {}".format(len(hidden_const)))
    for r in hidden_const:
        print("     template {} {}".format(r["template_id"], r["raw"][:60]))
    print("  numeric range distributions in spatial statements: {}".format(len(hidden_geo)))
    for r in hidden_geo:
        print("     template {} {}".format(r["template_id"], r["raw"][:60]))
    print("  distributions inside actors/behaviors/requires/terminate: {}".format(len(inline_dists)))
    for r in inline_dists:
        print("     template {} [{}] {}({})  {}".format(
            r["template_id"], r["part"], r["dist"], r["args"], r["context"][:55]))

    lists = [r for r in rows if r["kind"] == "list"]
    print("\nNUMERIC LIST CONSTANTS: {}".format(len(lists)))
    print("  names: " + ", ".join("{} ({})".format(n, c) for n, c in
                                  Counter(r["name"] for r in lists).most_common()))
    reversed_ranges = [r for r in lists if r["list_role"] == "range" and r["lo"] > r["hi"]]
    print("  proven ranges with first value > second: {}".format(len(reversed_ranges)))
    partial = [r for r in lists if r["list_role"] != "range" and "require" in r["list_index_use"]]
    print("  used in a require but not as a full range: {}".format(len(partial)))
    for r in partial:
        print("     template {} {} = [{}]  ({})".format(
            r["template_id"], r["name"], r["items"].replace("|", ", "), r["list_index_use"]))
    for role in ("range", "value pair", "unused"):
        names = Counter(r["name"] for r in lists if r["list_role"] == role)
        print("    {:<11} {:>4}: {}".format(role, sum(names.values()), ", ".join(
            "{} ({})".format(n, c) for n, c in names.most_common()) or "-"))

    unused = [r for r in rows if r["part"] in ("param", "constant")
              and sum(r["used_in_" + p] for p in PART_COLUMNS) == 0]
    print("\nPARAMS/CONSTANTS NEVER REFERENCED: {}".format(len(unused)))
    for r in unused[:15]:
        print("  template {} {} = {}".format(r["template_id"], r["name"], r["raw"][:50]))

    print("\nINLINE LITERALS BY PART: " + ", ".join(
        "{} {}".format(p, n) for p, n in Counter(l["part"] for l in literals).most_common()))

    # ---------------- Hand-check output ----------------
    def show(r):
        used = ",".join("{}{}".format(p[:3], r["used_in_" + p]) for p in PART_COLUMNS if r["used_in_" + p])
        extra = r["value"] or r["items"] or ("{}..{}".format(fmt(r["lo"]), fmt(r["hi"])) if r["lo"] is not None else "")
        print("  {:>3} {:<9} {:<20} {:<13} {:<16} {:<18} {}".format(
            r["template_id"], r["part"], r["name"][:20], r["kind"][:13],
            extra[:16], ("<-" + r["depends_on"])[:18] if r["depends_on"] else "", used))

    print("\n" + line)
    print("HAND CHECK: templates {} (compare with the Step 2 listings)".format(CHECK_IDS))
    print(line)
    print("  {:>3} {:<9} {:<20} {:<13} {:<16} {:<18} {}".format(
        "id", "part", "name", "kind", "value/range", "depends_on", "used in"))
    for tid in CHECK_IDS:
        for r in rows:
            if r["template_id"] == tid:
                show(r)
        print()

    print(line)
    print("HAND CHECK: {} random rows (seed {})".format(N_RANDOM_CHECK, RANDOM_SEED))
    print(line)
    rng = random.Random(RANDOM_SEED)
    for r in rng.sample(rows, min(N_RANDOM_CHECK, len(rows))):
        show(r)
        print("        raw: {}".format(r["raw"][:100]))

    print("\nWritten: {} and {}".format(OUT_PARAMS, OUT_LITERALS))


if __name__ == "__main__":
    main()