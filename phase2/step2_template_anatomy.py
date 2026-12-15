"""
Step 2 - Anatomy of representative Scenic templates.


"""

import re
from collections import Counter, OrderedDict
from pathlib import Path

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DATA_DIR = Path(r"C:\Users\chors\Desktop\template\scenarios\data")

# Empty -> shortest, middle-ranked and longest template by code lines.
# Or choose manually, e.g. CHOSEN = [64, 33, 5]
CHOSEN = []

TAB_SIZE = 4  # only used for display and indentation detection

EXPECTED_SECTIONS = [
    "DESCRIPTION",
    "MAP AND MODEL",
    "CONSTANTS",
    "AGENT BEHAVIORS",
    "SPATIAL RELATIONS",
    "SCENARIO SPECIFICATION",
]

PART_ORDER = [
    "description", "map/model", "import", "constant", "param",
    "behavior", "monitor", "geometry", "actor", "require",
    "terminate", "other",
]

ACTOR_CLASSES = {
    "Car", "NPCCar", "Truck", "Bus", "Motorcycle", "Bicycle", "Pedestrian",
    "Object", "Prop", "Trash", "Debris", "Cone", "Barrier", "VendingMachine",
    "Chair", "Bench", "Box", "Case", "Iron", "Kiosk", "Advertisement",
    "Garbage", "Container", "Table", "Barrel", "PlasticBag", "CreasedBox",
    "TrafficLight",
}

# No \b boundaries: Scenic names are camelCase (startLane, laneToRight).
GEOMETRY_RE = re.compile(
    r"OrientedPoint|Point|lane|intersection|road|curb|sidewalk|crossing|"
    r"spot|maneuver|trajectory|centerline|network\.",
    re.IGNORECASE,
)

HEADER_RE = re.compile(r"^#\s*([A-Za-z][A-Za-z /&-]*?)\s*#\s*$")
BANNER_RE = re.compile(r"^#{5,}\s*$")


# ---------------------------------------------------------------------
# Low-level text helpers
# ---------------------------------------------------------------------

def scan_code(line):
    """Return (code_without_strings_and_comment, bracket_delta).

    String contents are replaced by spaces and an inline '#' comment is
    cut off, so neither brackets nor keywords inside them are counted.
    """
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


def code_lines(text):
    return [l for l in text.splitlines() if is_code(l)]


# ---------------------------------------------------------------------
# Splitting a template into sections and statements
# ---------------------------------------------------------------------

def split_statements(text):
    """Group physical lines into logical top-level statements.

    A new statement starts at a non-indented code line when no bracket
    is open. Everything after it (indented lines, bracket continuations,
    'with ...' specifier lines, behavior bodies) belongs to it.

    Returns:
        lines:      list of (statement_index or None, raw_line)
        statements: list of dicts {section, lines, code}
        sections:   section names in order of appearance
    """
    lines, statements, sections = [], [], []
    section, depth, current = None, 0, None

    for raw in text.splitlines():
        line = raw.rstrip("\r\n")
        stripped = line.strip()

        if not is_code(line):
            m = HEADER_RE.match(stripped)
            if m and not BANNER_RE.match(stripped):
                section = re.sub(r"\s+", " ", m.group(1).strip().upper())
                sections.append(section)
            lines.append((None, line))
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
        lines.append((current, line))

    for st in statements:
        st["code"] = re.sub(r"\s+", " ", st["code"]).strip()
    return lines, statements, sections


# ---------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------

def keyword_tag(code):
    """Classify a statement from its own text (strings already blanked)."""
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


SECTION_DEFAULT = {
    "DESCRIPTION": "description",
    "MAP AND MODEL": "map/model",
    "CONSTANTS": "constant",
    "AGENT BEHAVIORS": "behavior",
    "SPATIAL RELATIONS": "geometry",
    "SCENARIO SPECIFICATION": "actor",
}

# Keywords that always decide the part, whatever the section.
DECISIVE = {"description", "map/model", "import", "param", "behavior",
            "monitor", "require", "terminate"}


def section_tag(statement):
    kw = keyword_tag(statement["code"])
    if kw in DECISIVE:
        return kw
    default = SECTION_DEFAULT.get(statement["section"])
    if default is None:               # no or unknown header: fall back
        return kw
    if default == "actor":            # scenario section: only real objects
        return "actor" if kw == "actor" else "other"
    if default in ("description", "map/model", "behavior"):
        return default if kw in ("constant", "geometry") else kw
    return default                    # constant / geometry by section


# ---------------------------------------------------------------------
# Loading and selection
# ---------------------------------------------------------------------

def load_templates(data_dir):
    texts = {}
    for path in sorted(data_dir.rglob("*.scenic")):
        if not path.stem.isdigit():
            continue
        tid = int(path.stem)
        if tid in texts:
            raise ValueError("Duplicate template ID {}: {}".format(tid, path))
        texts[tid] = path.read_text(encoding="utf-8")
    return texts


def choose_templates(texts):
    if CHOSEN:
        missing = [t for t in CHOSEN if t not in texts]
        if missing:
            raise ValueError("Chosen IDs not found: {}".format(missing))
        return list(CHOSEN)
    by_size = sorted(texts, key=lambda t: (len(code_lines(texts[t])), t))
    return [by_size[0], by_size[len(by_size) // 2], by_size[-1]]


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    if not DATA_DIR.is_dir():
        raise SystemExit("Data directory not found: {}".format(DATA_DIR))
    texts = load_templates(DATA_DIR)
    if not texts:
        raise SystemExit("No numerically named .scenic files in {}".format(DATA_DIR))

    chosen = choose_templates(texts)
    summary = OrderedDict()
    disagreements = []

    for tid in chosen:
        lines, statements, _ = split_statements(texts[tid])
        tags = [section_tag(st) for st in statements]

        print("=" * 78)
        print("TEMPLATE {}  ({} code lines, {} statements)".format(
            tid, len(code_lines(texts[tid])), len(statements)))
        print("=" * 78)
        for idx, line in lines:
            tag = tags[idx] if idx is not None else ""
            print("{:<12}| {}".format(tag, line.expandtabs(TAB_SIZE)))
        print()

        summary[tid] = Counter(tags)
        for st, tag in zip(statements, tags):
            kw = keyword_tag(st["code"])
            if kw != tag:
                disagreements.append((tid, st["section"], tag, kw, st["lines"][0].strip()))

    # Part counts
    print("=" * 78)
    print("PART COUNTS (top-level statements per part)")
    print("{:<13}".format("part") + "".join("{:>8}".format(t) for t in summary))
    for part in PART_ORDER:
        print("{:<13}".format(part) +
              "".join("{:>8}".format(summary[t].get(part, 0)) for t in summary))
    print("{:<13}".format("TOTAL") +
          "".join("{:>8}".format(sum(summary[t].values())) for t in summary))

    # Cross-check between the two methods
    print()
    print("=" * 78)
    print("CROSS-CHECK: section tag vs keyword-only tag")
    if not disagreements:
        print("All statements agree.")
    for tid, sec, tag, kw, first in disagreements:
        print("  template {} [{}] section={} keyword={} : {}".format(
            tid, sec, tag, kw, first[:70]))

    # Section layout over all templates
    print()
    print("=" * 78)
    print("SECTION LAYOUT OVER ALL {} TEMPLATES".format(len(texts)))
    deviating = []
    for tid in sorted(texts):
        _, statements, sections = split_statements(texts[tid])
        before_header = sum(1 for st in statements if st["section"] is None)
        if sections != EXPECTED_SECTIONS or before_header:
            deviating.append((tid, sections, before_header))
    print("Expected order: " + " > ".join(EXPECTED_SECTIONS))
    print("Templates with exactly this layout: {}/{}".format(
        len(texts) - len(deviating), len(texts)))
    for tid, sections, before in deviating:
        print("  template {}: {}{}".format(
            tid, " > ".join(sections) or "(no headers)",
            "  [{} statement(s) before first header]".format(before) if before else ""))


if __name__ == "__main__":
    main()