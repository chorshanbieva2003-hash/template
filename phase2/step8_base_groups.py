"""
Step 8 - Base-scenario grouping.


"""

import csv
import difflib
import re
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DATA_DIR = Path(r"C:\Users\chors\Desktop\template\scenarios\data")
IN_PROFILES = Path("template_profiles.csv")
IN_ISSUES = Path("quality_issues.csv")
MAPPING_FILE = Path("base_mapping.csv")        # optional, not required
OUT_GROUPS = Path("base_groups.csv")
OUT_SWEEP = Path("cut_sweep.csv")
FIG_DIR = Path("figures")

CUT_MIN, CUT_MAX, CUT_STEP = 0.70, 0.99, 0.01
NEAR_DUP = 0.90          # Step 5 near-duplicate threshold (check D3)
TAB_SIZE = 4
NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")


# ---------------------------------------------------------------------
# Similarity
# ---------------------------------------------------------------------

def skeleton(text):
    out = []
    for raw in text.splitlines():
        line = raw.expandtabs(TAB_SIZE).rstrip()
        s = line.strip()
        if not s or s.startswith("#") or re.match(r"description\s*=", s):
            continue
        out.append(re.sub(r"\s+", " ", s))
    return out


def tokens(lines):
    text = NUMBER_RE.sub("N", " \n ".join(lines))
    return re.findall(r"[A-Za-z_]\w*|\S", text)


def similarity_matrix(ids, toks):
    n = len(ids)
    sim = [[1.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            r = difflib.SequenceMatcher(None, toks[ids[i]], toks[ids[j]], autojunk=False).ratio()
            sim[i][j] = sim[j][i] = r
    return sim


# ---------------------------------------------------------------------
# Average-linkage clustering
# ---------------------------------------------------------------------

def upgma(sim):
    """Return the merge list [(height, members_a, members_b)], highest first."""
    clusters = {i: [i] for i in range(len(sim))}
    avg = {}
    keys = sorted(clusters)
    for a in keys:
        for b in keys:
            if a < b:
                avg[(a, b)] = sim[a][b]
    merges = []
    next_id = len(sim)
    while len(clusters) > 1:
        (a, b), h = max(avg.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
        ma, mb = clusters.pop(a), clusters.pop(b)
        merges.append((h, ma, mb))
        new = ma + mb
        for k in list(avg):
            if a in k or b in k:
                del avg[k]
        for c, mc in clusters.items():
            total = sum(sim[x][y] for x in new for y in mc)
            avg[(min(c, next_id), max(c, next_id))] = total / (len(new) * len(mc))
        clusters[next_id] = new
        next_id += 1
    return merges


def cut(n, merges, threshold):
    """Groups formed by all merges with average similarity >= threshold."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for h, ma, mb in merges:
        if h >= threshold - 1e-12:
            parent[find(ma[0])] = find(mb[0])
            for x in ma + mb:
                parent[find(x)] = find(ma[0])
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return list(groups.values())


def silhouette(sim, groups):
    label = {}
    for g, members in enumerate(groups):
        for i in members:
            label[i] = g
    scores = []
    for i in range(len(sim)):
        own = groups[label[i]]
        if len(own) == 1:
            scores.append(0.0)
            continue
        a = sum(1 - sim[i][j] for j in own if j != i) / (len(own) - 1)
        b = min(sum(1 - sim[i][j] for j in g) / len(g)
                for k, g in enumerate(groups) if k != label[i])
        scores.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return sum(scores) / len(scores)


def leakage(sim, groups):
    """Highest similarity between two templates in different groups."""
    label = {i: k for k, g in enumerate(groups) for i in g}
    best = (0.0, None, None)
    n = len(sim)
    for i in range(n):
        for j in range(i + 1, n):
            if label[i] != label[j] and sim[i][j] > best[0]:
                best = (sim[i][j], i, j)
    return best


def adjusted_rand(a, b):
    """Adjusted Rand index of two labelings (dicts item -> label)."""
    items = sorted(set(a) & set(b))
    n = len(items)
    comb = lambda x: x * (x - 1) / 2.0
    cont = Counter((a[i], b[i]) for i in items)
    sa = Counter(a[i] for i in items)
    sb = Counter(b[i] for i in items)
    index = sum(comb(v) for v in cont.values())
    ea, eb = sum(comb(v) for v in sa.values()), sum(comb(v) for v in sb.values())
    expected = ea * eb / comb(n) if n > 1 else 0
    maximum = (ea + eb) / 2.0
    return (index - expected) / (maximum - expected) if maximum != expected else 1.0


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    if not DATA_DIR.is_dir():
        raise SystemExit("Data directory not found: {}".format(DATA_DIR))
    for p in (IN_PROFILES, IN_ISSUES):
        if not p.exists():
            raise SystemExit("Missing {} (run from the phase2 folder)".format(p))
    files = {int(p.stem): p for p in DATA_DIR.rglob("*.scenic") if p.stem.isdigit()}
    ids = sorted(files)
    toks = {t: tokens(skeleton(files[t].read_text(encoding="utf-8"))) for t in ids}
    profiles = {int(r["template_id"]): r for r in read_csv(IN_PROFILES)}
    d2_pairs = set()
    for r in read_csv(IN_ISSUES):
        if r["check_id"] == "D2":
            for other in re.findall(r"\d+", r["detail"].split("except")[0]):
                d2_pairs.add(tuple(sorted((int(r["template_id"]), int(other)))))

    print("Computing {} pairwise similarities ...".format(len(ids) * (len(ids) - 1) // 2))
    sim = similarity_matrix(ids, toks)
    merges = upgma(sim)

    # ---- sweep ----
    sweep = []
    steps = int(round((CUT_MAX - CUT_MIN) / CUT_STEP))
    for k in range(steps + 1):
        t = round(CUT_MIN + k * CUT_STEP, 4)
        groups = cut(len(ids), merges, t)
        if 1 < len(groups) < len(ids):
            leak = leakage(sim, groups)
            sweep.append({"cut": t, "groups": len(groups),
                          "largest": max(len(g) for g in groups),
                          "singletons": sum(1 for g in groups if len(g) == 1),
                          "silhouette": silhouette(sim, groups),
                          "max_between_similarity": leak[0]})
    heights = sorted((h for h, _, _ in merges), reverse=True)
    gaps = [(heights[k] - heights[k + 1], (heights[k] + heights[k + 1]) / 2.0, heights[k], heights[k + 1])
            for k in range(len(heights) - 1)
            if CUT_MIN <= (heights[k] + heights[k + 1]) / 2.0 <= CUT_MAX]
    gap, gap_cut, above, below = max(gaps)
    safe = [r for r in sweep if r["max_between_similarity"] < NEAR_DUP]
    if not safe:
        raise SystemExit("No cut in [{}, {}] keeps all near-duplicate pairs together".format(CUT_MIN, CUT_MAX))
    best = max(safe, key=lambda r: r["cut"])
    cut_value = best["cut"]
    groups = cut(len(ids), merges, cut_value)
    gap_groups = cut(len(ids), merges, gap_cut)
    canon = lambda gs: sorted(sorted(g) for g in gs)
    same_partition = canon(groups) == canon(gap_groups)
    groups.sort(key=lambda g: (-len(g), min(ids[i] for i in g)))
    leak = leakage(sim, groups)
    label = {}
    for k, g in enumerate(groups, 1):
        for i in g:
            label[ids[i]] = "G{:02d}".format(k)

    # ---- per-template rows ----
    idx = {t: i for i, t in enumerate(ids)}
    rows = []
    for t in ids:
        i = idx[t]
        inside = [(sim[i][j], ids[j]) for j in range(len(ids)) if j != i and label[ids[j]] == label[t]]
        outside = [(sim[i][j], ids[j]) for j in range(len(ids)) if label[ids[j]] != label[t]]
        bi = max(inside) if inside else (None, None)
        bo = max(outside)
        p = profiles.get(t, {})
        rows.append({"template_id": t, "group": label[t],
                     "group_size": sum(1 for x in label.values() if x == label[t]),
                     "nearest_in_group": bi[1] if bi[1] is not None else "",
                     "sim_in_group": "{:.4f}".format(bi[0]) if bi[0] is not None else "",
                     "nearest_outside": bo[1], "sim_outside": "{:.4f}".format(bo[0]),
                     "road_context": p.get("road_context", ""), "ego_maneuver": p.get("ego_maneuver", ""),
                     "actor_mix": p.get("actor_mix", ""), "description": p.get("description", "")})
    with OUT_GROUPS.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with OUT_SWEEP.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep[0]))
        w.writeheader()
        for r in sweep:
            w.writerow({k: ("{:.4f}".format(v) if isinstance(v, float) else v) for k, v in r.items()})

    # ---- printout ----
    line = "=" * 92
    print(line)
    print("STEP 8 - BASE-SCENARIO GROUPING  (average linkage, finest cut that splits no near-duplicate)")
    print(line)
    print("{:>6} {:>7} {:>8} {:>11} {:>11} {:>22}".format(
        "cut", "groups", "largest", "singletons", "silhouette", "max between-group sim"))
    for r in sweep:
        mark = "  <- selected" if r is best else ""
        print("{:>6.2f} {:>7} {:>8} {:>11} {:>11.4f} {:>22.4f}{}".format(
            r["cut"], r["groups"], r["largest"], r["singletons"], r["silhouette"],
            r["max_between_similarity"], mark))

    sizes = Counter(len(g) for g in groups)
    print("\nSELECTED (finest leakage-safe): cut {:.2f} -> {} groups, silhouette {:.4f}".format(
        cut_value, len(groups), best["silhouette"]))
    print("  most similar between-group pair {:.4f} < near-duplicate threshold {:.2f};".format(
        best["max_between_similarity"], NEAR_DUP))
    finer = [r for r in sweep if r["cut"] > cut_value]
    if finer:
        print("  next finer cut {:.2f} would split a pair with similarity {:.4f}".format(
            finer[0]["cut"], finer[0]["max_between_similarity"]))
    print("CORROBORATION (largest gap): levels drop {:.4f} -> {:.4f} (gap {:.4f}), cut {:.4f}, {} groups;"
          " same partition: {}".format(above, below, gap, gap_cut, len(gap_groups),
                                       "YES" if same_partition else "NO"))
    top = sorted(gaps, reverse=True)[:5]
    print("  five largest gaps in range: " + ", ".join(
        "{:.4f} at {:.3f}".format(g, c) for g, c, _, _ in top))
    print("  group sizes: " + ", ".join("{} x{}".format(s, n) for s, n in sorted(sizes.items(), reverse=True)))

    within = [sim[i][j] for g in groups for a, i in enumerate(g) for j in g[a + 1:]]
    leak = leakage(sim, groups)
    print("\nLEAKAGE CHECK")
    print("  similarity inside groups (all pairs): min {:.4f}, median {:.4f}".format(
        min(within), sorted(within)[len(within) // 2]) if within else "  no multi-member groups")
    print("  most similar pair in DIFFERENT groups: templates {} and {} ({:.4f}; groups {} / {})".format(
        ids[leak[1]], ids[leak[2]], leak[0], label[ids[leak[1]]], label[ids[leak[2]]]))
    cross = sorted(((sim[i][j], ids[i], ids[j]) for i in range(len(ids)) for j in range(i + 1, len(ids))
                    if label[ids[i]] != label[ids[j]]), reverse=True)[:8]
    print("  top cross-group pairs: " + ", ".join("{}-{} {:.3f}".format(a, b, s) for s, a, b in cross))

    print("\nGROUPS (members, shared profile, one description per distinct text)")
    for k, g in enumerate(groups, 1):
        members = sorted(ids[i] for i in g)
        prof = [profiles.get(t, {}) for t in members]

        def summary(key):
            c = Counter(p.get(key, "?") for p in prof)
            return " | ".join("{} {}".format(v, n) if len(c) > 1 else v for v, n in c.most_common())
        inner = [sim[i][j] for a, i in enumerate(g) for j in g[a + 1:]]
        print("\nG{:02d}  n={:<3} min sim {}  templates {}".format(
            k, len(members), "{:.3f}".format(min(inner)) if inner else "  -  ", members))
        print("     road: {}   maneuver: {}   actors: {}".format(
            summary("road_context"), summary("ego_maneuver"), summary("actor_mix")))
        seen = set()
        for t in members:
            d = profiles.get(t, {}).get("description", "")
            if d and d not in seen:
                seen.add(d)
                print("       t{:<4} {}".format(t, d[:100]))

    if MAPPING_FILE.exists():
        mapping = {int(r["template_id"]): r["base"] for r in read_csv(MAPPING_FILE)}
        print("\nAGREEMENT WITH {}: adjusted Rand index {:.3f} over {} templates".format(
            MAPPING_FILE, adjusted_rand(label, mapping), len(set(label) & set(mapping))))

    print("\n" + line)
    print("CHECKS")
    print(line)
    checks = []

    def check(ok, text):
        checks.append(ok)
        print("{} {}".format("PASS" if ok else "FAIL", text))

    check(len(label) == len(ids) == len(files), "every template has exactly one group ({})".format(len(label)))
    check(all(label[a] == label[b] for a, b in d2_pairs),
          "identical-code pairs share a group: {}".format(sorted(d2_pairs) or "none in Step 5"))
    check(all(0 <= sim[i][j] <= 1 and sim[i][j] == sim[j][i] for i in range(len(ids)) for j in range(len(ids))),
          "similarity matrix symmetric and within [0, 1]")
    check(all(h1 >= h2 - 1e-12 for (h1, _, _), (h2, _, _) in zip(merges, merges[1:])),
          "average-linkage merge heights never increase")
    check(best["silhouette"] > 0, "selected grouping has positive silhouette ({:.4f})".format(best["silhouette"]))
    check(leak[0] < NEAR_DUP, "no near-duplicate pair (>= {:.2f}) is split across groups "
          "(most similar between-group pair {:.4f})".format(NEAR_DUP, leak[0]))
    print("{}/{} checks passed".format(sum(checks), len(checks)))

    # ---- figures ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        FIG_DIR.mkdir(exist_ok=True)
        fig, ax1 = plt.subplots(figsize=(9, 4.5))
        cuts = [r["cut"] for r in sweep]
        ax1.plot(cuts, [r["silhouette"] for r in sweep], "o-", color="tab:blue", label="silhouette")
        ax1.axvline(best["cut"], color="gray", ls="--")
        ax1.plot(cuts, [r["max_between_similarity"] for r in sweep], "^-", color="tab:red",
                 label="max between-group sim")
        ax1.axhline(NEAR_DUP, color="tab:red", ls=":", lw=0.8)
        ax1.set_xlabel("cut (average similarity needed to merge)")
        ax1.set_ylabel("silhouette (blue) / max between-group similarity (red)")
        ax2 = ax1.twinx()
        ax2.plot(cuts, [r["groups"] for r in sweep], "s-", color="tab:orange", label="groups")
        ax2.set_ylabel("number of groups", color="tab:orange")
        ax1.set_title("Cut sweep (selected {:.2f}: finest cut splitting no pair >= {:.2f}; {} groups)".format(
            best["cut"], NEAR_DUP, len(groups)))
        fig.tight_layout()
        fig.savefig(str(FIG_DIR / "grouping_cut_sweep.png"), dpi=130)
        plt.close(fig)

        order = [i for g in groups for i in sorted(g, key=lambda x: ids[x])]
        mat = [[sim[i][j] for j in order] for i in order]
        fig, ax = plt.subplots(figsize=(9, 8))
        im = ax.imshow(mat, cmap="viridis", vmin=0.4, vmax=1)
        pos = 0
        for g in groups:
            ax.add_patch(plt.Rectangle((pos - 0.5, pos - 0.5), len(g), len(g),
                                       fill=False, edgecolor="red", lw=0.8))
            pos += len(g)
        ax.set_title("Template similarity, ordered by group (red boxes = groups)")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        fig.savefig(str(FIG_DIR / "grouping_similarity_matrix.png"), dpi=130)
        plt.close(fig)
        print("\nWritten: {}, {}, 2 figures in {}/".format(OUT_GROUPS, OUT_SWEEP, FIG_DIR))
    except ImportError:
        print("\nWritten: {}, {} (matplotlib not installed: figures skipped)".format(OUT_GROUPS, OUT_SWEEP))


if __name__ == "__main__":
    main()