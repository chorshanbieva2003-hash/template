r"""
Convert the GAN scenes (S14_Param_Overrides.csv + S14_Manifest.csv) into runner files and check them.

"""
import argparse, csv, hashlib, json, sys
from collections import OrderedDict, defaultdict
from pathlib import Path


def read_csv(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_params(s):
    tok = s.split()
    out = OrderedDict()
    i = 0
    while i < len(tok):
        if tok[i] != "--param" or i + 2 >= len(tok):
            raise ValueError("cannot read params: " + s)
        out[tok[i + 1]] = float(tok[i + 2])
        i += 3
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overrides", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--phase2-dir", type=Path, required=True)
    ap.add_argument("--phase7-dir", type=Path, required=True)
    ap.add_argument("--templates-dir", type=Path, default=None, help="folder with your .scenic templates (optional hash check)")
    ap.add_argument("--out", type=Path, default=Path("gan"))
    ap.add_argument("--seed-count", type=int, default=50)
    a = ap.parse_args()

    ov = read_csv(a.overrides)
    mf = {r["scene_id"]: r for r in read_csv(a.manifest)}
    roles = defaultdict(dict)
    for r in read_csv(a.phase2_dir / "vae_roles.csv"):
        if r["role"] == "input":
            roles[int(r["template_id"])][r["name"]] = (float(r["lo"]), float(r["hi"]))
    test = sorted(int(r["template_id"]) for r in read_csv(a.phase7_dir / "split_templates.csv") if r["split"] == "test")

    problems = defaultdict(list)
    sets = OrderedDict()
    for r in ov:
        sid = r["scene_id"]
        t = int(r["template_file"].split(".")[0])
        sd = int(r["scenic_seed"])
        m = mf.get(sid)
        if m is None:
            problems["scene missing from the manifest"].append(sid)
        elif (m["set"], int(m["template_id"]), int(m["scenic_seed"])) != (r["set"], t, sd):
            problems["manifest and override file disagree"].append(sid)
        try:
            p = parse_params(r["params"])
        except ValueError as e:
            problems["unreadable params"].append(sid); continue
        want = roles.get(t, {})
        if set(p) != set(want):
            problems["parameter names differ from the template's inputs"].append(
                "{} (has {}, template needs {})".format(sid, sorted(p), sorted(want)))
        for k, v in p.items():
            if k in want:
                lo, hi = want[k]
                if not (lo - 1e-9 <= v <= hi + 1e-9):
                    problems["value outside the template's range"].append("{} {}={} not in [{}, {}]".format(sid, k, v, lo, hi))
        sets.setdefault(r["set"], []).append((t, sd, p))
    if len(mf) != len(ov):
        problems["manifest and override file have a different number of scenes"].append("{} vs {}".format(len(mf), len(ov)))

    want_pairs = {(t, s) for t in test for s in range(a.seed_count)}
    for name, rows in sets.items():
        pairs = [(t, s) for t, s, _ in rows]
        if len(pairs) != len(set(pairs)):
            problems["duplicate (template, seed) in a set"].append(name)
        if set(pairs) != want_pairs:
            miss, extra = want_pairs - set(pairs), set(pairs) - want_pairs
            problems["set does not cover the 17 test templates x seeds 0-{}".format(a.seed_count - 1)].append(
                "{}: {} missing, {} extra".format(name, len(miss), len(extra)))

    if a.templates_dir:
        seen = {}
        for m in mf.values():
            seen[m["template_file"]] = m["template_sha256"]
        for f, h in sorted(seen.items()):
            p = a.templates_dir / f
            if not p.exists():
                problems["template file not found in --templates-dir"].append(f)
            elif sha256(p) != h:
                problems["her template differs from yours (SHA-256)"].append(f)

    a.out.mkdir(parents=True, exist_ok=True)
    for name, rows in sets.items():
        d = a.out / name
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "generated_{}.jsonl".format(name), "w") as f:
            for t, sd, p in sorted(rows, key=lambda x: (x[0], x[1])):
                f.write(json.dumps(OrderedDict([("template_id", t), ("seed", sd), ("params", p)])) + "\n")

    print("GAN scenes: {} in {} sets".format(len(ov), len(sets)))
    for name, rows in sets.items():
        print("  {:<16} {} scenes, {} templates, seeds {}-{}".format(name, len(rows), len({t for t, _, _ in rows}),
                                                                       min(s for _, s, _ in rows), max(s for _, s, _ in rows)))
    checks = ["scene missing from the manifest", "manifest and override file disagree", "manifest and override file have a different number of scenes",
              "unreadable params", "parameter names differ from the template's inputs", "value outside the template's range",
              "duplicate (template, seed) in a set", "set does not cover the 17 test templates x seeds 0-{}".format(a.seed_count - 1)]
    if a.templates_dir:
        checks += ["template file not found in --templates-dir", "her template differs from yours (SHA-256)"]
    print("\nCHECKS")
    for c in checks:
        n = len(problems.get(c, []))
        print("  {} {}{}".format("PASS" if n == 0 else "FAIL", c, "" if n == 0 else " ({}), e.g. {}".format(n, problems[c][0])))
    if not a.templates_dir:
        print("  INFO template files not compared (add --templates-dir to compare her templates with yours)")
    json.dump(OrderedDict((k, v) for k, v in problems.items()), open(a.out / "gan_check_problems.json", "w"), indent=1)
    print("\nWritten: " + ", ".join(str(a.out / n / "generated_{}.jsonl".format(n)) for n in sets))
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()