"""
Phase 11 - Generate scenario parameters with the selected conditional VAE.

"""
import argparse, csv, hashlib, importlib.util, json, math, sys
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np

PROFILE = ["road_segment", "road_3way", "road_4way", "man_straight", "man_left", "man_right",
           "man_lane_change", "man_lane_follow", "react_brake", "react_lane_change",
           "act_vehicle", "act_pedestrian", "act_cyclist", "act_static"]
GAP_ORDER = ["ADV2_DIST.gap", "ADV3_DIST.gap"]          # decoded after the slots they depend on


def read_csv(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ks_uniform(v):
    v = np.sort(np.asarray(v, float)); n = len(v); i = np.arange(1, n + 1)
    return float(max(np.max(i / n - v), np.max(v - (i - 1) / n))) if n else float("nan")


def load_inputs(p2, p7):
    scaler = json.load(open(p7 / "scaler.json"))
    SL = scaler["slots"]
    vt = {int(r["template_id"]): r for r in read_csv(p2 / "vae_templates.csv")}
    roles = defaultdict(list)
    for r in read_csv(p2 / "vae_roles.csv"):
        if r["role"] == "input":
            roles[int(r["template_id"])].append(r)
    split = {int(r["template_id"]): r["split"] for r in read_csv(p7 / "split_templates.csv")}
    train_counts = defaultdict(int)
    with open(p7 / "train.csv", newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for r in rd:
            for s in SL:
                if r["c_has_" + s] == "1":
                    train_counts[s] += 1
    return scaler, SL, vt, roles, split, train_counts


def condition(t, vt, scaler, SL, y):
    r = vt[t]
    c = [float(r[p]) for p in PROFILE] + [float(r["n_other_actors"]) / scaler.get("max_other_actors", 3)]
    c += [1.0 if r["has:" + s] == "1" else 0.0 for s in SL]
    for s in SL:
        if r["has:" + s] == "1":
            ul, uh = scaler["slot_range"][s]
            c += [(float(r["lo:" + s]) - ul) / (uh - ul), (float(r["hi:" + s]) - ul) / (uh - ul)]
        else:
            c += [0.0, 0.0]
    return c + [float(y)]


# ---------------------------------------------------------------- model part (PyTorch)
class TorchModel:
    def __init__(self, model_path, trainer, p7):
        import torch
        self.torch = torch
        spec = importlib.util.spec_from_file_location("step10_vae", str(trainer))
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        try:
            ck = torch.load(model_path, map_location="cpu", weights_only=False)
        except TypeError:
            ck = torch.load(model_path, map_location="cpu")
        self.cfg = ck["config"]
        if self.cfg["mode"] != "cvae":
            sys.exit("generation needs the conditional VAE (mode cvae)")
        self.model = m.VAE(19, 73, 73, self.cfg["latent"], self.cfg["hidden"])
        self.model.load_state_dict(ck["model"]); self.model.eval()
        self.latent = self.cfg["latent"]
        self.p7 = p7; self._agg = None

    def aggregate(self):
        """encoder means and standard deviations of all training examples (for --sampler aggregate)."""
        if self._agg is None:
            torch = self.torch
            rows = read_csv(self.p7 / "train.csv")
            X = np.array([[float(r[k]) for k in r if k.startswith("x_")] for r in rows], dtype=np.float32)
            C = np.array([[float(r[k]) for k in r if k.startswith("c_")] for r in rows], dtype=np.float32)
            with torch.no_grad():
                mu, lv = self.model.encode(torch.tensor(X), torch.tensor(C))
            self._agg = (mu.numpy(), np.exp(0.5 * lv.numpy()))
        return self._agg

    def decode(self, W, C):
        torch = self.torch
        with torch.no_grad():
            return self.model.decode(torch.tensor(W, dtype=torch.float32), torch.tensor(C, dtype=torch.float32)).numpy()


# ---------------------------------------------------------------- generation (numpy)
def generate(model, a, scaler, SL, vt, roles, split, train_counts):
    if a.templates:
        temps = [int(t) for t in a.templates.split(",")]
    else:
        temps = sorted(t for t, s in split.items() if a.split == "all" or s == a.split)
    seeds = list(range(a.seed_start, a.seed_start + a.n))
    untrusted = sorted(s for s in SL if train_counts.get(s, 0) < a.min_train)
    rows, jl = [], []
    checks = defaultdict(int)
    for t in temps:
        r = vt[t]
        tslots = [s for s in SL if r["has:" + s] == "1"]
        c = np.array(condition(t, vt, scaler, SL, a.outcome), dtype=np.float32)
        sample_seed = a.sample_seed * 100003 + t
        rng = np.random.RandomState(sample_seed)
        if a.sampler == "prior":
            W = rng.randn(len(seeds), model.latent).astype(np.float32)
        else:
            mu, sd = model.aggregate()
            j = rng.randint(0, len(mu), size=len(seeds))
            W = (mu[j] + sd[j] * rng.randn(len(seeds), model.latent)).astype(np.float32)
        Z = model.decode(W, np.repeat(c[None], len(seeds), 0))
        if a.guidance:
            c0 = np.array(condition(t, vt, scaler, SL, 1 - a.outcome), dtype=np.float32)
            Z0 = model.decode(W, np.repeat(c0[None], len(seeds), 0))
            Z = Z + a.guidance * (Z - Z0)
        U = rng.rand(len(seeds), len(SL))                                  # uniform fallback values
        inputs = {x["slot"]: x for x in roles[t]}
        for i, sd_ in enumerate(seeds):
            z, params, fb, clipped = OrderedDict(), OrderedDict(), [], 0
            for s in tslots:
                j = SL.index(s)
                v = float(Z[i, j])
                if s in untrusted:
                    v = float(U[i, j]); fb.append(s)
                if v < 0 or v > 1:
                    clipped += 1
                z[s] = min(1.0, max(0.0, v))
            phys = OrderedDict()
            for s in tslots:
                lo, hi = scaler["template_interval"][str(t)][s]
                x = lo + z[s] * (hi - lo)
                if x < lo or x > hi:
                    clipped += 1
                phys[s] = min(hi, max(lo, x))
            # parameter names and dependent distances
            for s in [s for s in tslots if s not in GAP_ORDER] + [s for s in GAP_ORDER if s in tslots]:
                inp = inputs.get(s)
                if inp is None:
                    sys.exit("template {}: slot {} has no input row in vae_roles.csv".format(t, s))
                name, dep = inp["name"], inp["depends_on"]
                if s.endswith(".gap"):
                    if dep not in params:
                        sys.exit("template {}: {} depends on {}, which is not generated".format(t, name, dep))
                    params[name] = params[dep] + phys[s]
                else:
                    params[name] = phys[s]
                lo_r, hi_r = float(inp["lo"]), float(inp["hi"])
                chk = phys[s]
                if not (lo_r - 1e-9 <= chk <= hi_r + 1e-9):
                    checks["value outside the Phase 2 range"] += 1
            checks["scenes"] += 1
            checks["clipped values"] += clipped
            checks["fallback values"] += len(fb)
            rows.append(OrderedDict([("template_id", t), ("seed", sd_), ("sample_seed", sample_seed), ("sample_index", i),
                                     ("sampler", a.sampler), ("outcome", a.outcome)] +
                                    [("w{}".format(k), round(float(W[i, k]), 5)) for k in range(model.latent)] +
                                    [("z:" + s, round(z[s], 6) if s in z else "") for s in SL] +
                                    [("fallback", " ".join(fb)), ("clipped", clipped),
                                     ("params", json.dumps({k: round(v, 6) for k, v in params.items()}))]))
            jl.append(OrderedDict([("template_id", t), ("seed", sd_), ("params", OrderedDict((k, round(v, 6)) for k, v in params.items()))]))
    return temps, seeds, untrusted, rows, jl, checks


def summarise(rows, SL):
    out = OrderedDict()
    for s in SL:
        v = [r["z:" + s] for r in rows if r["z:" + s] != ""]
        if v:
            fb = sum(1 for r in rows if s in r["fallback"].split())
            out[s] = OrderedDict([("values", len(v)), ("mean", round(float(np.mean(v)), 4)), ("std", round(float(np.std(v)), 4)),
                                  ("ks_vs_uniform", round(ks_uniform(v), 4)), ("fallback_uniform", fb)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--trainer", type=Path, required=True)
    ap.add_argument("--phase2-dir", type=Path, required=True)
    ap.add_argument("--phase7-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("generated"))
    ap.add_argument("--split", choices=["test", "val", "train", "all"], default="test")
    ap.add_argument("--templates", default="", help="comma-separated template ids (overrides --split)")
    ap.add_argument("--n", type=int, default=50, help="scenes per template")
    ap.add_argument("--seed-start", type=int, default=0, help="first Scenic run seed (baseline used 0-49)")
    ap.add_argument("--sample-seed", type=int, default=0, help="seed of the latent / fallback sampling")
    ap.add_argument("--sampler", choices=["prior", "aggregate"], default="prior")
    ap.add_argument("--outcome", type=int, choices=[0, 1], default=1, help="1 = ask for FAILURE scenes")
    ap.add_argument("--min-train", type=int, default=50, help="slots with fewer training examples are sampled uniformly")
    ap.add_argument("--guidance", type=float, default=0.0, help="Phase 14: push towards the asked outcome, z1 + g (z1 - z0); 0 = off")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    scaler, SL, vt, roles, split, train_counts = load_inputs(a.phase2_dir, a.phase7_dir)
    model = TorchModel(a.model, a.trainer, a.phase7_dir)
    temps, seeds, untrusted, rows, jl, checks = generate(model, a, scaler, SL, vt, roles, split, train_counts)
    tag = a.sampler if a.outcome == 1 else a.sampler + "_success"
    if a.guidance:
        tag += "_g{:g}".format(a.guidance)
    with open(a.out / "generated_{}.csv".format(tag), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(a.out / "generated_{}.jsonl".format(tag), "w") as f:
        for r in jl:
            f.write(json.dumps(r) + "\n")
    summ = summarise(rows, SL)
    info = OrderedDict([
        ("phase", "11 - generate scenarios"),
        ("model", OrderedDict([("path", str(a.model)), ("sha256", sha256(a.model)), ("latent", model.cfg["latent"]),
                               ("hidden", model.cfg["hidden"]), ("beta", model.cfg["beta"]), ("seed", model.cfg["seed"])])),
        ("inputs_sha256", OrderedDict((str(p), sha256(p)) for p in [a.phase7_dir / "scaler.json", a.phase7_dir / "train.csv",
                                                                     a.phase2_dir / "vae_templates.csv", a.phase2_dir / "vae_roles.csv"])),
        ("settings", OrderedDict([("sampler", a.sampler), ("outcome", a.outcome), ("guidance", a.guidance), ("split", a.split if not a.templates else "custom"),
                                  ("templates", temps), ("scenes_per_template", a.n), ("run_seeds", [seeds[0], seeds[-1]]),
                                  ("sample_seed_rule", "sample_seed * 100003 + template_id (numpy RandomState)"),
                                  ("min_train_examples", a.min_train), ("untrusted_slots_sampled_uniformly", untrusted),
                                  ("training_examples_per_slot", OrderedDict((s, train_counts.get(s, 0)) for s in SL))])),
        ("checks", OrderedDict([("scenes", checks["scenes"]), ("expected", len(temps) * a.n),
                                ("clipped_values", checks["clipped values"]), ("fallback_values", checks["fallback values"]),
                                ("values_outside_phase2_range", checks["value outside the Phase 2 range"])])),
        ("slot_summary", summ),
    ])
    json.dump(info, open(a.out / "generation_{}.json".format(tag), "w"), indent=1)

    print("generated {} scenes: {} templates x {} seeds (run seeds {}-{}), sampler {}, outcome {}{}".format(
        checks["scenes"], len(temps), a.n, seeds[0], seeds[-1], a.sampler, "FAILURE" if a.outcome else "SUCCESS",
        ", guidance {:g} (shift x{:g})".format(a.guidance, 1 + a.guidance) if a.guidance else ""))
    print("templates: {}".format(" ".join(str(t) for t in temps)))
    print("untrusted slots (< {} training examples, sampled uniformly): {}".format(a.min_train, ", ".join(untrusted) or "none"))
    print("\nCHECKS")
    ok = checks["scenes"] == len(temps) * a.n and checks["value outside the Phase 2 range"] == 0
    print("  {} every template has {} scenes".format("PASS" if checks["scenes"] == len(temps) * a.n else "FAIL", a.n))
    print("  {} every value inside the template's allowed range ({} values had to be clipped)".format(
        "PASS" if checks["value outside the Phase 2 range"] == 0 else "FAIL", checks["clipped values"]))
    print("  INFO {} values from the uniform fallback".format(checks["fallback values"]))
    print("\nPER SLOT (normalised values; uniform sampling: mean 0.5, std 0.289, KS about 0.04 for 500 values)")
    for s, v in summ.items():
        print("  {:<16} n {:>4}  mean {:.3f}  std {:.3f}  KS {:.3f}{}".format(s, v["values"], v["mean"], v["std"], v["ks_vs_uniform"],
                                                                             "  (uniform fallback)" if v["fallback_uniform"] else ""))
    print("\nWritten: generated_{0}.csv, generated_{0}.jsonl, generation_{0}.json in {1}".format(tag, a.out))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()