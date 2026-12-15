"""
Phase 9 - Experiment with the conditional VAE: latent size, layer sizes, learning rate, KL weight.

"""
import argparse, csv, json, math, os, shutil, subprocess, sys, time
from collections import OrderedDict
from pathlib import Path

BASE = OrderedDict([("latent", 4), ("hidden", [64, 64]), ("lr", 0.001), ("beta", 0.03)])
LEVELS = OrderedDict([
    ("latent", [2, 4, 8, 16]),
    ("hidden", [[32, 32], [64, 64], [128, 128], [64, 64, 64]]),
    ("lr", [0.0003, 0.001, 0.003]),
    ("beta", [0.01, 0.03, 0.1, 0.3]),
])
SEEDS = [0, 1, 2]
ACTIVE_KL = 0.01


def name_of(cfg):
    return "L{}_H{}_lr{}_b{}".format(cfg["latent"], "x".join(str(h) for h in cfg["hidden"]), cfg["lr"], cfg["beta"])


def mean(v):
    return sum(v) / len(v)


def std(v):
    if len(v) < 2:
        return 0.0
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def run_one(a, cfg, seed):
    out = a.out / "{}_s{}".format(name_of(cfg), seed)
    cmd = [sys.executable, str(a.trainer), "--mode", "cvae", "--data-dir", str(a.data_dir), "--out", str(out),
           "--latent", str(cfg["latent"]), "--hidden"] + [str(h) for h in cfg["hidden"]] + \
          ["--lr", str(cfg["lr"]), "--beta", str(cfg["beta"]), "--seed", str(seed)]
    if (out / "summary.json").exists():
        print("  done before: {}".format(out.name))
    else:
        print("  training:    {}".format(out.name), flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        out.mkdir(parents=True, exist_ok=True)
        (out / "console.txt").write_text(r.stdout)
        if r.returncode != 0 or not (out / "summary.json").exists():
            print(r.stdout[-2000:])
            sys.exit("training failed for {} (see {})".format(out.name, out / "console.txt"))
        print("               {:.0f} s".format(time.time() - t0))
    s = json.load(open(out / "summary.json"))
    c = json.load(open(out / "config.json"))
    g = s["generation"]
    kl = s["val_kl_per_latent_dim"]
    active = sum(1 for v in kl if v > ACTIVE_KL)
    ref = s["val_mse_if_predicting_0_5"]
    collapsed = active == 0 or s["val"]["mse_per_slot"] >= 0.9 * ref or g["mean_std_of_generated_values"] < 0.05
    return OrderedDict([
        ("config", name_of(cfg)), ("seed", seed), ("latent", cfg["latent"]), ("hidden", " ".join(str(h) for h in cfg["hidden"])),
        ("lr", cfg["lr"]), ("beta", cfg["beta"]), ("parameters", c["parameters"]),
        ("best_epoch", s["best_epoch"]), ("epochs_run", s["epochs_run"]), ("seconds", s["seconds"]),
        ("val_mse", s["val"]["mse_per_slot"]), ("train_mse", s["train"]["mse_per_slot"]), ("val_kl", s["val"]["kl"]),
        ("active_dims", active), ("kl_per_dim", " ".join("{:.3f}".format(v) for v in kl)),
        ("gen_std", g["mean_std_of_generated_values"]), ("gen_ks", g["mean_ks_vs_uniform"]),
        ("gen_coverage", g["mean_coverage_of_10_bins"]), ("outcome_effect", g["mean_abs_difference_y1_vs_y0"]),
        ("ref_mse", ref), ("collapsed", collapsed), ("partial_collapse", (not collapsed) and active < cfg["latent"]),
        ("cmd", " ".join(cmd)),
    ])


def aggregate(rows):
    out = OrderedDict()
    for r in rows:
        out.setdefault(r["config"], []).append(r)
    agg = []
    for k, rs in out.items():
        r0 = rs[0]
        d = OrderedDict([("config", k), ("latent", r0["latent"]), ("hidden", r0["hidden"]), ("lr", r0["lr"]), ("beta", r0["beta"]),
                         ("parameters", r0["parameters"]), ("seeds", len(rs))])
        for f in ("val_mse", "train_mse", "gen_ks", "gen_std", "gen_coverage", "outcome_effect", "active_dims", "best_epoch"):
            v = [r[f] for r in rs]
            d[f + "_mean"] = round(mean(v), 5); d[f + "_std"] = round(std(v), 5)
        d["collapsed_seeds"] = sum(1 for r in rs if r["collapsed"])
        d["partial_collapse_seeds"] = sum(1 for r in rs if r["partial_collapse"])
        agg.append(d)
    return agg


def select(agg):
    ok = [c for c in agg if c["collapsed_seeds"] == 0]
    if not ok:
        return None, [], "every configuration collapsed in at least one seed"
    best = min(ok, key=lambda c: c["val_mse_mean"])
    thr = best["val_mse_mean"] + best["val_mse_std"]
    cand = [c for c in ok if c["val_mse_mean"] <= thr]
    pick = sorted(cand, key=lambda c: (c["gen_ks_mean"], -c["outcome_effect_mean"], c["parameters"]))[0]
    why = ("lowest mean val MSE: {} ({:.4f} +/- {:.4f}); {} configuration(s) within one standard deviation "
           "(<= {:.4f}); among them the lowest mean KS distance to uniform: {} ({:.3f})").format(
        best["config"], best["val_mse_mean"], best["val_mse_std"], len(cand), thr, pick["config"], pick["gen_ks_mean"])
    return pick, cand, why


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def plot(out, agg, pick):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: sweep_plot.png not written"); return
    names = [c["config"] for c in agg]
    y = range(len(names))
    fig, axs = plt.subplots(1, 3, figsize=(15, 0.35 * len(names) + 1.5), sharey=True)
    col = ["tab:red" if c["collapsed_seeds"] else ("tab:green" if pick and c["config"] == pick["config"] else "tab:blue") for c in agg]
    for ax, f, t in zip(axs, ("val_mse", "gen_ks", "active_dims"), ("val MSE per slot", "KS distance to uniform", "active latent dims")):
        ax.barh(list(y), [c[f + "_mean"] for c in agg], xerr=[c[f + "_std"] for c in agg], color=col, ecolor="grey")
        ax.set_title(t)
    axs[0].set_yticks(list(y)); axs[0].set_yticklabels(names, fontsize=7); axs[0].invert_yaxis()
    fig.suptitle("mean over seeds (bars: std); green = selected, red = collapsed in a seed", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "sweep_plot.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("runs9"))
    ap.add_argument("--trainer", type=Path, default=Path(__file__).with_name("step10_vae.py"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.trainer.exists():
        sys.exit("step10_vae.py not found next to this script")

    configs = [OrderedDict(BASE)]
    for f, lv in LEVELS.items():
        for v in lv:
            c = OrderedDict(BASE); c[f] = v
            if name_of(c) not in [name_of(x) for x in configs]:
                configs.append(c)
    total = len(configs) * len(SEEDS)
    print("STAGE 1: {} configurations x {} seeds = {} runs (one factor at a time)".format(len(configs), len(SEEDS), total))
    rows = []
    for i, c in enumerate(configs, 1):
        print("[{}/{}] {}".format(i, len(configs), name_of(c)))
        for sd in SEEDS:
            rows.append(run_one(a, c, sd))

    # stage 2: combine the best level of every factor (non-collapsed, lowest mean val MSE)
    agg = aggregate(rows)
    by = {c["config"]: c for c in agg}
    combo = OrderedDict(BASE)
    for f, lv in LEVELS.items():
        best_v, best_m = None, None
        for v in lv:
            c = OrderedDict(BASE); c[f] = v
            s = by[name_of(c)]
            if s["collapsed_seeds"] == 0 and (best_m is None or s["val_mse_mean"] < best_m):
                best_v, best_m = v, s["val_mse_mean"]
        if best_v is not None:
            combo[f] = best_v
    print("\nSTAGE 2: combination of the best level of each factor: {}".format(name_of(combo)))
    if name_of(combo) in by:
        print("  already trained in stage 1")
    else:
        configs.append(combo)
        for sd in SEEDS:
            rows.append(run_one(a, combo, sd))
        agg = aggregate(rows)

    pick, cand, why = select(agg)
    write_csv(a.out / "sweep_runs.csv", rows)
    write_csv(a.out / "sweep_configs.csv", agg)
    json.dump([OrderedDict([("config", name_of(c)), ("settings", c), ("seeds", SEEDS),
                            ("commands", [r["cmd"] for r in rows if r["config"] == name_of(c)])]) for c in configs],
              open(a.out / "all_configs.json", "w"), indent=1)

    print("\nRESULTS (mean over {} seeds)".format(len(SEEDS)))
    print("  {:<32} {:>7} {:>16} {:>13} {:>7} {:>8} {:>8}  {}".format("config", "params", "val MSE", "KS", "dims", "cover", "effect", "collapse"))
    for c in agg:
        flag = "COLLAPSED x{}".format(c["collapsed_seeds"]) if c["collapsed_seeds"] else (
            "partial x{}".format(c["partial_collapse_seeds"]) if c["partial_collapse_seeds"] else "")
        print("  {:<32} {:>7} {:>8.4f}+/-{:.4f} {:>6.3f}+/-{:.3f} {:>7.1f} {:>8.2f} {:>8.4f}  {}".format(
            c["config"], c["parameters"], c["val_mse_mean"], c["val_mse_std"], c["gen_ks_mean"], c["gen_ks_std"],
            c["active_dims_mean"], c["gen_coverage_mean"], c["outcome_effect_mean"], flag))
    print("\n  collapsed runs: {} of {}".format(sum(1 for r in rows if r["collapsed"]), len(rows)))

    if pick is None:
        print("\nNO MODEL SELECTED: " + why)
    else:
        src = a.out / "{}_s0".format(pick["config"])
        dst = a.out / "best_model"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        res = OrderedDict([("selected", pick["config"]),
                           ("settings", OrderedDict([("mode", "cvae"), ("latent", pick["latent"]), ("hidden", [int(h) for h in pick["hidden"].split()]),
                                                     ("lr", pick["lr"]), ("beta", pick["beta"]), ("recon", "bce"), ("warmup", 50),
                                                     ("batch", 64), ("epochs", 400), ("patience", 60)])),
                           ("results_mean_over_seeds", pick), ("candidates_within_one_std", [c["config"] for c in cand]),
                           ("rule", "no collapsed seed; lowest mean val MSE; candidates within one std of it; lowest mean KS; then larger outcome effect; then fewer parameters"),
                           ("why", why), ("model_copied_from", str(src))])
        json.dump(res, open(a.out / "best_config.json", "w"), indent=1)
        print("\nSELECTED: {}\n  {}\n  model copied to {}".format(pick["config"], why, dst))
    plot(a.out, agg, pick)
    print("\nWritten: sweep_runs.csv, sweep_configs.csv, sweep_plot.png, all_configs.json, best_config.json, best_model\\")


if __name__ == "__main__":
    main()