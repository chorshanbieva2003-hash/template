"""
Phase 14 - How similar are the generated scenarios to the real data?


"""
import argparse, csv, json, math
from collections import OrderedDict
from pathlib import Path

import numpy as np

DUP = 1e-3


def read_csv(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def slots_of(rows):
    return [c[2:] for c in rows[0] if c.startswith("z:")]


def vectors(rows, SL, t):
    """normalised slot vectors of all runs of template t that have values."""
    out, cols = [], None
    for r in rows:
        if int(r["template_id"]) != t:
            continue
        if cols is None:
            cols = [s for s in SL if r["has:" + s] == "1"]
        v = [r["z:" + s] for s in cols]
        if all(x not in ("", None) for x in v):
            out.append([float(x) for x in v])
    return np.array(out, float), cols or []


def ks_2samp(a, b):
    """two-sample Kolmogorov-Smirnov distance and asymptotic p-value (numpy only)."""
    a, b = np.sort(a), np.sort(b)
    n, m = len(a), len(b)
    allv = np.concatenate([a, b])
    d = float(np.max(np.abs(np.searchsorted(a, allv, side="right") / n - np.searchsorted(b, allv, side="right") / m)))
    en = math.sqrt(n * m / (n + m))
    lam = (en + 0.12 + 0.11 / en) * d
    p = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101))
    return d, float(min(1.0, max(0.0, p)))


def wasserstein(a, b):
    q = np.linspace(0, 1, 201)
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))


def scene_level(gen, real, temps, SL):
    cos_g, cos_r, euc_g, euc_r, dups, dups_r, per_t = [], [], [], [], 0, 0, OrderedDict()
    for t in temps:
        R, cols = vectors(real, SL, t)
        G, _ = vectors(gen, SL, t)
        if len(R) < 2 or len(G) == 0:
            continue
        d = R.shape[1]
        DE = np.sqrt(((G[:, None, :] - R[None, :, :]) ** 2).sum(-1)) / math.sqrt(d)
        DR = np.sqrt(((R[:, None, :] - R[None, :, :]) ** 2).sum(-1)) / math.sqrt(d)
        np.fill_diagonal(DR, np.inf)
        eg, er = DE.min(1), DR.min(1)
        euc_g += list(eg); euc_r += list(er); dups += int((eg < DUP).sum()); dups_r += int((er < DUP).sum())
        row = OrderedDict([("slots", d), ("generated", len(G)), ("real", len(R)),
                           ("euclid_gen", float(np.median(eg))), ("euclid_real", float(np.median(er))), ("near_copies", int((eg < DUP).sum()))])
        if d >= 2:
            Gc, Rc = G - 0.5, R - 0.5
            ng = Gc / np.maximum(np.linalg.norm(Gc, axis=1, keepdims=True), 1e-12)
            nr = Rc / np.maximum(np.linalg.norm(Rc, axis=1, keepdims=True), 1e-12)
            SG, SR = ng @ nr.T, nr @ nr.T
            np.fill_diagonal(SR, -np.inf)
            cg, cr = SG.max(1), SR.max(1)
            cos_g += list(cg); cos_r += list(cr)
            row["cosine_gen"], row["cosine_real"] = float(np.median(cg)), float(np.median(cr))
        else:
            row["cosine_gen"] = row["cosine_real"] = None
        per_t[t] = row
    med = lambda x: float(np.median(x)) if len(x) else None
    return OrderedDict([("cosine_to_nearest_real_median", med(cos_g)), ("cosine_real_to_real_median", med(cos_r)),
                        ("cosine_share_above_0.99_gen", float(np.mean(np.array(cos_g) > 0.99)) if cos_g else None),
                        ("cosine_share_above_0.99_real", float(np.mean(np.array(cos_r) > 0.99)) if cos_r else None),
                        ("euclid_to_nearest_real_median", med(euc_g)), ("euclid_real_to_real_median", med(euc_r)),
                        ("near_copies", dups), ("near_copies_within_real", dups_r),
                        ("scenes_cosine", len(cos_g)), ("scenes_euclid", len(euc_g)), ("per_template", per_t)])


def slot_values(rows, s, temps=None):
    v = [float(r["z:" + s]) for r in rows if r["has:" + s] == "1" and r["z:" + s] not in ("", None)
         and (temps is None or int(r["template_id"]) in temps)]
    return np.array(v, float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-dataset", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True, help="phase7 split_templates.csv")
    ap.add_argument("--set", action="append", required=True, help="NAME=dataset.csv (repeatable)")
    ap.add_argument("--out", type=Path, default=Path("similarity"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    real = read_csv(a.baseline_dataset)
    SL = slots_of(real)
    split = {int(r["template_id"]): r["split"] for r in read_csv(a.split)}
    train_t = {t for t, s in split.items() if s == "train"}
    sets = OrderedDict()
    for x in a.set:
        name, path = x.split("=", 1)
        sets[name] = read_csv(path)
    temps = sorted({int(r["template_id"]) for rows in sets.values() for r in rows})
    tset = set(temps)
    res, slot_rows, summ = OrderedDict(), [], []
    for name, gen in sets.items():
        sc = scene_level(gen, real, temps, SL)
        per_slot = OrderedDict()
        for s in SL:
            g = slot_values(gen, s)
            if len(g) == 0:
                continue
            rr = slot_values(real, s, tset)
            tr = slot_values(real, s, train_t)
            k1, p1 = ks_2samp(g, rr)
            row = OrderedDict([("set", name), ("slot", s), ("n_generated", len(g)), ("n_real_same_templates", len(rr)),
                               ("mean_generated", round(float(g.mean()), 4)), ("mean_real", round(float(rr.mean()), 4)),
                               ("ks_vs_real", round(k1, 4)), ("p_vs_real", round(p1, 4)), ("wasserstein_vs_real", round(wasserstein(g, rr), 4))])
            if len(tr) >= 20:
                k2, p2 = ks_2samp(g, tr)
                row.update([("n_training", len(tr)), ("mean_training", round(float(tr.mean()), 4)),
                            ("ks_vs_training", round(k2, 4)), ("p_vs_training", round(p2, 4))])
            else:
                row.update([("n_training", len(tr)), ("mean_training", ""), ("ks_vs_training", ""), ("p_vs_training", "")])
            per_slot[s] = row; slot_rows.append(row)
        res[name] = OrderedDict([("scene_level", sc), ("per_slot", per_slot)])
        summ.append(OrderedDict([("set", name), ("cosine_gen", round(sc["cosine_to_nearest_real_median"], 4)),
                                 ("cosine_real", round(sc["cosine_real_to_real_median"], 4)),
                                 ("euclid_gen", round(sc["euclid_to_nearest_real_median"], 4)),
                                 ("euclid_real", round(sc["euclid_real_to_real_median"], 4)),
                                 ("near_copies", sc["near_copies"]), ("near_copies_within_real", sc["near_copies_within_real"]),
                                 ("slots_different_p_below_0.05", sum(1 for r in per_slot.values() if r["p_vs_real"] < 0.05)),
                                 ("slots_tested", len(per_slot))]))
    json.dump(OrderedDict([("templates", temps), ("training_templates", len(train_t)), ("sets", res)]), open(a.out / "similarity.json", "w"), indent=1)
    for fn, rows in (("similarity_summary.csv", summ), ("similarity_per_slot.csv", slot_rows)):
        keys = list(OrderedDict((k, 1) for r in rows for k in r).keys())
        with open(a.out / fn, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    print("similarity of {} generated set(s) to the real runs of the same {} templates".format(len(sets), len(temps)))
    print("\nSCENE LEVEL (nearest real scene of the same template; reference = real scene to nearest other real scene)")
    print("  {:<10} {:>11} {:>11} {:>11} {:>11} {:>8} {:>8}".format("set", "cosine gen", "cosine real", "dist gen", "dist real", "copies", "(real)"))
    for r in summ:
        print("  {:<10} {:>11.4f} {:>11.4f} {:>11.4f} {:>11.4f} {:>8} {:>8}".format(r["set"], r["cosine_gen"], r["cosine_real"], r["euclid_gen"],
                                                                              r["euclid_real"], r["near_copies"], r["near_copies_within_real"]))
    print("\nDISTRIBUTION PER SLOT (generated vs real runs of the same templates)")
    print("  {:<10} {:<14} {:>5} {:>8} {:>8} {:>7} {:>8} {:>8}".format("set", "slot", "n", "mean gen", "mean real", "KS", "p", "Wasserst."))
    for r in slot_rows:
        print("  {:<10} {:<14} {:>5} {:>8.3f} {:>8.3f} {:>7.3f} {:>8.4f} {:>8.3f}".format(r["set"], r["slot"], r["n_generated"], r["mean_generated"],
                                                                                    r["mean_real"], r["ks_vs_real"], r["p_vs_real"], r["wasserstein_vs_real"]))
    print("\nWritten to {}: similarity.json, similarity_summary.csv, similarity_per_slot.csv".format(a.out))


if __name__ == "__main__":
    main()