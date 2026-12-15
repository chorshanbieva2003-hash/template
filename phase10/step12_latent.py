"""
Phase 10 - Analyse the latent space of the selected conditional VAE (Phase 9 best_model).

"""
import argparse, csv, importlib.util, json, math, sys
from collections import OrderedDict, Counter
from pathlib import Path

import numpy as np

PROFILE = ["road_segment", "road_3way", "road_4way", "man_straight", "man_left", "man_right",
           "man_lane_change", "man_lane_follow", "react_brake", "react_lane_change",
           "act_vehicle", "act_pedestrian", "act_cyclist", "act_static"]
ACTIVE_KL = 0.01
SEED = 0


def read_csv(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- vectors (same encoding as Phase 7)
def build_vectors(dataset, p2dir, p7dir):
    slots = [r["slot"] for r in read_csv(p2dir / "vae_slots.csv")]
    union = {r["slot"]: (float(r["union_lo"]), float(r["union_hi"])) for r in read_csv(p2dir / "vae_slots.csv")}
    vt = {int(r["template_id"]): r for r in read_csv(p2dir / "vae_templates.csv")}
    split = {int(r["template_id"]): r["split"] for r in read_csv(p7dir / "split_templates.csv")}
    group = {int(r["template_id"]): r["group"] for r in read_csv(p2dir / "base_groups.csv")}
    cond = {}
    for t, r in vt.items():
        c = [float(r[p]) for p in PROFILE] + [float(r["n_other_actors"]) / 3.0]
        c += [1.0 if r["has:" + s] == "1" else 0.0 for s in slots]
        for s in slots:
            if r["has:" + s] == "1":
                ul, uh = union[s]
                c += [(float(r["lo:" + s]) - ul) / (uh - ul), (float(r["hi:" + s]) - ul) / (uh - ul)]
            else:
                c += [0.0, 0.0]
        cond[t] = c
    meta, X, C = [], [], []
    for r in read_csv(dataset):
        t = int(r["template_id"])
        if split.get(t) not in ("train", "val"):
            continue
        if not any(r["has:" + s] == "1" and r["z:" + s] not in ("", None) for s in slots):
            continue                                   # no sampled values (generation rejected)
        x = [float(r["z:" + s]) if r["has:" + s] == "1" else 0.0 for s in slots]
        y = 1.0 if r["outcome"] == "FAILURE" else 0.0
        meta.append(dict(template_id=t, seed=int(r["seed"]), split=split[t], group=group[t], category=r["category"],
                         outcome=r["outcome"] or "", label=r["label"], road=("segment" if vt[t]["road_segment"] == "1" else "intersection"),
                         maneuver=next((p[4:] for p in PROFILE[3:8] if vt[t][p] == "1"), "none"),
                         actor=("ego only" if vt[t]["n_other_actors"] == "0" else
                                ("pedestrian" if vt[t]["act_pedestrian"] == "1" else ("vehicle" if vt[t]["act_vehicle"] == "1" else "other")))))
        X.append(x); C.append(cond[t] + [y])
    X = np.array(X, dtype=np.float32); C = np.array(C, dtype=np.float32)
    # check against the Phase 7 vectors for the valid runs
    ref = {}
    for r in read_csv(p7dir / "processed_all.csv"):
        ref[(int(r["template_id"]), int(r["seed"]))] = np.array([float(v) for k, v in r.items() if k.startswith(("x_", "c_"))], dtype=np.float32)
    diffs = [float(np.abs(np.concatenate([X[i], C[i]]) - ref[(m["template_id"], m["seed"])]).max())
             for i, m in enumerate(meta) if m["category"] == "VALID"]
    return meta, X, C, slots, max(diffs) if diffs else float("nan"), len(diffs)


# ---------------------------------------------------------------- model (PyTorch only here)
def encode(model_path, trainer, X, C, cat):
    import torch
    spec = importlib.util.spec_from_file_location("step10_vae", str(trainer))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    try:
        ck = torch.load(model_path, map_location="cpu", weights_only=False)
    except TypeError:
        ck = torch.load(model_path, map_location="cpu")
    cfg = ck["config"]
    if cfg["mode"] != "cvae":
        sys.exit("this analysis expects the conditional VAE (mode cvae)")
    model = m.VAE(19, 73, 73, cfg["latent"], cfg["hidden"]); model.load_state_dict(ck["model"]); model.eval()
    Xt, Ct = torch.tensor(X), torch.tensor(C)
    with torch.no_grad():
        mu, lv = model.encode(Xt, Ct)
        C0, C1 = Ct.clone(), Ct.clone(); C0[:, 72] = 0; C1[:, 72] = 1
        mu0, lv0 = model.encode(Xt, C0); mu1, lv1 = model.encode(Xt, C1)
        nonvalid = torch.tensor([c != "VALID" for c in cat])
        mu = torch.where(nonvalid[:, None], (mu0 + mu1) / 2, mu)
        lv = torch.where(nonvalid[:, None], (lv0 + lv1) / 2, lv)
        flag_shift = (mu1 - mu0).norm(dim=1)
        dc = Ct.clone(); dc[nonvalid, 72] = 0.5
        xhat = model.decode(mu, dc)
        mask = Ct[:, 15:34]
        rec = (((xhat - Xt) ** 2) * mask).sum(1) / mask.sum(1)
    return mu.numpy(), lv.numpy(), flag_shift.numpy(), rec.numpy(), cfg


# ---------------------------------------------------------------- statistics (numpy)
def auc(score, y):
    score = np.asarray(score, float); y = np.asarray(y, int)
    order = np.argsort(score, kind="mergesort"); ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    # average ranks for ties
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks); ranks = (sums / cnt)[inv]
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def logreg(Xtr, ytr, Xte, l2=1e-3, it=400, lr=0.5):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    w = np.zeros(A.shape[1]); b = 0.0
    for _ in range(it):
        p = 1 / (1 + np.exp(-(A @ w + b)))
        g = p - ytr
        w -= lr * (A.T @ g / len(A) + l2 * w); b -= lr * g.mean()
    return B @ w + b


def grouped_cv_scores(F, y, groups, k=5):
    """scores of a logistic regression, 5-fold cross-validation with whole templates per fold."""
    ug = np.unique(groups); rng = np.random.RandomState(SEED); rng.shuffle(ug)
    fold = {g: i % k for i, g in enumerate(ug)}
    f = np.array([fold[g] for g in groups]); s = np.zeros(len(y))
    for i in range(k):
        te = f == i
        if te.sum() == 0 or len(np.unique(y[~te])) < 2:
            continue
        s[te] = logreg(F[~te], y[~te], F[te])
    return s


def grouped_cv_auc(F, y, groups, k=5):
    """pooled AUC over all runs (mixes differences between templates with differences within them)."""
    return auc(grouped_cv_scores(F, y, groups, k), y)


def within_template_auc(F, y, groups, k=5):
    """features centred per template, cross-validated by template, AUC computed inside every template
    that has both classes and averaged (weighted by runs): only differences WITHIN a template count."""
    s = grouped_cv_scores(center_by(F, groups), y, groups, k)
    a, w = [], []
    for g in np.unique(groups):
        sel = groups == g
        if 0 < y[sel].sum() < sel.sum():
            a.append(auc(s[sel], y[sel])); w.append(sel.sum())
    return float(np.average(a, weights=w)) if a else float("nan"), len(a)


def wt_auc(score, y, groups):
    """AUC of a fixed score computed inside each template with both classes, weighted average."""
    a, w = [], []
    for g in np.unique(groups):
        sel = groups == g
        if 0 < y[sel].sum() < sel.sum():
            a.append(auc(score[sel], y[sel])); w.append(sel.sum())
    return float(np.average(a, weights=w)) if a else float("nan")


def center_by(F, groups):
    G = F.copy()
    for g in np.unique(groups):
        G[groups == g] -= F[groups == g].mean(0)
    return G


def kmeans(P, k, rng, it=50):
    cen = P[rng.choice(len(P), k, replace=False)]
    for _ in range(it):
        lab = ((P[:, None, :] - cen[None]) ** 2).sum(2).argmin(1)
        new = np.array([P[lab == j].mean(0) if (lab == j).any() else cen[j] for j in range(k)])
        if np.allclose(new, cen):
            break
        cen = new
    return lab


def silhouette(P, lab):
    D = np.sqrt(((P[:, None, :] - P[None]) ** 2).sum(2)); s = []
    for i in range(len(P)):
        same = lab == lab[i]
        if same.sum() <= 1:
            s.append(0.0); continue
        a = D[i, same].sum() / (same.sum() - 1)
        b = min(D[i, lab == j].mean() for j in np.unique(lab) if j != lab[i])
        s.append((b - a) / max(a, b))
    return float(np.mean(s))


def knn_accuracy(P, labels, groups, k=15):
    """leave-one-template-out k-NN accuracy (neighbours from other templates only) vs majority baseline."""
    labels = np.asarray(labels); D = ((P[:, None, :] - P[None]) ** 2).sum(2)
    correct = 0
    for i in range(len(P)):
        ok = groups != groups[i]
        idx = np.where(ok)[0][np.argsort(D[i, ok])[:k]]
        correct += Counter(labels[idx]).most_common(1)[0][0] == labels[i]
    maj = Counter(labels).most_common(1)[0][1] / len(labels)
    return correct / len(P), maj


def analyse(meta, X, C, mu, lv, shift, rec, cfg, out):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(SEED)
    cat = np.array([m["category"] for m in meta]); tid = np.array([m["template_id"] for m in meta])
    valid = cat == "VALID"
    kl_dim = (-0.5 * (1 + lv - mu ** 2 - np.exp(lv)))[valid].mean(0)
    act = [d for d in range(mu.shape[1]) if kl_dim[d] > ACTIVE_KL]
    P = mu[:, act]
    S = OrderedDict()
    S["model"] = dict(latent=cfg["latent"], hidden=cfg["hidden"], beta=cfg["beta"], seed=cfg["seed"])
    S["points"] = dict(total=len(meta), valid=int(valid.sum()), inconsistent=int((cat == "INCONSISTENT").sum()),
                       invalid=int((cat == "INVALID").sum()), templates=int(len(np.unique(tid))),
                       splits=dict(Counter(m["split"] for m in meta)))
    S["kl_per_dim_valid"] = [round(float(v), 4) for v in kl_dim]; S["active_dims"] = act
    S["aggregate_posterior_valid"] = dict(mean=[round(float(v), 3) for v in mu[valid].mean(0)],
                                          std=[round(float(v), 3) for v in mu[valid].std(0)],
                                          note="prior N(0, 1) per dimension; the aggregate of the means has std < 1 because each point also has its own variance")
    # -------- clusters
    sub = rng.choice(np.where(valid)[0], min(1500, int(valid.sum())), replace=False)
    Ps = P[sub]
    Q = rng.randn(len(Ps), len(act)) * Ps.std(0) + Ps.mean(0)        # Gaussian with the same mean and spread
    sil = []
    for k in range(2, 7):
        s_real = silhouette(Ps, kmeans(Ps, k, np.random.RandomState(SEED)))
        s_gauss = silhouette(Q, kmeans(Q, k, np.random.RandomState(SEED)))
        sil.append(dict(k=k, silhouette_latent=round(s_real, 3), silhouette_gaussian_reference=round(s_gauss, 3)))
    S["clusters_kmeans"] = sil
    feat = OrderedDict()
    for f in ("road", "maneuver", "actor", "group"):
        acc, maj = knn_accuracy(Ps, [meta[i][f] for i in sub], tid[sub])
        feat[f] = dict(knn_accuracy=round(acc, 3), majority_baseline=round(maj, 3))
    S["template_features_from_latent"] = feat
    # -------- separation
    sep = OrderedDict()
    yv = (~valid).astype(int)
    sep["valid_vs_nonvalid"] = OrderedDict([
        ("n", dict(valid=int(valid.sum()), nonvalid=int((~valid).sum()))),
        ("auc_logreg_latent", round(grouped_cv_auc(P, yv, tid), 3)),
        ("auc_logreg_inputs_x", round(grouped_cv_auc(X, yv, tid), 3)),
        ("auc_within_template_latent", round(within_template_auc(P, yv, tid)[0], 3)),
        ("auc_within_template_inputs_x", round(within_template_auc(X, yv, tid)[0], 3)),
        ("templates_with_both_classes", within_template_auc(X, yv, tid)[1]),
        ("auc_within_template_random_features", round(float(np.mean([within_template_auc(np.random.RandomState(SEED + r).randn(len(P), P.shape[1]), yv, tid)[0] for r in range(5)])), 3)),
        ("auc_within_template_distance_from_origin", round(wt_auc(np.linalg.norm(P, axis=1), yv, tid), 3)),
        ("auc_within_template_reconstruction_error", round(wt_auc(rec, yv, tid), 3)),
        ("auc_distance_from_origin", round(auc(np.linalg.norm(P, axis=1), yv), 3)),
        ("auc_reconstruction_error", round(auc(rec, yv), 3)),
        ("mean_distance_from_origin", dict(valid=round(float(np.linalg.norm(P[valid], axis=1).mean()), 3),
                                           inconsistent=round(float(np.linalg.norm(P[cat == "INCONSISTENT"], axis=1).mean()), 3) if (cat == "INCONSISTENT").any() else None,
                                           invalid=round(float(np.linalg.norm(P[cat == "INVALID"], axis=1).mean()), 3) if (cat == "INVALID").any() else None)),
        ("mean_reconstruction_mse", dict(valid=round(float(rec[valid].mean()), 4), nonvalid=round(float(rec[~valid].mean()), 4))),
        ("outcome_flag_shift_of_mean_nonvalid", round(float(shift[~valid].mean()), 4)),
    ])
    yf = np.array([1 if m["outcome"] == "FAILURE" else 0 for m in meta])[valid]
    Pv, Xv, tv = P[valid], X[valid], tid[valid]
    sep["failure_vs_success"] = OrderedDict([
        ("n", dict(failure=int(yf.sum()), success=int((1 - yf).sum()))),
        ("auc_logreg_latent", round(grouped_cv_auc(Pv, yf, tv), 3)),
        ("auc_logreg_inputs_x", round(grouped_cv_auc(Xv, yf, tv), 3)),
        ("auc_within_template_latent", round(within_template_auc(Pv, yf, tv)[0], 3)),
        ("auc_within_template_inputs_x", round(within_template_auc(Xv, yf, tv)[0], 3)),
        ("templates_with_both_classes", within_template_auc(Xv, yf, tv)[1]),
        ("auc_within_template_random_features", round(float(np.mean([within_template_auc(np.random.RandomState(SEED + r).randn(len(Pv), Pv.shape[1]), yf, tv)[0] for r in range(5)])), 3)),
        ("note", "0.5 = no separation, 1.0 = perfect; logistic regression cross-validated with whole templates held out; "
                 "pooled AUC also reflects differences between templates, within-template AUC only differences inside a template"),
    ])
    S["separation"] = sep
    json.dump(S, open(out / "latent_stats.json", "w"), indent=1)

    # -------- points file
    with open(out / "latent_points.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(meta[0].keys()) + ["mu_{}".format(d) for d in range(mu.shape[1])] + ["recon_mse", "flag_shift"])
        for i, m in enumerate(meta):
            w.writerow(list(m.values()) + ["{:.5f}".format(v) for v in mu[i]] + ["{:.5f}".format(rec[i]), "{:.5f}".format(shift[i])])

    # -------- figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no figures"); return S
    pairs = [(act[i], act[j]) for i in range(len(act)) for j in range(i + 1, len(act))][:6]
    Z = P - P[valid].mean(0)
    U, sv, Vt = np.linalg.svd(Z[valid], full_matrices=False)
    pc = Z @ Vt[:2].T
    S["pca_explained_variance"] = [round(float(v), 3) for v in (sv ** 2 / (sv ** 2).sum())]
    json.dump(S, open(out / "latent_stats.json", "w"), indent=1)

    def scatter(fname, colour_of, order, title, only_valid=False):
        n = len(pairs) + 1
        cols = min(n, 4); rows = int(math.ceil(n / cols))
        fig, axs = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.3 * rows), squeeze=False)
        lab = np.array([colour_of(m) for m in meta])
        idx = np.where(valid)[0] if only_valid else np.arange(len(meta))
        for a_i, (ax, pr) in enumerate(zip(axs.flat, pairs + ["pca"])):
            for o, col in order:
                sel = idx[lab[idx] == o]
                if pr == "pca":
                    ax.scatter(pc[sel, 0], pc[sel, 1], s=3, alpha=0.35, color=col, label="{} ({})".format(o, len(sel)))
                else:
                    ax.scatter(mu[sel, pr[0]], mu[sel, pr[1]], s=3, alpha=0.35, color=col, label="{} ({})".format(o, len(sel)))
            ax.set_xlabel("PC1" if pr == "pca" else "latent dim {}".format(pr[0]))
            ax.set_ylabel("PC2" if pr == "pca" else "latent dim {}".format(pr[1]))
        for ax in list(axs.flat)[len(pairs) + 1:]:
            ax.axis("off")
        axs.flat[0].legend(fontsize=7, markerscale=3, loc="upper left")
        fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(out / fname, dpi=150); plt.close(fig)

    scatter("latent_category.png", lambda m: m["category"],
            [("VALID", "tab:green"), ("INCONSISTENT", "tab:orange"), ("INVALID", "tab:red")],
            "latent means coloured by category (train + val templates)")
    scatter("latent_outcome.png", lambda m: m["outcome"] or "-",
            [("SUCCESS", "tab:blue"), ("FAILURE", "tab:red")], "valid runs: latent means coloured by outcome", only_valid=True)
    scatter("latent_road.png", lambda m: m["road"], [("segment", "tab:purple"), ("intersection", "tab:cyan")],
            "valid runs: latent means coloured by road context", only_valid=True)
    scatter("latent_actor.png", lambda m: m["actor"],
            [("vehicle", "tab:blue"), ("pedestrian", "tab:orange"), ("ego only", "tab:grey"), ("other", "tab:olive")],
            "valid runs: latent means coloured by other actors", only_valid=True)

    fig, axs = plt.subplots(1, len(act) + 1, figsize=(3.2 * (len(act) + 1), 2.8))
    g = np.linspace(-4, 4, 200)
    for ax, d in zip(axs, act):
        ax.hist(mu[valid, d], bins=50, density=True, color="tab:blue", alpha=0.6, label="latent means (valid)")
        ax.plot(g, np.exp(-g ** 2 / 2) / np.sqrt(2 * np.pi), color="black", lw=1, label="prior N(0,1)")
        ax.set_title("dim {} (KL {:.2f})".format(d, kl_dim[d]), fontsize=9)
    axs[0].legend(fontsize=7)
    for nm, col in (("VALID", "tab:green"), ("INCONSISTENT", "tab:orange"), ("INVALID", "tab:red")):
        v = np.linalg.norm(P[cat == nm], axis=1)
        if len(v):
            axs[-1].hist(v, bins=40, density=True, histtype="step", color=col, label=nm)
    axs[-1].set_title("distance from origin", fontsize=9); axs[-1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "latent_prior.png", dpi=150); plt.close(fig)
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--trainer", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--phase2-dir", type=Path, required=True)
    ap.add_argument("--phase7-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("latent"))
    a = ap.parse_args()
    meta, X, C, slots, maxdiff, nchk = build_vectors(a.dataset, a.phase2_dir, a.phase7_dir)
    print("encoded runs: {} (train + val templates); check against Phase 7 vectors: {} valid runs, max difference {:.1e}".format(len(meta), nchk, maxdiff))
    if not maxdiff < 1e-4:
        sys.exit("vectors differ from Phase 7 - stop")
    mu, lv, shift, rec, cfg = encode(a.model, a.trainer, X, C, [m["category"] for m in meta])
    S = analyse(meta, X, C, mu, lv, shift, rec, cfg, a.out)
    print(json.dumps(S, indent=1))
    print("\nWritten to {}: latent_points.csv, latent_stats.json, latent_category.png, latent_outcome.png, latent_road.png, latent_actor.png, latent_prior.png".format(a.out))


if __name__ == "__main__":
    main()