"""
Phase 8 - Train a small VAE (--mode vae) or a conditional VAE (--mode cvae) on the Phase 7 vectors.


"""
import argparse, csv, hashlib, json, math, os, platform, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- data
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_split(path):
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        head = next(r)
        rows = list(r)
    xi = [i for i, h in enumerate(head) if h.startswith("x_")]
    ci = [i for i, h in enumerate(head) if h.startswith("c_")]
    mi = [i for i, h in enumerate(head) if h.startswith("c_has_")]
    assert len(xi) == 19 and len(ci) == 73 and len(mi) == 19, "unexpected columns in " + str(path)
    yi = head.index("c_y_failure")
    arr = np.array([[float(v) for v in row[5:]] for row in rows], dtype=np.float32)
    off = 5
    X = arr[:, [i - off for i in xi]]
    C = arr[:, [i - off for i in ci]]
    M = arr[:, [i - off for i in mi]]
    meta = [dict(template_id=int(row[0]), seed=int(row[1]), group=row[2], label=row[4]) for row in rows]
    names = dict(x=[head[i] for i in xi], c=[head[i] for i in ci], y_index_in_c=ci.index(yi),
                 mask_index_in_c=[ci.index(i) for i in mi])
    return X, C, M, meta, names


# ---------------------------------------------------------------- model
def mlp(sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers)


class VAE(nn.Module):
    """enc_cond is appended to the encoder input, dec_cond to the decoder input (either may have size 0)."""

    def __init__(self, x_dim, enc_cond_dim, dec_cond_dim, latent, hidden):
        super().__init__()
        self.encoder = mlp([x_dim + enc_cond_dim] + hidden)
        self.mu = nn.Linear(hidden[-1], latent)
        self.logvar = nn.Linear(hidden[-1], latent)
        self.decoder = mlp([latent + dec_cond_dim] + hidden[::-1])
        self.out = nn.Linear(hidden[0], x_dim)
        self.latent = latent

    def encode(self, x, ec):
        h = self.encoder(torch.cat([x, ec], dim=1))
        return self.mu(h), self.logvar(h).clamp(-10, 10)

    def decode(self, w, dc):
        return torch.sigmoid(self.out(self.decoder(torch.cat([w, dc], dim=1))))

    def forward(self, x, ec, dc):
        mu, logvar = self.encode(x, ec)
        w = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)        # reparameterisation trick
        return self.decode(w, dc), mu, logvar


def losses(xhat, x, m, mu, logvar, recon):
    """per-example masked reconstruction, KL, and masked squared error."""
    if recon == "bce":
        e = F.binary_cross_entropy(xhat.clamp(1e-6, 1 - 1e-6), x, reduction="none")
    else:
        e = (xhat - x) ** 2
    rec = (e * m).sum(1)
    kl_dim = -0.5 * (1 + logvar - mu ** 2 - logvar.exp())               # per latent dimension
    sq = (((xhat - x) ** 2) * m).sum(1)
    return rec, kl_dim.sum(1), kl_dim, sq


def ks_uniform(v):
    """Kolmogorov-Smirnov distance between the samples v and the uniform distribution on [0, 1]."""
    v = np.sort(np.asarray(v, dtype=float)); n = len(v); i = np.arange(1, n + 1)
    return float(max(np.max(i / n - v), np.max(v - (i - 1) / n)))


def coverage10(v):
    """share of the 10 equal bins of [0, 1] that contain at least one sample."""
    return len(set(np.minimum((np.asarray(v) * 10).astype(int), 9).tolist())) / 10.0


# ---------------------------------------------------------------- training
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["vae", "cvae"], help="required for training; read from best.pt with --eval-only")
    ap.add_argument("--data-dir", type=Path, required=True, help="phase7 folder with train.csv, val.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--latent", type=int, default=4)
    ap.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    ap.add_argument("--recon", choices=["bce", "mse"], default="bce")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=50, help="epochs of linear KL warm-up from 0 to beta")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=60, help="early stopping on val loss after warm-up")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gen-samples", type=int, default=500)
    ap.add_argument("--eval-only", action="store_true",
                    help="no training: load best.pt from --out and redo summary, generation check and curves")
    a = ap.parse_args()
    if not a.eval_only and a.mode is None:
        ap.error("--mode is required for training")
    if a.eval_only:
        bp = a.out / "best.pt"
        if not bp.exists():
            sys.exit("--eval-only: {} not found".format(bp))
        try:
            ck0 = torch.load(bp, map_location="cpu", weights_only=False)
        except TypeError:
            ck0 = torch.load(bp, map_location="cpu")
        for k in ("mode", "latent", "hidden", "recon", "beta", "seed"):
            setattr(a, k, ck0["config"][k])
        print("eval-only: {} (mode {}, beta {}, seed {}, best epoch {})".format(bp, a.mode, a.beta, a.seed, ck0["epoch"]))

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True, warn_only=True) if hasattr(torch, "use_deterministic_algorithms") else None
    dev = torch.device("cpu")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "checkpoints").mkdir(exist_ok=True)

    Xtr, Ctr, Mtr, meta_tr, names = load_split(a.data_dir / "train.csv")
    Xva, Cva, Mva, meta_va, _ = load_split(a.data_dir / "val.csv")
    print("train {} examples, val {} examples, x {} values, c {} values".format(len(Xtr), len(Xva), Xtr.shape[1], Ctr.shape[1]))
    T = lambda z: torch.tensor(z, device=dev)
    Xtr, Ctr, Mtr, Xva, Cva, Mva = map(T, (Xtr, Ctr, Mtr, Xva, Cva, Mva))

    def conds(C, M):
        if a.mode == "cvae":
            return C, C                                   # encoder and decoder both see c
        return M, C[:, :0]                                # vae: encoder sees the mask only, decoder nothing

    ec_dim = Ctr.shape[1] if a.mode == "cvae" else Mtr.shape[1]
    dc_dim = Ctr.shape[1] if a.mode == "cvae" else 0
    model = VAE(19, ec_dim, dc_dim, a.latent, a.hidden).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    n_par = sum(p.numel() for p in model.parameters())
    print("model: {} | latent {} | hidden {} | {} parameters | recon {} | beta {} (warm-up {} epochs)".format(
        a.mode, a.latent, a.hidden, n_par, a.recon, a.beta, a.warmup))

    cfg = dict(vars(a)); cfg["data_dir"] = str(a.data_dir); cfg["out"] = str(a.out)
    cfg.update(dict(parameters=n_par, encoder_input=19 + ec_dim, decoder_input=a.latent + dc_dim,
                    train_examples=len(Xtr), val_examples=len(Xva),
                    data_sha256={f: sha256(a.data_dir / f) for f in ("train.csv", "val.csv")},
                    torch=torch.__version__, numpy=np.__version__, python=platform.python_version()))
    if not a.eval_only:
        json.dump(cfg, open(a.out / "config.json", "w"), indent=1)

    @torch.no_grad()
    def evaluate(X, C, M, beta):
        model.eval()
        ec, dc = conds(C, M)
        mu, logvar = model.encode(X, ec)
        xhat = model.decode(mu, dc)                                   # deterministic: decode the mean
        rec, kl, kl_dim, sq = losses(xhat, X, M, mu, logvar, a.recon)
        n_slots = M.sum()
        return dict(loss=float((rec + beta * kl).mean()), recon=float(rec.mean()), kl=float(kl.mean()),
                    mse_per_slot=float(sq.sum() / n_slots), kl_dim=kl_dim.mean(0).tolist())

    best, best_ep, wait, t0 = float("inf"), 0, 0, time.time()
    g = torch.Generator().manual_seed(a.seed)
    if a.eval_only:
        best_ep = ck0["epoch"]
        old = json.load(open(a.out / "summary.json")) if (a.out / "summary.json").exists() else {}
        ep = old.get("epochs_run", best_ep)
    else:
        log = open(a.out / "losses.csv", "w", newline="")
        w = csv.writer(log)
        w.writerow(["epoch", "beta", "train_loss", "train_recon", "train_kl", "val_loss", "val_recon", "val_kl", "val_mse_per_slot", "seconds"])
        for ep in range(1, a.epochs + 1):
            beta = a.beta * min(1.0, ep / a.warmup) if a.warmup > 0 else a.beta
            model.train()
            perm = torch.randperm(len(Xtr), generator=g)
            s_loss = s_rec = s_kl = 0.0
            for i in range(0, len(Xtr), a.batch):
                idx = perm[i:i + a.batch]
                x, c, m = Xtr[idx], Ctr[idx], Mtr[idx]
                ec, dc = conds(c, m)
                xhat, mu, logvar = model(x, ec, dc)
                rec, kl, _, _ = losses(xhat, x, m, mu, logvar, a.recon)
                loss = (rec + beta * kl).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                s_loss += float(loss) * len(idx); s_rec += float(rec.sum()); s_kl += float(kl.sum())
            n = len(Xtr)
            va = evaluate(Xva, Cva, Mva, a.beta)                          # validation always with the full beta
            w.writerow([ep, round(beta, 4), round(s_loss / n, 5), round(s_rec / n, 5), round(s_kl / n, 5),
                        round(va["loss"], 5), round(va["recon"], 5), round(va["kl"], 5), round(va["mse_per_slot"], 6),
                        round(time.time() - t0, 1)])
            log.flush()
            state = dict(epoch=ep, model=model.state_dict(), optimizer=opt.state_dict(), config=cfg)
            if ep >= a.warmup and va["loss"] < best:
                best, best_ep, wait = va["loss"], ep, 0
                torch.save(state, a.out / "best.pt")
            elif ep >= a.warmup:
                wait += 1
            if ep % a.save_every == 0:
                torch.save(state, a.out / "checkpoints" / "epoch_{:03d}.pt".format(ep))
            if ep == 1 or ep % 25 == 0:
                print("  epoch {:>3}  beta {:.2f}  train {:.4f} (rec {:.4f} kl {:.4f})  val {:.4f} (rec {:.4f} kl {:.4f})  val mse/slot {:.4f}".format(
                    ep, beta, s_loss / n, s_rec / n, s_kl / n, va["loss"], va["recon"], va["kl"], va["mse_per_slot"]))
            if ep >= a.warmup and wait >= a.patience:
                print("  early stop at epoch {} (no val improvement for {} epochs)".format(ep, a.patience))
                break
        log.close()
        torch.save(state, a.out / "last.pt")
        if not (a.out / "best.pt").exists():
            torch.save(state, a.out / "best.pt"); best_ep = ep

    # ------------------------------------------------------------ summary with the best model
    try:
        ck = torch.load(a.out / "best.pt", map_location=dev, weights_only=False)
    except TypeError:                                                  # older PyTorch without weights_only
        ck = torch.load(a.out / "best.pt", map_location=dev)
    model.load_state_dict(ck["model"])
    va = evaluate(Xva, Cva, Mva, a.beta)
    tr = evaluate(Xtr, Ctr, Mtr, a.beta)
    active = [d for d, v in enumerate(va["kl_dim"]) if v > 0.01]
    # reference: mean squared error if every value were predicted as 0.5 (no information) = about 1/12
    ref = float((((Xva - 0.5) ** 2) * Mva).sum() / Mva.sum())
    secs = old.get("seconds") if a.eval_only and old.get("seconds") is not None else round(time.time() - t0, 1)
    summ = dict(best_epoch=best_ep, epochs_run=ep, seconds=secs,
                train=dict((k, round(v, 5)) for k, v in tr.items() if k != "kl_dim"),
                val=dict((k, round(v, 5)) for k, v in va.items() if k != "kl_dim"),
                val_kl_per_latent_dim=[round(v, 4) for v in va["kl_dim"]],
                active_latent_dims=len(active), val_mse_if_predicting_0_5=round(ref, 5))

    # ------------------------------------------------------------ generation check
    model.eval()
    gen_rows = []
    with torch.no_grad():
        tids = sorted({m_["template_id"] for m_ in meta_va})
        for t in tids:
            i = next(k for k, m_ in enumerate(meta_va) if m_["template_id"] == t)
            mask = Mva[i]
            stats = {}
            # the same latent samples are decoded with y = 1 and y = 0, so their difference is the effect of y only
            wz = torch.randn(a.gen_samples, a.latent, generator=torch.Generator().manual_seed(a.seed * 1000 + t))
            for y in (1.0, 0.0):
                c = Cva[i].clone()
                c[names["y_index_in_c"]] = y
                dc = c.repeat(a.gen_samples, 1) if a.mode == "cvae" else c.repeat(a.gen_samples, 1)[:, :0]
                xg = model.decode(wz, dc)
                sel = xg[:, mask > 0].cpu().numpy()
                stats[y] = (sel.mean(0).tolist(), sel.std(0).tolist(),
                            [ks_uniform(sel[:, k]) for k in range(sel.shape[1])],
                            [coverage10(sel[:, k]) for k in range(sel.shape[1])])
            slots = [names["x"][j][2:] for j in range(19) if mask[j] > 0]
            for k, s in enumerate(slots):
                gen_rows.append([t, s, round(stats[1.0][0][k], 4), round(stats[1.0][1][k], 4),
                                 round(stats[1.0][2][k], 4), round(stats[1.0][3][k], 2),
                                 round(stats[0.0][0][k], 4), round(stats[0.0][1][k], 4)])
    with open(a.out / "generation_check.csv", "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["template_id", "slot", "mean_y1", "std_y1", "ks_vs_uniform_y1", "coverage10_y1", "mean_y0", "std_y0"])
        cw.writerows(gen_rows)
    stds = [r[3] for r in gen_rows]; diffs = [abs(r[2] - r[6]) for r in gen_rows]
    ref_rng = np.random.RandomState(a.seed)
    ref_ks = float(np.mean([ks_uniform(ref_rng.rand(a.gen_samples)) for _ in range(200)]))
    summ["generation"] = dict(samples_per_template=a.gen_samples, val_templates=len(tids),
                              mean_std_of_generated_values=round(float(np.mean(stds)), 4),
                              uniform_std_reference=round(1 / math.sqrt(12), 4),
                              mean_ks_vs_uniform=round(float(np.mean([r[4] for r in gen_rows])), 4),
                              ks_reference_for_true_uniform_samples=round(ref_ks, 4),
                              mean_coverage_of_10_bins=round(float(np.mean([r[5] for r in gen_rows])), 3),
                              mean_abs_difference_y1_vs_y0=round(float(np.mean(diffs)), 4),
                              all_values_inside_0_1=True)
    json.dump(summ, open(a.out / "summary.json", "w"), indent=1)

    print("\nBEST epoch {} of {} ({:.0f} s)".format(best_ep, ep, secs))
    print("  val loss {:.4f}  recon {:.4f}  KL {:.4f}  mse/slot {:.4f}  (predicting 0.5 everywhere: {:.4f})".format(
        va["loss"], va["recon"], va["kl"], va["mse_per_slot"], ref))
    print("  train loss {:.4f}  recon {:.4f}  KL {:.4f}  mse/slot {:.4f}".format(tr["loss"], tr["recon"], tr["kl"], tr["mse_per_slot"]))
    print("  KL per latent dim (val): {}  -> active dims: {} of {}".format(
        " ".join("{:.3f}".format(v) for v in va["kl_dim"]), len(active), a.latent))
    G = summ["generation"]
    print("  generation (prior samples, val templates): std of values {:.3f} (uniform {:.3f}) | KS distance to uniform {:.3f} (true uniform {:.3f}) | 10-bin coverage {:.2f} | mean |y=1 - y=0| {:.4f}".format(
        G["mean_std_of_generated_values"], G["uniform_std_reference"], G["mean_ks_vs_uniform"], G["ks_reference_for_true_uniform_samples"],
        G["mean_coverage_of_10_bins"], G["mean_abs_difference_y1_vs_y0"]))

    plot(a.out)
    print("\nWritten to {}: config.json, losses.csv, best.pt, last.pt, checkpoints\\, curves.png, summary.json, generation_check.csv".format(a.out))


def plot(out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: curves.png not written"); return
    rows = list(csv.DictReader(open(out / "losses.csv")))
    ep = [int(r["epoch"]) for r in rows]
    col = lambda k: [float(r[k]) for r in rows]
    summ = json.load(open(out / "summary.json")) if (out / "summary.json").exists() else {}
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.2))
    axs[0].plot(ep, col("train_loss"), label="train (current beta)"); axs[0].plot(ep, col("val_loss"), label="val (full beta)")
    axs[0].set_title("total loss"); axs[0].legend(fontsize=8)
    axs[1].plot(ep, col("train_recon"), label="train"); axs[1].plot(ep, col("val_recon"), label="val"); axs[1].set_title("reconstruction"); axs[1].legend(fontsize=8)
    axs[2].plot(ep, col("train_kl"), label="train"); axs[2].plot(ep, col("val_kl"), label="val"); axs[2].set_title("KL"); axs[2].legend(fontsize=8)
    axs[3].plot(ep, col("val_mse_per_slot"), label="val MSE per slot")
    if "val_mse_if_predicting_0_5" in summ:
        axs[3].axhline(summ["val_mse_if_predicting_0_5"], ls="--", color="grey", label="predict 0.5")
    axs[3].set_title("val reconstruction MSE per slot"); axs[3].legend(fontsize=8)
    for ax in axs:
        ax.set_xlabel("epoch")
        if summ.get("best_epoch"):
            ax.axvline(summ["best_epoch"], color="red", lw=0.8, ls=":")
    fig.tight_layout(); fig.savefig(out / "curves.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--plot-only":
        plot(Path(sys.argv[2]))
    else:
        main()