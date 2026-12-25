"""Qualité, TSTR, augmentation de la classe rare, bootstrap et mémorisation."""
import math
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.decomposition import PCA
from .classifier import *
from .generate import synth, load, GENS

cols = ["acc", "bal_acc", "macro_f1", "rare_recall", "rare_precision", "rare_f1", "rare_auc"]
Xho = torch.cat([Xva, Xte]); yho = torch.cat([yva, yte])
clf_ref = None
flat = lambda X: X.flatten(1) / math.sqrt(X[0].numel())

def frechet(f1, f2, eps=1e-6):
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1 = np.cov(f1, rowvar=False) + eps * np.eye(f1.shape[1]); s2 = np.cov(f2, rowvar=False) + eps * np.eye(f2.shape[1])
    ev = np.linalg.eigvals(s1 @ s2)                       # valeurs propres réelles >= 0 (produit de matrices PSD)
    tr_covmean = np.sqrt(np.clip(ev.real, 0, None)).sum()  # tr((s1 s2)^(1/2)) sans scipy.linalg.sqrtm
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr_covmean)

def mean_pairwise(f, n=300):
    f = torch.from_numpy(f[:n]); d = torch.cdist(f, f); return float(d.sum() / (len(f) * (len(f) - 1)))

def _rare_metrics(yt, pred, rare):
    tp = ((pred == rare) & (yt == rare)).sum(); fp = ((pred == rare) & (yt != rare)).sum(); fn = ((pred != rare) & (yt == rare)).sum()
    return dict(rare_f1=2 * tp / max(1, 2 * tp + fp + fn), rare_recall=tp / max(1, tp + fn))

def bootstrap_diff(keyA, keyB, metric="rare_f1", n_boot=1000):
    """Différence moyenne (A - B) sur les graines, avec IC 95 % par bootstrap des images de test."""
    yt = yte.numpy(); PA = [store[(keyA[0], keyA[1], s)].argmax(1) for s in SEEDS]; PB = [store[(keyB[0], keyB[1], s)].argmax(1) for s in SEEDS]
    rng = np.random.default_rng(0); d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(yt), len(yt))
        a = np.mean([_rare_metrics(yt[i], p[i], RARE_CLASS)[metric] for p in PA]); b = np.mean([_rare_metrics(yt[i], p[i], RARE_CLASS)[metric] for p in PB])
        d.append(a - b)
    return np.mean(d), np.percentile(d, [2.5, 97.5])

def l2n(f): f = torch.from_numpy(f); return F.normalize(f, dim=1)

def nn_dist(A, B, exclude_self=False, bs=256):
    A, B = A.to(device), B.to(device); dists, idxs = [], []
    for i in range(0, len(A), bs):
        d = torch.cdist(A[i:i + bs], B)
        if exclude_self: d[torch.arange(d.size(0)), torch.arange(i, i + d.size(0))] = float("inf")
        v, j = d.min(1); dists.append(v.cpu()); idxs.append(j.cpu())
    return torch.cat(dists).numpy(), torch.cat(idxs).numpy()

def feats_cos(X): return l2n(extract_features(clf_ref, X))

def memo_stats(gen_name, c, n_gen=300, seed=21, space="pixel"):
    Xg = synth(gen_name, torch.full((n_gen,), c), seed=seed)
    Xt, Xh = Xtr[ytr == c], Xho[yho == c]
    rep = (lambda X: flat(X)) if space == "pixel" else feats_cos
    Rg, Rt, Rh = rep(Xg), rep(Xt), rep(Xh)
    d_gen, j = nn_dist(Rg, Rt); d_ref, _ = nn_dist(Rh, Rt)
    d_loo, _ = nn_dist(Rt, Rt, exclude_self=True) if len(Rt) > 1 else (np.array([np.nan]), None)
    return dict(d_gen=d_gen, d_ref=d_ref, d_loo=d_loo, nn=j, Xg=Xg, Xt=Xt,
                ratio=float(np.median(d_gen) / np.median(d_ref)), p5=float((d_gen < np.percentile(d_ref, 5)).mean()))

def baseline():
    global clf_ref
    for s in SEEDS:
        m = run_config("baseline", 0, s)
        if s == SEEDS[0]:
            clf_ref = m; save_ckpt(m.state_dict(), f"{CKPT}/clf_ref.pt")

def quality():
    f_tr = extract_features(clf_ref, Xtr); pca = PCA(16, random_state=0).fit(f_tr)
    f_ho = pca.transform(extract_features(clf_ref, Xho)); rows = []
    for c in range(K):
        ftr = pca.transform(f_tr[(ytr == c).numpy()]); fho = f_ho[(yho == c).numpy()]
        row = dict(classe=class_names[c], FD_plancher=frechet(ftr, fho), div_reel=mean_pairwise(ftr.astype(np.float32)))
        for g in GENS:
            fg = pca.transform(extract_features(clf_ref, synth(g, torch.full((500,), c), seed=7)))
            row[f"FD_{g}"] = frechet(fg, fho); row[f"div_{g}"] = mean_pairwise(fg.astype(np.float32))
        rows.append(row)
    return pd.DataFrame(rows)

def tstr():
    ys = torch.arange(K).repeat_interleave(N_TSTR_PER_CLASS)
    for g in GENS:
        Xs = synth(g, ys, seed=11)
        for s in SEEDS:
            p = predict_proba(train_classifier(Xs, ys, Xva, yva, seed=s, select="last"), Xte)
            results.append(dict(method=f"TSTR_{g}", n_syn=len(Xs), seed=s, **metrics(yte.numpy(), p)))

def augmentation():
    pool = {g: synth(g, torch.full((max(N_SYN_LIST),), RARE_CLASS), seed=123) for g in GENS}
    for s in SEEDS:
        run_config("poids_classe", 0, s, class_weight=True)
        for n in N_SYN_LIST:
            gen = torch.Generator().manual_seed(1000 + s)
            run_config("duplication", n, s, Xextra=Xtr[rare_idx[torch.randint(len(rare_idx), (n,), generator=gen)]])
            for g in GENS: run_config(g, n, s, Xextra=pool[g][:n])

def bootstrap():
    n, rows = N_SYN_LIST[-1], []
    for g in GENS:
        for ref in [("baseline", 0), ("duplication", n)]:
            for met in ["rare_f1", "rare_recall"]:
                mu, ci = bootstrap_diff((g, n), ref, met)
                rows.append(dict(modele=g, reference=ref[0], mesure=met, delta=mu, ic_bas=ci[0], ic_haut=ci[1]))
    return pd.DataFrame(rows)

def memorisation():
    rows = []
    for g in GENS:
        for c in range(K):
            for sp in ["pixel", "features"]:
                r = memo_stats(g, c, space=sp)
                rows.append(dict(modele=g, classe=class_names[c], espace=sp, ratio_med=r["ratio"], frac_sous_p5=r["p5"]))
    return pd.DataFrame(rows)

def run_all():
    load()
    baseline()
    quality().round(3).to_csv(f"{OUT}/qualite_FD_diversite.csv", index=False)
    tstr(); augmentation()
    df = pd.DataFrame(results); df.to_csv(f"{OUT}/resultats_bruts.csv", index=False)
    df.groupby(["method", "n_syn"])[cols].mean().round(3).to_csv(f"{OUT}/resultats_moyennes.csv")
    bootstrap().round(3).to_csv(f"{OUT}/bootstrap.csv", index=False)
    memorisation().round(3).to_csv(f"{OUT}/memorisation.csv", index=False)
