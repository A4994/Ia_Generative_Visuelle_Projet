"""Entraînement des générateurs (rechargés si un checkpoint existe)."""
import copy, os
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .models import *
from .masks import pseudo_masks

def train_cvae(model, X, y, epochs, beta=BETA_VAE, alpha=SAMPLING_ALPHA, lr=5e-4, seed=0):
    set_seed(seed); opt = torch.optim.Adam(model.parameters(), lr=lr); hist = []
    for ep in range(epochs):
        model.train(); idx_all = class_balanced_indices(y, len(X), alpha); warm = min(1.0, (ep + 1) / max(1, epochs // 5))
        tr = tk = n = 0
        for i in range(0, len(idx_all), BATCH):
            idx = idx_all[i:i + BATCH]
            if len(idx) < 4: continue
            xb = augment(pm1(X[idx].to(device))); yb = y[idx].to(device)
            rec, mu, lv = model(xb, yb)
            r = F.mse_loss(rec, xb, reduction="sum") / len(xb)
            kl = -0.5 * torch.sum(1 + lv - mu.pow(2) - lv.exp()) / len(xb)
            loss = r + beta * warm * kl
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 10.0); opt.step()
            tr += r.item() * len(xb); tk += kl.item() * len(xb); n += len(xb)
        hist.append((tr / n, tk / n))
        if (ep + 1) % max(1, epochs // 10) == 0: print(f"[CVAE] ep {ep+1}/{epochs}  rec={tr/n:.1f}  KL={tk/n:.1f}")
    return hist

def daug(x):
    x = augment(x)
    b = (torch.rand(x.size(0), 1, 1, 1, device=x.device) - 0.5) * 0.4
    c = 1 + (torch.rand(x.size(0), 1, 1, 1, device=x.device) - 0.5) * 0.4
    return x * c + b

@torch.no_grad()
def ema_update(ema, model, d):
    for pe, p in zip(ema.parameters(), model.parameters()): pe.mul_(d).add_(p.detach(), alpha=1 - d)
    for be, b in zip(ema.buffers(), model.buffers()): be.copy_(b)

def train_cgan(G, D, G_ema, X, y, epochs, alpha=SAMPLING_ALPHA, lr=2e-4, seed=0, ema_decay=0.999, preview_every=25):
    set_seed(seed)
    oG = torch.optim.Adam(G.parameters(), lr, betas=(0.0, 0.9)); oD = torch.optim.Adam(D.parameters(), lr, betas=(0.0, 0.9))
    hist = []; zfix = torch.randn(K * 8, ZDIM, device=device); yfix = torch.arange(K, device=device).repeat_interleave(8)
    for ep in range(epochs):
        G.train(); D.train(); idx_all = class_balanced_indices(y, len(X), alpha); ld = lg = n = 0
        for i in range(0, len(idx_all), BATCH):
            idx = idx_all[i:i + BATCH]
            if len(idx) < 8: continue
            real = pm1(X[idx].to(device)); yb = y[idx].to(device); B = len(real)
            fake = G(torch.randn(B, ZDIM, device=device), yb)
            lD = F.relu(1 - D(daug(real), yb)).mean() + F.relu(1 + D(daug(fake.detach()), yb)).mean()
            oD.zero_grad(); lD.backward(); oD.step()
            lG = -D(daug(fake), yb).mean()
            oG.zero_grad(); lG.backward(); oG.step()
            ema_update(G_ema, G, ema_decay); ld += lD.item() * B; lg += lG.item() * B; n += B
        hist.append((ld / n, lg / n))
        if (ep + 1) % max(1, epochs // 10) == 0: print(f"[cGAN] ep {ep+1}/{epochs}  D={ld/n:.3f}  G={lg/n:.3f}")
        if (ep + 1) % preview_every == 0 and ep + 1 < epochs:
            G_ema.eval()
            with torch.no_grad(): show_grid(to01(G_ema(zfix[:K*8], yfix)), ncol=8, title=f"Aperçu cGAN (EMA) – époque {ep+1}", cell=0.9)
    return hist

def train_maskgan(Gm, Dm, X, M, y, epochs, alpha=SAMPLING_ALPHA, lam=20.0, lr=2e-4, seed=0):
    set_seed(seed)
    oG = torch.optim.Adam(Gm.parameters(), lr, betas=(0.5, 0.999)); oD = torch.optim.Adam(Dm.parameters(), lr, betas=(0.5, 0.999))
    for ep in range(epochs):
        Gm.train(); Dm.train(); idx_all = class_balanced_indices(y, len(X), alpha); lgs = n = 0
        for i in range(0, len(idx_all), BATCH):
            idx = idx_all[i:i + BATCH]
            if len(idx) < 8: continue
            xm = augment(torch.cat([pm1(X[idx]), M[idx]], 1).to(device)); x, m = xm[:, :C], xm[:, C:]; yb = y[idx].to(device)
            oh = F.one_hot(yb, K).float()[:, :, None, None].expand(-1, -1, SIZE, SIZE)
            fake = Gm(m, yb)
            lD = F.relu(1 - Dm(torch.cat([x, m, oh], 1))).mean() + F.relu(1 + Dm(torch.cat([fake.detach(), m, oh], 1))).mean()
            oD.zero_grad(); lD.backward(); oD.step()
            lG = -Dm(torch.cat([fake, m, oh], 1)).mean() + lam * F.l1_loss(fake, x)
            oG.zero_grad(); lG.backward(); oG.step(); lgs += lG.item() * len(x); n += len(x)
        if (ep + 1) % max(1, epochs // 6) == 0: print(f"[mask-GAN] ep {ep+1}/{epochs}  G={lgs/n:.3f}")

def _cached(model, name, fit):
    path = f"{CKPT}/{name}_{DATASET}_{SIZE}.pt"
    if os.path.exists(path) and not RETRAIN:
        model.load_state_dict(torch.load(path, map_location=device))
    else:
        fit(model); save_ckpt(model.state_dict(), path)
    return model.eval()

def get_generators():
    cvae = _cached(CVAE(C, K, ZDIM, SIZE).to(device), "cvae", lambda m: train_cvae(m, Xtr, ytr, VAE_EPOCHS))
    def fit_gan(ema):
        G = copy.deepcopy(ema).train(); D = Disc(C, K, SIZE).to(device)
        train_cgan(G, D, ema, Xtr, ytr, GAN_EPOCHS)
    G_ema = _cached(Gen(C, K, ZDIM, SIZE).to(device), "cgan", fit_gan)
    return cvae, G_ema

def get_mask_generator():
    def fit(m): train_maskgan(m, PatchD(C, K).to(device), Xtr, pseudo_masks(Xtr), ytr, MASK_EPOCHS)
    return _cached(MaskGen(C, K).to(device), "maskgan", fit)
