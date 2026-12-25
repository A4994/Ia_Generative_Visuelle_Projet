"""Pseudo-masques (Otsu) et masques elliptiques."""
import numpy as np, torch, torch.nn.functional as F
from .config import SIZE

def otsu_threshold(g):
    hist, _ = np.histogram(g, bins=64, range=(0, 1)); p = hist / max(1, hist.sum())
    w = np.cumsum(p); mu = np.cumsum(p * np.arange(64)); sb = (mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    return (np.argmax(sb) + 1) / 64

def pseudo_masks(X):
    g = F.avg_pool2d(X.mean(1, keepdim=True), 3, 1, 1).numpy()
    M = np.stack([(g[i, 0] < otsu_threshold(g[i, 0])) for i in range(len(g))])[:, None].astype(np.float32)
    return (F.avg_pool2d(torch.from_numpy(M), 5, 1, 2) > 0.5).float()

def ellipse_mask(cx=0.5, cy=0.5, rx=0.25, ry=0.18, angle=0.0, size=None):
    size = size or SIZE; yy, xx = np.mgrid[0:size, 0:size] / (size - 1); xx, yy = xx - cx, yy - cy
    a = np.deg2rad(angle); xr = xx * np.cos(a) + yy * np.sin(a); yr = -xx * np.sin(a) + yy * np.cos(a)
    return torch.from_numpy(((xr / rx) ** 2 + (yr / ry) ** 2 <= 1).astype(np.float32))[None]
