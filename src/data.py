"""Chargement de DermaMNIST (découpage officiel) et augmentations."""
import math
import numpy as np, torch, matplotlib.pyplot as plt
import medmnist
from medmnist import INFO
from sklearn.model_selection import train_test_split
from .config import *

info = INFO[DATASET]
C = info["n_channels"]
class_names = {int(k): v for k, v in info["label"].items()}
K = len(class_names)
DataClass = getattr(medmnist, info["python_class"])
pm1 = lambda x: x * 2 - 1
to01 = lambda x: (x + 1) / 2

def load_split(split):
    ds = DataClass(split=split, download=True, size=SIZE)
    X = ds.imgs
    y = ds.labels.squeeze().astype(np.int64)
    if X.ndim == 3: X = X[..., None]
    X = torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255.0   # images dans [0, 1]
    return X, torch.from_numpy(y)

def show_grid(imgs, ncol=8, title=None, row_labels=None, cell=1.3):
    imgs = imgs.detach().cpu().clamp(0, 1)
    n = len(imgs); nr = math.ceil(n / ncol)
    fig, axes = plt.subplots(nr, ncol, figsize=(ncol * cell + (1.5 if row_labels else 0), nr * cell))
    axes = np.array(axes).reshape(-1)
    for ax in axes: ax.axis("off")
    for k, (ax, im) in enumerate(zip(axes, imgs)):
        a = im.permute(1, 2, 0).numpy()
        if a.shape[2] == 1: ax.imshow(a[..., 0], cmap="gray", vmin=0, vmax=1)
        else: ax.imshow(a)
        if row_labels is not None and k % ncol == 0:
            ax.text(-0.08, 0.5, row_labels[k // ncol][:22], transform=ax.transAxes, ha="right", va="center", fontsize=7)
    if title: fig.suptitle(title, fontsize=11)
    plt.tight_layout(); plt.show()

def augment(x):
    """Retournements aléatoires (valable pour des images dans n'importe quelle plage)."""
    f = torch.rand(x.size(0), 1, 1, 1, device=x.device) < 0.5
    x = torch.where(f, x.flip(3), x)
    if VFLIP:
        f = torch.rand(x.size(0), 1, 1, 1, device=x.device) < 0.5
        x = torch.where(f, x.flip(2), x)
    return x

def class_balanced_indices(y, n, alpha):
    cnt = torch.bincount(y, minlength=K).float()
    w = cnt[y] ** (-alpha)
    return torch.multinomial(w / w.sum(), n, replacement=True)

Xtr, ytr = load_split("train")
Xva, yva = load_split("val")
Xte, yte = load_split("test")
if len(Xtr) > MAX_TRAIN:
    idx, _ = train_test_split(np.arange(len(Xtr)), train_size=MAX_TRAIN, stratify=ytr.numpy(), random_state=0)
    idx = torch.from_numpy(np.sort(idx)); Xtr, ytr = Xtr[idx], ytr[idx]
counts = torch.bincount(ytr, minlength=K)
RARE_CLASS = int(counts.argmin())
rare_idx = torch.where(ytr == RARE_CLASS)[0]
