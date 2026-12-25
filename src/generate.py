"""Génération d'images synthétiques, bandeau SYNTHÉTIQUE et métadonnées PNG."""
import os
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo
from .train import *

GENS = {"cvae": "CVAE", "cgan": "GAN conditionnel"}
cvae = G_ema = Gm = None

def load(mask=False):
    global cvae, G_ema, Gm
    if cvae is None: cvae, G_ema = get_generators()
    if mask and Gm is None: Gm = get_mask_generator()

@torch.no_grad()
def synth(model_name, labels, seed=0, bs=500):
    """Génère des images SYNTHÉTIQUES dans [0,1] pour une liste d'étiquettes."""
    g = torch.Generator().manual_seed(seed); labels = torch.as_tensor(labels); out = []
    for i in range(0, len(labels), bs):
        yb = labels[i:i + bs].to(device); z = torch.randn(len(yb), ZDIM, generator=g).to(device)
        x = cvae.decode(z, yb) if model_name == "cvae" else G_ema(z, yb)
        out.append(to01(x).cpu())
    return torch.cat(out)

@torch.no_grad()
def synth_from_mask(mask, label, n=4, seed=0):
    """mask : tenseur (1,H,W) ou (H,W) dans [0,1] ; renvoie n images synthétiques (n,C,H,W) dans [0,1]."""
    g = torch.Generator().manual_seed(seed); mask = torch.as_tensor(mask).float().reshape(1, 1, SIZE, SIZE).repeat(n, 1, 1, 1).to(device)
    z = torch.randn(n, Gm.nz, generator=g).to(device); y = torch.full((n,), label, dtype=torch.long, device=device)
    return to01(Gm(mask, y, z)).cpu()

def watermark(img01, scale=4, text="SYNTHÉTIQUE"):
    a = (img01.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    im = Image.fromarray(a[..., 0] if a.shape[2] == 1 else a).convert("RGB").resize((SIZE * scale, SIZE * scale), Image.BICUBIC)
    d = ImageDraw.Draw(im); H, Wd = im.height, im.width; band = max(16, int(H * 0.13))
    d.rectangle([0, H - band, Wd, H], fill=(190, 0, 0))
    font = None
    for fn in ["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf", "Arial.ttf"]:
        try: font = ImageFont.truetype(fn, int(band * 0.6)); break
        except Exception: pass
    if font is None: font = ImageFont.load_default()
    bb = d.textbbox((0, 0), text, font=font); tw, th = bb[2] - bb[0], bb[3] - bb[1]
    d.text(((Wd - tw) // 2 - bb[0], H - band + (band - th) // 2 - bb[1]), text, fill=(255, 255, 255), font=font)
    return im

def save_synthetic(im, path):
    os.makedirs(os.path.dirname(path), exist_ok=True); meta = PngInfo(); meta.add_text("synthetic", "true"); meta.add_text("generator", "projet2-demo"); im.save(path, pnginfo=meta)
