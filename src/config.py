"""Paramètres (lus dans configs/*.yaml) et utilitaires communs."""
import os, random
from pathlib import Path
import numpy as np, torch, yaml

ROOT = Path(__file__).resolve().parents[1]
_cfg = yaml.safe_load(open(os.environ.get("CONFIG", ROOT / "configs/default.yaml"), encoding="utf-8"))
globals().update(_cfg)                      # DATASET, SIZE, SEEDS, époques...
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
OUT = str(ROOT / "results" / "run")
CKPT = str(ROOT / "results" / "checkpoints")
os.makedirs(OUT, exist_ok=True)
VFLIP = DATASET == "dermamnist"

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def save_ckpt(sd, path):
    os.makedirs(os.path.dirname(path), exist_ok=True); torch.save(sd, path)
