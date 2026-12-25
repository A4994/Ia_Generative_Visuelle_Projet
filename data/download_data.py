"""Télécharge DermaMNIST 64x64 (MedMNIST+) dans le cache medmnist."""
from medmnist import DermaMNIST
for split in ("train", "val", "test"):
    ds = DermaMNIST(split=split, download=True, size=64)
    print(split, len(ds))
