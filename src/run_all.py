"""Lance toute l'expérience : python -m src.run_all"""
import matplotlib; matplotlib.use("Agg")
from .evaluate import run_all
from .generate import load

if __name__ == "__main__":
    run_all()
    load(mask=True)
    print("Terminé : voir results/run/")
