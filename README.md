# Projet 2 : générer des images médicales contrôlées

Génération d'images dermatoscopiques synthétiques (DermaMNIST 64×64) avec un CVAE et un GAN conditionnel, puis évaluation de leur utilité pour la classe rare (dermatofibrome).

> Projet pédagogique. Les images ne sont pas destinées au diagnostic.

## Installation

```bash
pip install -r requirements.txt
python data/download_data.py
```

## Lancement

Toutes les commandes se lancent depuis la racine du projet. Un GPU est recommandé.

```bash
python -m src.run_all                              # expérience complète
CONFIG=configs/quick.yaml python -m src.run_all    # test rapide
python -m demo.app                                 # application
```

Les générateurs sont rechargés depuis `results/checkpoints/` s'ils existent. Le test rapide les réentraîne et les remplace : sauvegardez vos fichiers .pt avant.

## Résultats principaux (moyenne de 3 graines)

| Méthode | Images ajoutées | Accuracy | Rappel rare | F1 rare |
|---|---|---|---|---|
| Baseline | 0 | 78,7 % | 40,6 % | 42,8 % |
| Poids de classe | 0 | 77,2 % | 56,5 % | 45,1 % |
| Duplication | 250 | 80,0 % | 55,1 % | 59,2 % |
| CVAE | 250 | 80,6 % | 44,9 % | 51,3 % |
| GAN | 250 | 80,7 % | 46,4 % | 48,8 % |

- Le GAN a une distance de Fréchet plus faible et une diversité plus élevée que le CVAE dans les 7 classes.
- La duplication donne le meilleur F1 rare, la pondération le meilleur rappel.
- Les gains du CVAE et du GAN face à la baseline ne sont pas démontrés (bootstrap à 1 000 images).
- Aucune mémorisation évidente détectée, sans preuve d'absence.

## Organisation

| Dossier | Contenu |
|---|---|
| notebooks/ | 01 données, 02 baseline, 03 modèles, 04 évaluation, 05 démo |
| src/ | Code réutilisable |
| configs/ | Paramètres |
| data/ | Téléchargement et fiche des données |
| results/ | Figures, tableaux, exemples issus du notebook original |
| demo/ | Application Gradio et scénario de la vidéo |
| report/ | Rapport final |
| docs/ | Licences, fiche du modèle, éthique |

## Auteures

Fadwa Nhili, Manal Mouhib, Imane Izmar
