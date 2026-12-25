---
title: "Générer des images médicales contrôlées"
subtitle: "Rapport final"
author: "Fadwa Nhili"
lang: fr
---

# 1. Objectif

Générer des images dermatoscopiques synthétiques d'une classe choisie, puis vérifier leur qualité, leur utilité pour la classe rare et le risque de mémorisation.

# 2. Données

DermaMNIST (MedMNIST+, 64×64), dérivé de HAM10000, licence CC BY-NC 4.0. Découpage officiel : 7007 images en train, 1003 en validation et 2005 en test. La classe rare est le dermatofibrome : 80, 12 et 23 images.

![Distribution du train](../results/figures/distribution_classes.png){width=6in}

# 3. Méthode

Un même petit CNN sert à toutes les expériences. Son époque est choisie sur la validation (sauf en TSTR, dernière époque). Trois modèles génératifs sont entraînés sur le train uniquement : un CVAE (80 époques), un GAN conditionnel à discriminateur à projection (150 époques) et un générateur conditionné par pseudo-masque (60 époques). Les graines des classifieurs sont 0, 1 et 2.

# 4. Qualité des images

La distance de Fréchet est calculée sur les caractéristiques du classifieur de référence, après réduction à 16 dimensions. Ce n'est pas le FID officiel.

| Dermatofibrome | Réel (référence) | CVAE | GAN |
|---|---|---|---|
| Distance de Fréchet | 7,47 | 92,56 | 29,34 |
| Diversité | 8,43 | 6,20 | 6,95 |

Le GAN est meilleur que le CVAE dans les sept classes, mais reste loin de la référence réelle.

![CVAE](../results/examples/synthetiques_cvae.png){width=5in}

![GAN conditionnel](../results/examples/synthetiques_cgan.png){width=5in}

# 5. TSTR

| Entraînement | Accuracy | Balanced accuracy | Macro-F1 |
|---|---|---|---|
| Réel | 78,7 % | 62,8 % | 61,6 % |
| GAN | 51,5 % | 38,3 % | 27,4 % |
| CVAE | 18,9 % | 24,9 % | 13,0 % |

Les images synthétiques ne remplacent pas les images réelles.

# 6. Augmentation de la classe rare

| Méthode | Images ajoutées | Accuracy | Rappel rare | F1 rare |
|---|---|---|---|---|
| Baseline | 0 | 78,7 % | 40,6 % | 42,8 % |
| Poids de classe | 0 | 77,2 % | 56,5 % | 45,1 % |
| Duplication | 250 | 80,0 % | 55,1 % | 59,2 % |
| CVAE | 250 | 80,6 % | 44,9 % | 51,3 % |
| GAN | 250 | 80,7 % | 46,4 % | 48,8 % |

![Effet du nombre d'images ajoutées](../results/figures/effet_augmentation.png){width=6.3in}

Avec 1 000 images, l'écart de F1 rare face à la baseline est de +0,084 pour le CVAE (IC 95 % : −0,039 à +0,205) et de +0,020 pour le GAN (−0,100 à +0,126) : ces gains ne sont pas démontrés. Le GAN est significativement inférieur à la duplication (−0,121 ; de −0,217 à −0,037).

# 7. Mémorisation

Pour le dermatofibrome, le ratio médian des distances en pixels est de 1,06 pour le CVAE et de 0,92 pour le GAN, au-dessus du seuil d'alerte de 0,7. Toutes classes confondues, il varie de 0,77 à 1,06. Aucune mémorisation évidente n'est détectée, sans que son absence soit prouvée.

# 8. Contrôle par masque

Les pseudo-masques sont obtenus par seuillage d'Otsu. La lésion suit le masque central testé, mais les images varient très peu.

![Contrôle par masque](../results/examples/controle_par_masque.png){width=5in}

# 9. Limites et perspectives

Résolution de 64×64, un seul dataset, très peu d'images rares au test et aucune validation médicale. De mêmes lésions sont présentes dans plusieurs partitions de DermaMNIST, ce qui peut rendre les scores optimistes. Perspectives : 128×128, vrais masques, filtrage des images et modèles de diffusion.

# 10. Conclusion

La qualité visuelle ne garantit pas une meilleure classification. Dans ces essais, des méthodes simples (duplication, pondération) font au moins aussi bien que les modèles génératifs pour la classe rare.
