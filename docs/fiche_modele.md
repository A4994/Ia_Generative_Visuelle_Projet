# Fiche du modèle

| Élément | CVAE | GAN conditionnel | Mask-GAN |
|---|---|---|---|
| Entrée | bruit (128) + classe | bruit (128) + classe | masque + classe + bruit (8) |
| Architecture | encodeur-décodeur convolutif | projection, normalisation spectrale, EMA | type pix2pix |
| Perte | reconstruction + 0,5 KL | hinge | hinge + 20 × L1 |
| Époques | 80 | 150 | 60 |

**Données :** 7007 images d'entraînement. **Usage prévu :** apprentissage et expérimentation. **Usages exclus :** diagnostic, décision médicale, présentation d'images comme réelles.

**Limites :** résolution 64×64, un seul dataset, 23 dermatofibromes au test, pseudo-masques approximatifs, diversité insuffisante, aucune validation médicale.
