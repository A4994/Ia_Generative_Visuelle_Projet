# Réflexion éthique

- **Confusion avec le réel :** chaque image de démonstration porte un bandeau SYNTHÉTIQUE. Les PNG sauvegardés avec `save_synthetic` portent aussi la métadonnée `synthetic=true`. Un recadrage ou une conversion peut retirer ces marques.
- **Vie privée :** un générateur peut reproduire des images d'entraînement. Le test des plus proches voisins n'a rien montré d'évident, mais ne prouve pas l'absence de fuite.
- **Biais :** les données viennent de deux sites (Australie, Autriche). La représentativité des différents types de peau n'a pas été évaluée.
- **Fausse confiance :** une image réaliste n'est pas forcément juste médicalement ni utile au classifieur.
