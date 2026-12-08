# Notes de mise à jour — interface Streamlit

Cette révision conserve l'organisation générale, les pages et les fonctionnalités existantes. Les changements portent uniquement sur les ajustements d'interface demandés :

1. Harmonisation des couleurs des graphiques concernés avec la palette de l'application (bleu profond `#245b78`, turquoise `#168b86`, ambre `#d58b35`).
2. Suppression du titre interne redondant du graphique « Taux de défaillance selon le type de produit » ; le titre de section et son sous-titre restent visibles.
3. Conservation des sélecteurs de modèle et de stratégie dans « Performances du modèle » ; le modèle final retenu reste présenté dans « Expériences comparatives » uniquement.
4. Harmonisation des couleurs de la matrice de confusion, des indicateurs complémentaires et des courbes ROC / Precision-Recall.
5. Ajout d'un sélecteur de découpage 80/20, 75/25 ou 70/30 dans « Expériences comparatives », avec réévaluation de la configuration sélectionnée et affichage de ses métriques sur le test correspondant.
6. Harmonisation des couleurs du graphique de sensibilité du découpage apprentissage / test.

## Précautions méthodologiques

- Les découpages sont stratifiés et utilisent `random_state=42`.
- Le prétraitement et, le cas échéant, SMOTENC sont exécutés dans la pipeline d'apprentissage ; le jeu de test n'est pas rééchantillonné.
- Le seuil des stratégies rééquilibrées est calculé à partir des prédictions hors-fold du jeu d'apprentissage, jamais à partir du jeu de test.
- Le 80/20 reste le protocole de référence. Les découpages 75/25 et 70/30 sont des analyses de sensibilité et ne doivent pas servir à sélectionner le modèle final après consultation des résultats de test.
