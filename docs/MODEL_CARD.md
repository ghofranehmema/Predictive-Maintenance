# Model card — Maintenance prédictive AI4I 2020

## Usage prévu
Prototype pédagogique et outil d'aide à la décision pour une classification binaire ligne par ligne. Le modèle n'est pas un système de sécurité certifié, un contrôleur autonome, ni un estimateur de durée de vie restante.

## Données et cible
- Dataset : AI4I 2020, UCI ID 601.
- Taille : 10 000 observations, 14 colonnes.
- Cible : `Machine failure`.
- Défaillances : 339 (3,39 %).
- Variables d'entrée : Type, température de l'air, température du procédé, vitesse de rotation, couple et usure de l'outil.
- Exclusions : UDI, Product ID et indicateurs TWF/HDF/PWF/OSF/RNF.

## Modèles comparés
Régression logistique, Random Forest et SVM à noyau RBF. Trois stratégies de déséquilibre : aucune, `class_weight` et SMOTENC.

## Modèle livré
- Algorithme : Random Forest.
- Stratégie : class_weight.
- Seuil : 0.3145.
- Paramètres : `n_estimators=40`, `max_depth=10`, `min_samples_leaf=1`, `class_weight='balanced'`, `random_state=42`.

## Évaluation sur le jeu de test
- Accuracy : 0.9635
- Precision : 0.4779
- Recall : 0.7941
- F1 : 0.5967
- F2 : 0.7013
- ROC-AUC : 0.9568
- PR-AUC : 0.6209
- Matrice de confusion : TN=1873, FP=59, FN=14, TP=54.

## Limites et risques
- AI4I 2020 est un benchmark simulé.
- Les scores ne garantissent pas une panne réelle.
- La sortie SVM est une marge de décision et non une probabilité calibrée.
- L'importance des variables décrit une utilité prédictive et non une causalité.
- Une validation sur les données réelles du site, une surveillance de la dérive, une revue du seuil et une supervision humaine sont nécessaires avant un usage opérationnel.
