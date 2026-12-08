# Rapport de projet — Maintenance prédictive AI4I 2020

## 1. Compréhension métier

Le projet traite la maintenance prédictive dans le contexte de l'industrie 4.0. Une défaillance non anticipée peut provoquer un arrêt de production, des coûts d'intervention et des risques opérationnels. La problématique consiste à prédire la présence d'une défaillance à partir des paramètres de fonctionnement d'une machine.

Il s'agit d'un problème de **classification binaire** : `Machine failure = 0` indique un fonctionnement sans défaillance observée et `Machine failure = 1` indique une défaillance.

L'objectif est d'identifier les signaux associés aux défaillances, comparer plusieurs algorithmes, analyser les erreurs et proposer une interface de démonstration.

## 2. Compréhension des données

Le projet utilise le dataset **AI4I 2020 Predictive Maintenance**, UCI ID 601. Il contient 10 000 observations et 14 variables. La cible compte 339 défaillances, soit 3.39% des observations. La classe normale représente 96.61%.

Les variables opérationnelles utilisées sont `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]` et `Tool wear [min]`.

Les identifiants `UDI` et `Product ID` sont exclus. Les indicateurs `TWF`, `HDF`, `PWF`, `OSF` et `RNF` sont également exclus des variables explicatives car ils décrivent des modes de panne et risquent de divulguer directement des informations sur la cible.

L'exploration étudie les dimensions, types, statistiques descriptives, valeurs manquantes, doublons, valeurs atypiques, distributions, corrélations, taux de défaillance par type de produit et modes de panne.

## 3. Préparation des données

Le découpage principal est stratifié à 80 % pour l'apprentissage et 20 % pour le test, avec `random_state=42`. Il produit 271 défaillances dans l'ensemble d'apprentissage et 68 dans l'ensemble de test.

Les variables numériques sont standardisées et `Type` est encodée en one-hot. Les transformations sont placées dans des pipelines pour éviter d'apprendre les paramètres de prétraitement à partir du test.

Trois stratégies sont comparées :
- **Sans équilibrage** : distribution originale des classes.
- **class_weight** : pondération des classes minoritaires dans l'algorithme.
- **SMOTENC** : génération d'exemples minoritaires synthétiques en tenant compte de la variable catégorielle `Type`. L'objectif 50/50 concerne uniquement les sous-ensembles d'apprentissage, jamais le jeu de test.

La validation croisée stratifiée utilise cinq folds. SMOTENC est appliqué à l'intérieur de chaque fold d'entraînement.

## 4. Modélisation

Trois familles d'algorithmes sont étudiées :
1. **Régression logistique** : référence linéaire, interprétable et adaptée à une classification binaire.
2. **Random Forest** : ensemble d'arbres, capable de modéliser des relations non linéaires.
3. **SVM RBF** : classifieur à marge utilisant un noyau non linéaire.

Les hyperparamètres sont optimisés par GridSearchCV stratifié sur le train pour chaque famille de modèles. Les paramètres retenus sont conservés entre les trois stratégies de déséquilibre afin que la comparaison mette l'accent sur l'effet de ces stratégies.

Le tableau suivant résume les neuf configurations. Le F1 hors-fold, calculé sur les prédictions obtenues lorsque chaque observation est laissée de côté pendant l'entraînement, est utilisé pour comparer les configurations ; les autres mesures sont calculées sur le jeu de test.

| Modèle | Stratégie | F1 hors-fold | Précision test | Rappel test | F1 test | F2 test |
|---|---|---:|---:|---:|---:|---:|
| Régression logistique | sans équilibrage | 0.333 | 0.615 | 0.118 | 0.198 | 0.140 |
| Régression logistique | class_weight | 0.234 | 0.348 | 0.574 | 0.433 | 0.508 |
| Régression logistique | SMOTENC | 0.234 | 0.271 | 0.559 | 0.365 | 0.461 |
| Random Forest | sans équilibrage | 0.578 | 0.829 | 0.426 | 0.563 | 0.472 |
| Random Forest | class_weight | 0.603 | 0.478 | 0.794 | 0.597 | 0.701 |
| Random Forest | SMOTENC | 0.520 | 0.331 | 0.853 | 0.477 | 0.649 |
| SVM RBF | sans équilibrage | 0.473 | 0.880 | 0.324 | 0.473 | 0.370 |
| SVM RBF | class_weight | 0.445 | 0.390 | 0.809 | 0.526 | 0.666 |
| SVM RBF | SMOTENC | 0.447 | 0.468 | 0.765 | 0.581 | 0.679 |

## 5. Évaluation

L'accuracy seule ne suffit pas compte tenu du déséquilibre de classes. L'analyse inclut la précision, le rappel, F1, F2, ROC-AUC, PR-AUC, Balanced Accuracy, spécificité, MCC et les matrices de confusion.

La sélection est fondée sur le F1 hors-fold calculé sur les données d'apprentissage avec le seuil de référence. Les seuils des stratégies `class_weight` et `SMOTENC` sont ajustés sur des prédictions hors-fold du train en maximisant le F2. Le seuil standard 0,5 est conservé pour les configurations sans équilibrage. Pour le SVM, la sortie est une marge de décision ; le seuil zéro est le seuil de référence et les seuils optimisés restent exprimés sur l'échelle de marge.

### Configuration retenue

- Modèle : **Random Forest**
- Stratégie : **class_weight**
- Seuil : **0.3145**
- Accuracy : 0.9635
- Précision : 0.4779
- Rappel : 0.7941
- F1 : 0.5967
- F2 : 0.7013
- ROC-AUC : 0.9568
- PR-AUC : 0.6209

Matrice de confusion : TN=1873, FP=59, FN=14, TP=54.

Cette configuration détecte 54 défaillances sur les 68 présentes dans le jeu de test et en manque 14. Elle génère 59 fausses alertes. Le rappel élevé doit être mis en regard du nombre de fausses alertes, car celles-ci peuvent entraîner des inspections inutiles. Le choix final dépend donc des coûts opérationnels respectifs des pannes manquées et des interventions déclenchées à tort.

### Sensibilité du découpage

Les proportions 80/20, 75/25 et 70/30 sont comparées uniquement en nombre d'observations et de défaillances disponibles. Le 80/20 reste le seul protocole de test final ; les découpages secondaires ne servent pas à sélectionner le modèle.

## 6. Déploiement et valorisation

Le pipeline final est exporté dans `artifacts/final_model.joblib`. Les paramètres, le seuil et les métriques sont consignés dans `artifacts/model_metadata.json`. L'application Streamlit propose :
- une vue d'ensemble du dataset et des modes de défaillance ;
- une exploration des variables et de la qualité des données ;
- une page de performance avec sélection du modèle et de la stratégie ;
- une comparaison graphique des neuf configurations ;
- un diagnostic interactif à partir des paramètres d'une machine ;
- une analyse de l'importance des variables par permutation.

Le scénario de démonstration consiste à saisir les paramètres d'une machine, calculer un score de décision, comparer ce score au seuil et présenter un niveau de vigilance. Une alerte doit être vérifiée par une personne qualifiée.

## Limites et conditions d'utilisation

AI4I 2020 est un dataset simulé. Les résultats ne garantissent pas les mêmes performances sur une installation industrielle réelle. Le modèle n'est ni un système certifié de sécurité, ni un modèle de durée de vie restante. Une utilisation opérationnelle nécessite une validation sur des données réelles du site, un contrôle de la qualité des capteurs, une surveillance de la dérive, une revue du seuil selon les coûts métier et une supervision humaine.
