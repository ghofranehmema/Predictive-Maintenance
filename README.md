# Maintenance prédictive — AI4I 2020

Application Streamlit d'aide à la décision pour la détection des défaillances de machines.

## Lancer l'application

Depuis ce dossier :

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Reproduire les expériences

```bash
python experiments.py
python -m unittest discover -s tests -v
```

Le script entraîne et compare trois modèles de classification :
- Régression logistique ;
- Random Forest ;
- SVM à noyau RBF.

Pour chaque famille, trois stratégies de gestion du déséquilibre sont évaluées : sans équilibrage, `class_weight="balanced"` et SMOTENC. Les hyperparamètres sont optimisés par GridSearchCV stratifié sur le jeu d'apprentissage pour chaque famille de modèles. Les paramètres retenus sont conservés entre les stratégies afin d'isoler l'effet de la méthode de gestion du déséquilibre.

Le protocole principal est un découpage stratifié 80/20 et une validation croisée stratifiée à 5 folds. Les seuils des configurations rééquilibrées sont choisis à partir des prédictions hors-fold du train en maximisant le F2. Le jeu de test n'est jamais rééchantillonné et n'est pas utilisé pour sélectionner le modèle.

SMOTENC est intégré dans une pipeline imbalanced-learn : la variable `Type` reste catégorielle au moment du suréchantillonnage, puis elle est encodée en one-hot. Le SVM RBF utilise `decision_function` ; son seuil est une marge de décision et non une probabilité.

Les résultats (métriques, matrices de confusion, courbes ROC et Precision-Recall) sont enregistrés dans `artifacts/experiment_results.json`. Le pipeline retenu est exporté dans `artifacts/final_model.joblib`.

## Navigation dans Streamlit

- **Vue d'ensemble** : volume des données, fréquence des défaillances, modes de panne et taux par type de produit.
- **Explorer les données** : distributions, comparaison des états, modes de panne, qualité et corrélations.
- **Performances du modèle** : sélection du modèle et de la stratégie, indicateurs, matrice de confusion, courbes ROC et Precision-Recall.
- **Expériences comparatives** : comparaison graphique des neuf configurations, choix de métrique, courbes et analyse détaillée d'une configuration.
- **Diagnostic d'une machine** : score et niveau de vigilance à partir des paramètres saisis.
- **Variables influentes** : importance par permutation calculée sur le jeu de test.

## Organisation

- `data/ai4i2020.csv` : dataset AI4I 2020.
- `Notebook_Maintenance_Predictive_Updated_Simple.ipynb` : notebook suivant les six phases CRISP-DM.
- `experiments.py` : entraînement, validation croisée et comparaison des configurations.
- `streamlit_app.py` : application Streamlit.
- `app/logic.py` : chargement du modèle et fonction de prédiction.
- `artifacts/` : pipeline final, métadonnées et résultats expérimentaux.
- `docs/` : rapport méthodologique et model card.
- `tests/` : tests automatisés.

## Limites

AI4I 2020 est un jeu de données simulé. Le score ne constitue pas une garantie de panne réelle ni une estimation de durée de vie restante. Le prototype ne remplace pas les inspections, les procédures de sécurité ni l'expertise des équipes de maintenance. Une validation sur des données réelles du site est nécessaire avant toute utilisation opérationnelle.
