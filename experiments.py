"""Entraînement reproductible des modèles de maintenance prédictive AI4I 2020."""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import joblib
import sklearn
import imblearn

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline as SkPipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTENC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, fbeta_score,
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    matthews_corrcoef, confusion_matrix, roc_curve, precision_recall_curve
)

ROOT = Path(__file__).resolve().parent
TARGET = "Machine failure"
NUMERIC = [
    "Air temperature [K]", "Process temperature [K]",
    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"
]
CATEGORICAL = ["Type"]
EXCLUDED = ["UDI", "Product ID", TARGET, "TWF", "HDF", "PWF", "OSF", "RNF"]
MODEL_NAMES = ["Régression logistique", "Random Forest", "SVM RBF"]
STRATEGIES = ["sans équilibrage", "class_weight", "SMOTENC"]
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def make_pipeline(model_name, strategy):
    """Construit le prétraitement et le modèle dans une seule pipeline anti-fuite."""
    if strategy == "SMOTENC":
        # La variable Type reste catégorielle (codes entiers) pendant SMOTENC.
        before = ColumnTransformer([
            ("numerique", StandardScaler(), NUMERIC),
            ("type", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL)
        ], remainder="drop", verbose_feature_names_out=False)
        after = ColumnTransformer([
            ("numerique", "passthrough", list(range(len(NUMERIC)))),
            ("type", OneHotEncoder(handle_unknown="ignore"), [len(NUMERIC)])
        ], remainder="drop")
        sampler = SMOTENC(
            categorical_features=[len(NUMERIC)],
            sampling_strategy=1.0,
            random_state=42,
            k_neighbors=5
        )
        steps = [
            ("preparation_avant_smote", before),
            ("smotenc", sampler),
            ("encodage_final", after)
        ]
    else:
        prep = ColumnTransformer([
            ("numerique", StandardScaler(), NUMERIC),
            ("type", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
        ], remainder="drop")
        steps = [("pretraitement", prep)]

    weights = "balanced" if strategy == "class_weight" else None
    if model_name == "Régression logistique":
        estimator = LogisticRegression(
            class_weight=weights, max_iter=2500, random_state=42
        )
        grid = {"modele__C": [0.1, 1.0, 10.0]}
    elif model_name == "Random Forest":
        estimator = RandomForestClassifier(
            n_estimators=40, class_weight=weights,
            random_state=42, n_jobs=-1
        )
        grid = {
            "modele__max_depth": [None, 10],
            "modele__min_samples_leaf": [1, 3]
        }
    else:
        # probability=True permet d'utiliser une sortie probabiliste dans le diagnostic.
        estimator = SVC(
            kernel="rbf", class_weight=weights,
            probability=False, random_state=42
        )
        grid = {
            "modele__C": [0.5, 1.0, 2.0],
            "modele__gamma": ["scale", "auto"]
        }

    steps.append(("modele", estimator))
    pipeline = ImbPipeline(steps) if strategy == "SMOTENC" else SkPipeline(steps)
    return pipeline, grid


def calculate_metrics(y_true, scores, threshold):
    """Calcule les métriques binaires à partir d'un seuil explicite."""
    predictions = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "f2": float(fbeta_score(y_true, predictions, beta=2, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "mcc": float(matthews_corrcoef(y_true, predictions)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
    }


def choose_threshold(y_true, oof_scores):
    """Choisit le seuil maximisant F2 sur les seules prédictions hors-fold du train."""
    candidates = np.unique(np.quantile(oof_scores, np.linspace(0.01, 0.99, 199)))
    f2_values = [
        fbeta_score(y_true, (oof_scores >= threshold).astype(int), beta=2, zero_division=0)
        for threshold in candidates
    ]
    return float(candidates[int(np.argmax(f2_values))])


def main():
    df = pd.read_csv(ROOT / "data" / "ai4i2020.csv")
    X = df.drop(columns=EXCLUDED)
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    initial_counts = y.value_counts().sort_index()
    train_counts = y_train.value_counts().sort_index()
    test_counts = y_test.value_counts().sort_index()

    # Les hyperparamètres sont optimisés une fois par famille de modèle sur
    # l'approche de référence sans rééquilibrage. Les mêmes paramètres sont ensuite
    # conservés pour comparer les stratégies de déséquilibre à protocole constant.
    best_params_by_model = {}
    for model_name in MODEL_NAMES:
        baseline, grid = make_pipeline(model_name, "sans équilibrage")
        print(f"Optimisation des hyperparamètres : {model_name}", flush=True)
        search = GridSearchCV(
            estimator=baseline, param_grid=grid, scoring="f1",
            cv=CV, n_jobs=1, refit=True, error_score="raise"
        )
        search.fit(X_train, y_train)
        best_params_by_model[model_name] = search.best_params_

    results = []
    fitted_models = {}
    for model_name in MODEL_NAMES:
        for strategy in STRATEGIES:
            print(f"Évaluation : {model_name} / {strategy}", flush=True)
            pipeline, _ = make_pipeline(model_name, strategy)
            params = best_params_by_model[model_name]
            pipeline.set_params(**params)

            score_method = "predict_proba" if model_name != "SVM RBF" else "decision_function"
            # OOF : chaque observation est prédite par un modèle qui ne l'a pas vue.
            # Cette même méthode de calcul rend les F1 comparables entre stratégies.
            oof_raw = cross_val_predict(
                pipeline, X_train, y_train,
                cv=CV, method=score_method, n_jobs=1
            )
            oof_scores = oof_raw[:, 1] if oof_raw.ndim == 2 else oof_raw
            default_threshold = 0.5 if model_name != "SVM RBF" else 0.0
            cv_f1 = float(f1_score(y_train, (oof_scores >= default_threshold).astype(int), zero_division=0))
            threshold = (
                default_threshold if strategy == "sans équilibrage"
                else choose_threshold(y_train.to_numpy(), oof_scores)
            )
            best_model = pipeline.fit(X_train, y_train)

            if model_name == "SVM RBF":
                test_scores = best_model.decision_function(X_test)
            else:
                test_scores = best_model.predict_proba(X_test)[:, 1]
            metrics = calculate_metrics(y_test, test_scores, threshold)
            fpr, tpr, _ = roc_curve(y_test, test_scores)
            precision_curve, recall_curve, _ = precision_recall_curve(y_test, test_scores)

            row = {
                "model": model_name,
                "strategy": strategy,
                "cv_f1_oof": float(cv_f1),
                "best_params": params,
                **metrics,
                "confusion_matrix": [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]],
                "roc_curve": {
                    "fpr": [float(v) for v in fpr],
                    "tpr": [float(v) for v in tpr]
                },
                "pr_curve": {
                    "recall": [float(v) for v in recall_curve],
                    "precision": [float(v) for v in precision_curve]
                }
            }
            results.append(row)
            fitted_models[f"{model_name} | {strategy}"] = best_model

    table = pd.DataFrame(results).sort_values(
        ["cv_f1_oof", "pr_auc"], ascending=False
    ).reset_index(drop=True)
    selected = table.iloc[0]
    selected_key = f"{selected['model']} | {selected['strategy']}"
    final_model = fitted_models[selected_key]
    final_threshold = float(selected["threshold"])

    # Sensibilité descriptive des proportions de séparation ; le test principal reste 80/20.
    split_sensitivity = []
    for test_size in [0.20, 0.25, 0.30]:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        split_sensitivity.append({
            "train_percent": int((1 - test_size) * 100),
            "test_percent": int(test_size * 100),
            "train_rows": int(len(X_tr)),
            "test_rows": int(len(X_te)),
            "train_failures": int(y_tr.sum()),
            "test_failures": int(y_te.sum()),
            "train_failure_rate": float(y_tr.mean()),
            "test_failure_rate": float(y_te.mean())
        })

    artifact_dir = ROOT / "artifacts"
    artifact_dir.mkdir(exist_ok=True)
    joblib.dump(final_model, artifact_dir / "final_model.joblib", compress=3)

    payload = {
        "dataset": {
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "failures": int(y.sum()),
            "failure_rate": float(y.mean()),
            "initial_distribution": {"0": int(initial_counts.get(0, 0)), "1": int(initial_counts.get(1, 0))},
            "train_distribution_80_20": {"0": int(train_counts.get(0, 0)), "1": int(train_counts.get(1, 0))},
            "test_distribution_80_20": {"0": int(test_counts.get(0, 0)), "1": int(test_counts.get(1, 0))}
        },
        "models": results,
        "split_sensitivity": split_sensitivity,
        "selected_model": str(selected["model"]),
        "selected_strategy": str(selected["strategy"]),
        "threshold": final_threshold,
        "selected_metrics": {
            key: selected[key] for key in [
                "accuracy", "precision", "recall", "f1", "f2", "roc_auc",
                "pr_auc", "balanced_accuracy", "specificity", "mcc",
                "tn", "fp", "fn", "tp"
            ]
        },
        "best_params": selected["best_params"],
        "feature_columns": list(X.columns),
        "numeric_features": NUMERIC,
        "categorical_features": CATEGORICAL,
        "random_state": 42,
        "cv_folds": 5,
        "sklearn_version": sklearn.__version__,
        "imblearn_version": imblearn.__version__,
        "methodology": {
            "model_selection": "Hyperparamètres optimisés par GridSearchCV stratifié sur le train pour chaque famille; F1 hors-fold calculé avec le même protocole pour les neuf configurations; paramètres conservés entre stratégies pour isoler l’effet du rééquilibrage",
            "threshold_selection": "Seuil F2 optimisé sur prédictions hors-fold du train pour class_weight et SMOTENC; seuil 0.5 pour les modèles probabilistes sans équilibrage et 0.0 pour la marge SVM",
            "test_set": "Jeu de test jamais rééchantillonné et utilisé uniquement pour l'évaluation finale",
            "smotenc": "sampling_strategy=1.0 (classes équilibrées 50/50) dans les folds d'entraînement uniquement",
            "split_comparison": "80/20 est le protocole principal; 75/25 et 70/30 sont des analyses descriptives de sensibilité"
        },
        "limitations": [
            "AI4I 2020 est un jeu simulé et ne représente pas un historique réel de production.",
            "Les scores du modèle ne constituent pas une garantie de panne ni une probabilité calibrée du risque réel.",
            "Le choix du seuil dépend des coûts opérationnels des fausses alertes et des pannes manquées.",
            "La sélection du modèle est réalisée sur les scores de validation croisée; le jeu de test reste réservé à l'évaluation finale."
        ]
    }
    (artifact_dir / "experiment_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=lambda value: value.item() if isinstance(value, np.generic) else str(value)), encoding="utf-8"
    )

    metadata = {
        "model_name": payload["selected_model"],
        "strategy": payload["selected_strategy"],
        "threshold": final_threshold,
        "best_params": payload["best_params"],
        "feature_columns": list(X.columns),
        "numeric_features": NUMERIC,
        "categorical_features": CATEGORICAL,
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "random_state": 42,
        "cv_folds": 5,
        "sklearn_version": sklearn.__version__,
        "imblearn_version": imblearn.__version__,
        "artifact_metrics": payload["selected_metrics"],
        "reproducibility_note": "Modèle retenu selon le F1 moyen de GridSearchCV calculé sur le train uniquement. Le seuil est défini sans utiliser le jeu de test."
    }
    (artifact_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=lambda value: value.item() if isinstance(value, np.generic) else str(value)), encoding="utf-8"
    )

    print("\nComparaison des neuf configurations")
    print(table[["model", "strategy", "cv_f1_oof", "precision", "recall", "f1", "f2", "pr_auc", "roc_auc"]].to_string(index=False))
    print(f"\nModèle retenu : {selected_key} | seuil : {final_threshold:.4f}")
    print("\nAnalyse des découpages")
    print(pd.DataFrame(split_sensitivity).to_string(index=False))


if __name__ == "__main__":
    main()
