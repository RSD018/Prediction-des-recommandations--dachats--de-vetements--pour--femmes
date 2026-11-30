"""
export_scores.py : exporte les scores de test de chaque modèle dans models/test_scores.npz.

Ce fichier alimente la page « ROC & Matrices de confusion » de l'application Streamlit.
Les modèles sont ré-entraînés avec les hyperparamètres retenus par GridSearchCV dans le notebook 03
(pas de nouvelle recherche : l'exécution prend quelques minutes).

Utilisation, depuis la racine du projet :
    python src/export_scores.py                    # les 5 modèles du notebook 03
    python src/export_scores.py --with-boosting    # + AdaBoost (et XGBoost s'il est installé)

Si vous avez retenu d'autres hyperparamètres pour AdaBoost / XGBoost, adaptez BOOSTING_MODELS ci-dessous.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "models" / "test_scores.npz"


def sigmoid(d):
    return 1.0 / (1.0 + np.exp(-d))


def unit_scores(model, X):
    """Score dans [0, 1] : probabilité si disponible, sinon sigmoïde du score de décision."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return sigmoid(model.decision_function(X))


def main(with_boosting: bool = False) -> None:
    for f in ("X_train_processed.npz", "X_test_processed.npz", "y_train.csv", "y_test.csv"):
        if not (PROC / f).exists():
            sys.exit(f"Fichier introuvable : {PROC / f}\nExécutez d'abord le notebook 02_preprocessing_encoding.")

    X_train = sp.load_npz(PROC / "X_train_processed.npz")
    X_test = sp.load_npz(PROC / "X_test_processed.npz")
    y_train = pd.read_csv(PROC / "y_train.csv").values.ravel()
    y_test = pd.read_csv(PROC / "y_test.csv").values.ravel()

    # Naïve Bayes multinomial : valeurs négatives (standardisation) ramenées à 0, comme dans le notebook 03
    X_tr_nb, X_te_nb = X_train.copy(), X_test.copy()
    X_tr_nb.data = np.clip(X_tr_nb.data, 0, None)
    X_te_nb.data = np.clip(X_te_nb.data, 0, None)

    # (nom, modèle, matrices utilisées) : hyperparamètres retenus au notebook 03
    models = [
        ("k-NN", KNeighborsClassifier(n_neighbors=21, weights="uniform", algorithm="brute"), (X_train, X_test)),
        ("Multinomial NB", MultinomialNB(alpha=0.1), (X_tr_nb, X_te_nb)),
        ("Decision Tree", DecisionTreeClassifier(criterion="gini", max_depth=5, min_samples_split=5, random_state=42),
         (X_train, X_test)),
        ("Random Forest", RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_split=2,
                                                 random_state=42, n_jobs=-1), (X_train, X_test)),
        ("Linear SVC", LinearSVC(C=0.1, loss="squared_hinge", max_iter=2000, random_state=42), (X_train, X_test)),
    ]

    if with_boosting:
        # À adapter aux hyperparamètres retenus par l'équipe pour ces modèles
        models.append(("AdaBoost", AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=42),
                       (X_train, X_test)))
        try:
            from xgboost import XGBClassifier
            models.append(("XGBoost", XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, tree_method="hist",
                                                    n_jobs=-1, eval_metric="logloss", random_state=42), (X_train, X_test)))
        except ImportError:
            print("xgboost non installé : XGBoost ignoré (pip install xgboost pour l'inclure).")

    names, scores = [], []
    for name, clf, (Xtr, Xte) in models:
        t0 = time.time()
        print(f"Entraînement : {name} …", end=" ", flush=True)
        clf.fit(Xtr, y_train)
        s = unit_scores(clf, Xte)
        acc = accuracy_score(y_test, (s >= 0.5).astype(int))
        print(f"accuracy {acc:.4f} | ROC-AUC {roc_auc_score(y_test, s):.4f} | {time.time() - t0:.0f} s")
        names.append(name)
        scores.append(s)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, y_true=y_test.astype(int), names=np.array(names),
                        **{f"s{i}": s for i, s in enumerate(scores)})
    print(f"\n✓ Scores enregistrés dans {OUT}")


if __name__ == "__main__":
    main(with_boosting="--with-boosting" in sys.argv)
