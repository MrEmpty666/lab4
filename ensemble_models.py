from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from grader_contracts.ensembles import EnsembleInput, EnsembleResult


def run_ensemble_experiment(data: EnsembleInput) -> EnsembleResult:
    X_train = np.asarray(data.train_features, dtype=np.float64)
    y_train = np.asarray(data.train_target, dtype=np.int64).ravel()
    X_test = np.asarray(data.test_features, dtype=np.float64)
    y_test = np.asarray(data.test_target, dtype=np.int64).ravel()
    model = VotingClassifier(
        estimators=[
            ("lr", Pipeline([
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(alpha=100.0, max_iter=2000, random_state=data.random_seed)),
            ])),
            ("rf", RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_leaf=5,
                random_state=data.random_seed,
                n_jobs=-1,
            )),
        ],
        voting="soft",
        weights=[1, 2],
    )

    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    return EnsembleResult(
        model_name="Voting(LogisticRegression+RandomForest)",
        probabilities=probs,
        predictions=preds,
        roc_auc=float(roc_auc_score(y_test, probs)),
        accuracy=float(accuracy_score(y_test, preds)),
        precision=float(precision_score(y_test, preds, zero_division=0)),
        recall=float(recall_score(y_test, preds, zero_division=0)),
        f1=float(f1_score(y_test, preds, zero_division=0)),
    )