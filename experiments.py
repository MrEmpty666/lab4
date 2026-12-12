import json
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED, TEST_SIZE = 42, 0.2

def compute_metrics(y_true, probs):
    preds = (probs >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
    }

df = pd.read_csv("german.csv", sep=";")
y = (df.iloc[:, 0].to_numpy(int) == 1).astype(int)
X = df.iloc[:, 1:].to_numpy(float)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
results = {}

for name, model, params in [
    ("logistic_regression", Pipeline([("s", StandardScaler()), ("m", LogisticRegression(max_iter=2000))]), {"m__alpha": [100.0, 10.0, 1.0]}),
    ("random_forest", RandomForestClassifier(random_state=SEED), {"max_depth": [5, 10], "min_samples_leaf": [5, 10], "n_estimators": [100]}),
    ("hist_gradient_boosting", HistGradientBoostingClassifier(random_state=SEED), {"max_depth": [3, 4], "learning_rate": [0.05, 0.1], "l2_regularization": [1.0]}),
    ("mlp", Pipeline([("s", StandardScaler()), ("m", MLPClassifier(max_iter=2000, random_state=SEED))]), {"m__hidden_layer_sizes": [(64,), (128,)], "m__alpha": [0.01, 0.1]}),
]:
    search = GridSearchCV(model, params, cv=cv, scoring="roc_auc", n_jobs=-1)
    search.fit(X_tr, y_tr)
    res = compute_metrics(y_te, search.predict_proba(X_te)[:, 1])
    res["best_params"] = search.best_params_
    results[name] = res
    print(f"{name}: ROC-AUC = {res['roc_auc']:.4f}")

voting = VotingClassifier([
    ("lr", Pipeline([("s", StandardScaler()), ("m", LogisticRegression(alpha=100.0, max_iter=2000))])),
    ("rf", RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=5, random_state=SEED))
], voting="soft", weights=[1, 2])
voting.fit(X_tr, y_tr)
results["voting_ensemble"] = compute_metrics(y_te, voting.predict_proba(X_te)[:, 1])
print(f"voting_ensemble: ROC-AUC = {results['voting_ensemble']['roc_auc']:.4f}")

with open("experiment_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)