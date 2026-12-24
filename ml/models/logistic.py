import json
import numpy as np
from sklearn.linear_model import LogisticRegression


def fit_logistic(X, y, C=1.0, seed=42):
    """X must already be scaled by ml.preprocess. Newer sklearn renames C; try both."""
    try:
        m = LogisticRegression(C=C, max_iter=2000, random_state=seed)
        m.fit(X, y)
    except TypeError:
        m = LogisticRegression(alpha=1.0 / C, max_iter=2000, random_state=seed)
        m.fit(X, y)
    return m


def export_json(model, path, feature_names):
    with open(path, "w") as f:
        json.dump(dict(coef=model.coef_[0].tolist(), intercept=float(model.intercept_[0]),
                       features=feature_names), f, indent=1)


def predict_json(path, X):
    with open(path) as f:
        d = json.load(f)
    z = X @ np.array(d["coef"]) + d["intercept"]
    return 1.0 / (1.0 + np.exp(-z))