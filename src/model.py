import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def train_catboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cat_features: list[str],
    random_state: int = 42,
) -> CatBoostClassifier:
    model = CatBoostClassifier(
        iterations=500,
        depth=5,
        learning_rate=0.03,
        random_seed=random_state,
        thread_count=4,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(X_train, y_train, cat_features=cat_features)
    return model


def evaluate_model(
    model: CatBoostClassifier, X: pd.DataFrame, y: pd.Series
) -> tuple[dict, np.ndarray, np.ndarray]:
    y_pred = model.predict(X).astype(int).ravel()
    y_proba = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y, y_proba)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, y_pred)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    return metrics, y_pred, y_proba
