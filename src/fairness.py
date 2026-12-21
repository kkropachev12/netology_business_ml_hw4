import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


def _group_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    count = len(y_true)
    tpr = float(recall_score(y_true, y_pred, zero_division=0))
    return {
        "count": count,
        "positive_rate": float((fn + tp) / count) if count else 0.0,
        "selection_rate": float((fp + tp) / count) if count else 0.0,
        "tpr": tpr,
        "fpr": float(fp / (tn + fp)) if tn + fp else 0.0,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": tpr,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def compute_fairness_by_sex(
    y_true: pd.Series | np.ndarray, y_pred: np.ndarray, sex_series: pd.Series
) -> dict:
    true = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    sex = sex_series.to_numpy()
    groups = {
        group: _group_metrics(true[sex == group], predicted[sex == group])
        for group in ("male", "female")
    }
    male, female = groups["male"], groups["female"]
    male_sr, female_sr = male["selection_rate"], female["selection_rate"]
    largest_sr = max(male_sr, female_sr)
    impact_min_max = min(male_sr, female_sr) / largest_sr if largest_sr else None
    return {
        "groups": groups,
        "demographic_parity_diff": male_sr - female_sr,
        "disparate_impact_ratio": female_sr / male_sr if male_sr else None,
        "disparate_impact_ratio_min_max": impact_min_max,
        "four_fifths_rule_passed": impact_min_max is not None and impact_min_max >= 0.8,
        "equal_opportunity_diff": male["tpr"] - female["tpr"],
        "equalized_odds_fpr_diff": male["fpr"] - female["fpr"],
    }
