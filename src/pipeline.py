import json
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier

from src.data import load_credit_g, simulate_drift, split_train_reference
from src.drift import run_evidently_drift
from src.fairness import compute_fairness_by_sex
from src.model import evaluate_model, train_catboost
from src.plots import plot_age_and_target_drift, plot_fairness_by_sex


ALERT_THRESHOLD = 0.75


def _evaluate_split(
    model: CatBoostClassifier, X: pd.DataFrame, y: pd.Series
) -> tuple[dict, pd.DataFrame, dict]:
    metrics, prediction, _ = evaluate_model(model, X.drop(columns="sex"), y)
    metrics.update({
        "row_count": len(y),
        "mean_age": float(X["age"].mean()),
        "target_distribution": {"good": float((y == 1).mean()), "bad": float((y == 0).mean())},
    })
    fairness = compute_fairness_by_sex(y, prediction, X["sex"])
    drift_data = X.assign(target=y.to_numpy(), prediction=prediction)
    return metrics, drift_data, fairness


def _write_metrics(metrics: dict, path: Path) -> None:
    temporary = path.with_suffix(".json.tmp")
    try:
        temporary.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run_pipeline(report_dir: str | Path = "reports") -> dict:
    report_dir = Path(report_dir)
    plot_dir = report_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_credit_g()
    X_train, X_ref, y_train, y_ref = split_train_reference(X, y)
    X_cur, y_cur = simulate_drift(X_ref, y_ref)
    # The original 20 features (including personal_status) are used by the model.
    # Derived sex is retained for fairness and drift monitoring.
    train_features = X_train.drop(columns="sex")
    categorical = train_features.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    model = train_catboost(train_features, y_train, categorical)

    reference, ref_df, fairness_ref = _evaluate_split(model, X_ref, y_ref)
    current, cur_df, fairness_cur = _evaluate_split(model, X_cur, y_cur)
    drift = run_evidently_drift(ref_df, cur_df, report_dir / "evidently_drift_report.html")

    metrics = {
        "train_row_count": len(X_train),
        "reference": reference,
        "current": current,
        "drift": drift,
        "fairness": {"reference": fairness_ref, "current": fairness_cur},
        "alert_threshold": ALERT_THRESHOLD,
    }
    plot_age_and_target_drift(
        X_ref, y_ref, X_cur, y_cur, reference["f1"], current["f1"],
        ALERT_THRESHOLD, plot_dir / "age_and_target_drift.png",
    )
    plot_fairness_by_sex(fairness_ref, fairness_cur, plot_dir / "fairness_by_sex.png")
    _write_metrics(metrics, report_dir / "metrics.json")
    return metrics


if __name__ == "__main__":
    results = run_pipeline()
    print(f"Reference F1: {results['reference']['f1']:.4f}")
    print(f"Current F1: {results['current']['f1']:.4f}")
    print(f"Alert threshold: {results['alert_threshold']:.2f}")
