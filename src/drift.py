from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.metrics import ValueDrift
from evidently.presets import DataDriftPreset


def run_evidently_drift(
    ref_df: pd.DataFrame, cur_df: pd.DataFrame, html_path: str | Path
) -> dict:
    report = Report(
        [DataDriftPreset(), ValueDrift(column="target"), ValueDrift(column="prediction")],
        include_tests=True,
    )
    snapshot = report.run(current_data=cur_df, reference_data=ref_df)
    snapshot.save_html(str(html_path))
    results = snapshot.dict()

    # Evidently 0.7 supplies metric IDs in both the metrics and tests entries.
    statuses = {
        test["metric_config"]["metric_id"]: test["status"]
        for test in results["tests"]
    }
    dataset = next(
        metric for metric in results["metrics"]
        if metric["config"]["type"].endswith(":DriftedColumnsCount")
    )
    columns = {
        metric["config"]["column"]: metric
        for metric in results["metrics"]
        if metric["config"]["type"].endswith(":ValueDrift")
    }
    drifted_columns = [name for name, metric in columns.items() if statuses[metric["id"]] == "FAIL"]
    metrics = {
        "dataset_drift_detected": statuses[dataset["id"]] == "FAIL",
        "drifted_columns_count": int(dataset["value"]["count"]),
        "drifted_columns_share": float(dataset["value"]["share"]),
        "drifted_columns": drifted_columns,
    }
    for name in ("age", "target", "prediction"):
        metrics[f"{name}_drift_detected"] = name in drifted_columns
        metrics[f"{name}_drift_score"] = float(columns[name]["value"])
    return metrics
