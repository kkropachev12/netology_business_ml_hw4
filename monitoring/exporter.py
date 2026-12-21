import json
import logging
import os
import signal
from pathlib import Path
from threading import Event

from prometheus_client import Gauge, start_http_server


F1 = Gauge("model_f1_score", "Current binary F1 score (positive class: good)")
F1_BY_SPLIT = Gauge("model_f1_score_by_split", "Binary F1 score by dataset", ["split"])
MACRO_F1 = Gauge("model_macro_f1_score", "Macro F1 score by dataset", ["split"])
ROC_AUC = Gauge("model_roc_auc", "ROC AUC by dataset", ["split"])
DRIFT_SHARE = Gauge("model_data_drift_share", "Share of columns with detected drift")
AGE_DRIFT = Gauge("model_age_drift_detected", "Whether age drift was detected")
DISPARATE_IMPACT = Gauge(
    "model_fairness_disparate_impact_ratio", "Current female to male selection rate ratio"
)
SCALAR_GAUGES = (F1, DRIFT_SHARE, AGE_DRIFT, DISPARATE_IMPACT)


def clear_scalar_metrics() -> None:
    for gauge in SCALAR_GAUGES:
        gauge.set(float("nan"))


clear_scalar_metrics()


def refresh_metrics(metrics_path: Path) -> None:
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        disparate_impact = data["fairness"]["current"]["disparate_impact_ratio"]
        updates = [
            (F1, float(data["current"]["f1"])),
            (DRIFT_SHARE, float(data["drift"]["drifted_columns_share"])),
            (AGE_DRIFT, float(data["drift"]["age_drift_detected"])),
            (DISPARATE_IMPACT, float(disparate_impact) if disparate_impact is not None else float("nan")),
        ]
        for split in ("reference", "current"):
            metrics = data[split]
            updates.extend([
                (F1_BY_SPLIT.labels(split=split), float(metrics["f1"])),
                (MACRO_F1.labels(split=split), float(metrics["f1_macro"])),
                (ROC_AUC.labels(split=split), float(metrics["roc_auc"])),
            ])
    except (OSError, ValueError, KeyError, TypeError):
        clear_scalar_metrics()
        raise
    for gauge, value in updates:
        gauge.set(value)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    port = int(os.environ.get("EXPORTER_PORT", "8000"))
    metrics_path = Path(os.environ.get("METRICS_PATH", "reports/metrics.json"))
    stop = Event()

    def request_stop(signum: int, frame: object) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    server, thread = start_http_server(port)
    logging.info("Exporter listening on port %s, reading %s", port, metrics_path)
    try:
        while not stop.is_set():
            try:
                refresh_metrics(metrics_path)
            except (OSError, ValueError, KeyError, TypeError) as error:
                logging.warning("Could not refresh metrics: %s", error)
            stop.wait(5)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


if __name__ == "__main__":
    main()
