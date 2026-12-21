from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REFERENCE_COLOR = "#286D9C"
CURRENT_COLOR = "#ED8B36"


def plot_age_and_target_drift(
    X_ref: pd.DataFrame, y_ref: pd.Series, X_cur: pd.DataFrame, y_cur: pd.Series,
    ref_f1: float, cur_f1: float, threshold: float, out_path: str | Path,
) -> None:
    fig, (age_ax, target_ax) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    ages = pd.concat([X_ref["age"], X_cur["age"]])
    bins = np.linspace(ages.min(), ages.max(), 18)
    for data, label, color in (
        (X_ref, "Reference", REFERENCE_COLOR),
        (X_cur, "Current (+5 лет)", CURRENT_COLOR),
    ):
        age_ax.hist(data["age"], bins=bins, density=True, alpha=0.45,
                    color=color, edgecolor=color, label=label)
    age_ax.set(title="Распределение возраста", xlabel="Возраст, лет", ylabel="Плотность")
    age_ax.legend(frameon=False)

    positions = np.arange(2)
    width = 0.36
    for y, offset, label, color in (
        (y_ref, -width / 2, "Reference", REFERENCE_COLOR),
        (y_cur, width / 2, "Current", CURRENT_COLOR),
    ):
        shares = [(y == label_value).mean() * 100 for label_value in (1, 0)]
        bars = target_ax.bar(positions + offset, shares, width, color=color, label=label)
        target_ax.bar_label(bars, fmt="%.0f%%", padding=3)
    target_ax.set(title="Распределение целевого класса", ylabel="Доля, %", ylim=(0, 100))
    target_ax.set_xticks(positions, ["good", "bad"])
    target_ax.legend(frameon=False)
    fig.suptitle(
        f"Дрейф данных и качества модели\nF1: {ref_f1:.3f} → {cur_f1:.3f}   |   Порог алерта: {threshold:.2f}",
        fontsize=15, fontweight="bold",
    )
    for ax in (age_ax, target_ax):
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fairness_by_sex(fairness_ref: dict, fairness_cur: dict, out_path: str | Path) -> None:
    fig, (group_ax, fairness_ax) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    group_metrics = ["selection_rate", "tpr", "fpr", "f1"]
    positions = np.arange(len(group_metrics))
    width = 0.36
    for group, offset, color in (
        ("male", -width / 2, REFERENCE_COLOR), ("female", width / 2, CURRENT_COLOR),
    ):
        values = [fairness_ref["groups"][group][metric] for metric in group_metrics]
        bars = group_ax.bar(positions + offset, values, width, color=color, label=group)
        group_ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    group_ax.set_xticks(positions, ["Selection Rate", "TPR", "FPR", "F1"])
    group_ax.set(title="Метрики по полу на Reference", ylabel="Значение", ylim=(0, 1.12))
    group_ax.legend(frameon=False)

    keys = ["disparate_impact_ratio_min_max", "demographic_parity_diff",
            "equal_opportunity_diff", "equalized_odds_fpr_diff"]
    for data, offset, label, color in (
        (fairness_ref, -width / 2, "Reference", REFERENCE_COLOR),
        (fairness_cur, width / 2, "Current", CURRENT_COLOR),
    ):
        values = [data[key] if data[key] is not None else np.nan for key in keys]
        bars = fairness_ax.bar(positions + offset, values, width, color=color, label=label)
        fairness_ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    fairness_ax.set_xticks(positions, ["Disparate Impact\n(min/max)", "DP Diff", "EO Diff", "FPR Diff"])
    fairness_ax.set(title="Изменение показателей справедливости", ylabel="Значение")
    fairness_ax.axhline(0.8, color="#A63838", linestyle="--", linewidth=1.3, label="Порог DI = 0,8")
    fairness_ax.axhline(0, color="black", linewidth=0.7)
    fairness_ax.set_ylim(min(-0.2, fairness_ax.get_ylim()[0] - 0.06), 1.12)
    fairness_ax.legend(frameon=False, loc="upper right")
    fig.suptitle("Справедливость модели по полу", fontsize=15, fontweight="bold")
    for ax in (group_ax, fairness_ax):
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
