"""Report charts (PNG). Colours: LightGBM blue, logistic orange, uncalibrated aqua;
validated as a 3-slot palette (CVD-safe all-pairs). Reference lines are grey."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#b6d5f8", "#0e3d7e"])

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "font.size": 9,
        "text.color": TEXT,
        "axes.labelcolor": TEXT_2,
        "axes.edgecolor": GRID,
        "axes.linewidth": 1,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
    }
)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def roc(y, curves: dict[str, tuple[np.ndarray, float, str]], path: Path) -> Path:
    """curves: label -> (scores, auc, colour)."""
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=REF, lw=1, label="Chance")
    for label, (p, auc, colour) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=colour, label=f"{label} (AUC {auc:.3f})")
    ax.set(xlabel="False positive rate (good customers flagged)", ylabel="True positive rate (defaulters caught)",
           xlim=(0, 1), ylim=(0, 1.01), title="ROC curve, test set")
    ax.legend(loc="lower right")
    return _save(fig, path)


def calibration(y, curves: dict[str, tuple[np.ndarray, str, str]], path: Path) -> Path:
    """curves: label -> (probabilities, colour, linestyle)."""
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=REF, lw=1, label="Perfectly calibrated")
    for label, (p, colour, ls) in curves.items():
        frac, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac, color=colour, ls=ls, marker="o", ms=5, mec="white", mew=1.5, label=label)
    top = 0.9
    ax.set(xlabel="Predicted probability of default", ylabel="Observed default rate",
           xlim=(0, top), ylim=(0, top), title="Calibration, test set (10 quantile bins)")
    ax.legend(loc="upper left")
    return _save(fig, path)


def cost_curve(grid, costs, approve_all: float, chosen: float, theory: float, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot(grid, costs, color=BLUE)
    ax.axhline(approve_all, color=REF, lw=1)
    ax.text(0.98, approve_all, "approve everyone", ha="right", va="bottom", color=TEXT_2, transform=ax.get_yaxis_transform())
    best = float(np.min(costs))
    ax.plot([chosen], [best], "o", color=BLUE, ms=7, mec="white", mew=2)
    ax.annotate(f"chosen threshold {chosen:.2f}\n(theory for 5:1 costs: {theory:.2f})", (chosen, best),
                xytext=(0.30, 0.25), textcoords="data", color=TEXT,
                arrowprops={"arrowstyle": "-", "color": TEXT_2, "lw": 0.8, "shrinkB": 5})
    ax.set(xlabel="Decline if predicted probability of default ≥ threshold", ylabel="Expected cost per applicant",
           xlim=(0, 1), ylim=(0, max(max(costs), approve_all) * 1.08),
           title="Expected cost vs threshold, validation set\nmissed default costs 5, declined good customer costs 1")
    return _save(fig, path)


def shap_summary(contrib: np.ndarray, X, path: Path, max_display: int = 12) -> Path:
    """Beeswarm of TreeSHAP values (from LightGBM pred_contrib), coloured low→high by feature value."""
    import shap

    shap.summary_plot(contrib, X, max_display=max_display, cmap=SEQ, show=False, plot_size=(7.0, 5.0))
    fig = plt.gcf()
    fig.axes[0].set_title("What drives predicted default risk (TreeSHAP, test sample)", fontsize=10)
    fig.axes[0].set_xlabel("Contribution to log-odds of default (right = riskier)")
    return _save(fig, path)


def shap_importance(names: list[str], values: np.ndarray, path: Path) -> Path:
    """Fallback when shap is unavailable: mean |contribution| bars."""
    order = np.argsort(values)[-12:]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.barh([names[i] for i in order], values[order], color=BLUE, height=0.6)
    ax.set(xlabel="Mean |contribution| to log-odds", title="Feature importance (TreeSHAP)")
    ax.grid(axis="y", visible=False)
    return _save(fig, path)
