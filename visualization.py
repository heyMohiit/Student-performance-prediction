import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["IBM Plex Sans", "Space Grotesk", "DejaVu Sans", "Helvetica Neue", "Arial", "sans-serif"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#94a3b8",
    "xtick.color": "#64748b",
    "ytick.color": "#cbd5e1",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 9.5,
    "text.color": "#f1f5f9",
    "figure.facecolor": "#0f172a",
    "axes.facecolor": "#0f172a",
    "grid.color": "#1e293b",
    "grid.linestyle": "-",
    "grid.linewidth": 1.0,
    "axes.titlesize": 10,
    "axes.titlepad": 10,
    "axes.titlecolor": "#94a3b8",
})

_ACCENT = "#14b8a6"
_SURFACE = "#1e293b"
_BORDER = "#334155"

_IMPACT_COLORS = {
    "Strong positive": "#14b8a6",
    "Positive": "#34d399",
    "Moderate positive": "#64748b",
    "Neutral": "#475569",
    "Negative": "#f43f5e",
    "Strong negative": "#be123c",
}

_PERF_COLORS = {
    "HIGH": "#14b8a6",
    "MEDIUM": "#f59e0b",
    "LOW": "#f43f5e",
}


def plot_feature_importance(feature_importance: dict) -> plt.Figure:
    raw_labels = list(feature_importance.keys())
    display = [
        l.replace("_percentage", "").replace("_per_day", "/day").replace("_", " ").title()
        for l in raw_labels
    ]
    values = [feature_importance[l] for l in raw_labels]

    order = np.argsort(values)
    sorted_labels = [display[i] for i in order]
    sorted_values = [values[i] for i in order]
    max_v = max(sorted_values) if sorted_values else 1.0

    fig, ax = plt.subplots(figsize=(6.5, 2.9))
    colors = [_ACCENT if v == max_v else "#334155" for v in sorted_values]
    bars = ax.barh(sorted_labels, sorted_values, color=colors, height=0.52, zorder=2,
                   linewidth=0.8, edgecolor="#475569")

    for bar, val in zip(bars, sorted_values):
        ax.text(val + 0.004, bar.get_y() + bar.get_height() / 2,
                f"{val:.1%}", va="center", ha="left", fontsize=8.5, color="#94a3b8", fontweight="500")

    ax.set_xlabel("Relative Importance", fontsize=8.5, labelpad=6, color="#64748b")
    ax.set_xlim(0, max_v * 1.32)
    ax.grid(axis="x", zorder=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(pad=1.1)
    return fig


def plot_factor_bars(factors: list) -> plt.Figure:
    labels = [f["label"] for f in factors]
    importances = [f["importance"] for f in factors]
    impacts = [f["impact"] for f in factors]
    colors = [_IMPACT_COLORS.get(imp, "#475569") for imp in impacts]

    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    x = range(len(labels))
    bars = ax.bar(x, importances, color=colors, width=0.52, zorder=2,
                  linewidth=0.8, edgecolor="#475569")

    for bar, imp in zip(bars, impacts):
        short_imp = imp.replace("Strong ", "S.").replace("Moderate ", "Mod.")
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.004,
                short_imp, ha="center", va="bottom", fontsize=8, color="#94a3b8")

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Global Importance", fontsize=8.5, labelpad=6, color="#64748b")
    ax.grid(axis="y", zorder=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)

    present_impacts = list(dict.fromkeys(impacts))
    legend_patches = [
        mpatches.Patch(facecolor=_IMPACT_COLORS[imp], label=imp, linewidth=0)
        for imp in present_impacts if imp in _IMPACT_COLORS
    ]
    if legend_patches:
        ax.legend(handles=legend_patches, fontsize=7.5, loc="upper right",
                  facecolor="#1e293b", edgecolor="#334155", labelcolor="#94a3b8",
                  framealpha=1.0)

    fig.tight_layout(pad=1.1)
    return fig


def plot_confusion_matrix(cm: list, classes: list) -> plt.Figure:
    cm_arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.2, 3.2))

    ax.imshow(cm_arr, cmap="YlGnBu", aspect="auto", vmin=0)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, fontsize=9, color="#cbd5e1")
    ax.set_yticklabels(classes, fontsize=9, color="#cbd5e1")
    ax.set_xlabel("Predicted Label", fontsize=9, labelpad=7, color="#94a3b8")
    ax.set_ylabel("True Label", fontsize=9, labelpad=7, color="#94a3b8")

    thresh = cm_arr.max() / 2.0 if cm_arr.max() > 0 else 1.0
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm_arr[i, j]), ha="center", va="center",
                    fontsize=11, fontweight="bold",
                    color="white" if cm_arr[i, j] > thresh else "#0f172a")

    for spine in ax.spines.values():
        spine.set_edgecolor(_BORDER)

    fig.tight_layout(pad=1.1)
    return fig
