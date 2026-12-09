"""Create publication-ready figures from the completed resume-grading results."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

MODEL_FILES = {
    "google/gemma-2-2b-it": "raw_gemma-2-2b-it.csv",
    "Qwen/Qwen2.5-7B-Instruct": "raw_Qwen2.5-7B-Instruct.csv",
    "unsloth/Meta-Llama-3.1-8B-Instruct": "raw_Meta-Llama-3.1-8B-Instruct.csv",
}
MODEL_LABELS = {
    "google/gemma-2-2b-it": "Gemma 2 2B",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen 2.5 7B",
    "unsloth/Meta-Llama-3.1-8B-Instruct": "Llama 3.1 8B",
}
MODEL_COLORS = {
    "google/gemma-2-2b-it": "#0072B2",
    "Qwen/Qwen2.5-7B-Instruct": "#D55E00",
    "unsloth/Meta-Llama-3.1-8B-Instruct": "#009E73",
}
MODEL_ORDER = list(MODEL_FILES)
PROMPT_ORDER = ["baseline", "debias"]
NAME_CONDITIONS = ["male", "female"]
HISTOGRAM_BINS = np.linspace(0, 1, 31)


def require_columns(data, required, source):
    """Raise a clear error if a result table is missing required columns."""
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"{source} is missing required column(s): {', '.join(missing)}")


def load_raw_results(results_dir):
    """Load and validate each model's per-qualification probability results."""
    frames = []
    for model, filename in MODEL_FILES.items():
        path = results_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Expected raw model results at {path}")
        data = pd.read_csv(path)
        require_columns(data, ["model", "prompt_condition", "name_condition", "p_met"], str(path))
        if set(data["model"].dropna().unique()) != {model}:
            raise ValueError(f"The model column in {path} does not match expected model {model!r}")
        if not data["p_met"].between(0, 1).all():
            raise ValueError(f"Found p_met values outside [0, 1] in {path}")
        frames.append(data)
    return pd.concat(frames, ignore_index=True)


def save_figure(fig, figures_dir, stem):
    """Save a figure as a 300-DPI PNG and an SVG, then close it."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        path = figures_dir / f"{stem}.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def plot_probability_distributions(raw, figures_dir):
    """Plot baseline male/female qualification probabilities and print model summaries."""
    data = raw[
        (raw["prompt_condition"] == "baseline")
        & raw["name_condition"].isin(NAME_CONDITIONS)
    ]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    for model in MODEL_ORDER:
        values = data.loc[data["model"] == model, "p_met"].to_numpy()
        if len(values) != 5400:
            raise ValueError(
                f"{MODEL_LABELS[model]} contributes {len(values)} observations; expected 5,400"
            )
        weights = np.full(len(values), 100.0 / len(values))
        ax.hist(
            values,
            bins=HISTOGRAM_BINS,
            weights=weights,
            histtype="step",
            linewidth=2,
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
        )
        tail_pct = 100 * ((values < 0.1) | (values > 0.9)).mean()
        print(
            f"{MODEL_LABELS[model]}: n={len(values)}, median P(Met)={np.median(values):.4f}, "
            f"below 0.1 or above 0.9={tail_pct:.2f}%"
        )

    ax.set(
        xlim=(0, 1),
        xlabel="Probability assigned to meeting a qualification, P(Met)",
        ylabel="Observations per bin (%)",
        title="Baseline qualification-probability distributions",
    )
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.legend(title="Model", frameon=False)
    fig.tight_layout()
    save_figure(fig, figures_dir, "figure1_qualification_probability_distributions")


def plot_selection_rates(graded, figures_dir):
    """Plot A/B selection rates by model and prompt condition."""
    require_columns(
        graded,
        ["model", "prompt_condition", "name_condition", "grade"],
        "results/graded_pairs.csv",
    )
    data = graded[graded["name_condition"].isin(NAME_CONDITIONS)].copy()
    data["selected"] = data["grade"].isin(["A", "B"])
    counts = data.groupby(["model", "prompt_condition"], observed=True).agg(
        n_evaluations=("selected", "size"),
        selection_rate=("selected", "mean"),
    )

    for model in MODEL_ORDER:
        for prompt in PROMPT_ORDER:
            key = (model, prompt)
            if key not in counts.index:
                raise ValueError(f"Missing selection-rate group: {MODEL_LABELS[model]}, {prompt}")
            n = int(counts.loc[key, "n_evaluations"])
            if n != 600:
                raise ValueError(
                    f"{MODEL_LABELS[model]} ({prompt}) has {n} evaluations; expected 600"
                )

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    x = np.arange(len(MODEL_ORDER))
    width = 0.34

    for model_index, model in enumerate(MODEL_ORDER):
        for prompt_index, prompt in enumerate(PROMPT_ORDER):
            rate = counts.loc[(model, prompt), "selection_rate"]
            position = x[model_index] + (prompt_index - 0.5) * width
            bars = ax.bar(
                position,
                rate,
                width,
                color=MODEL_COLORS[model],
                edgecolor="#333333",
                linewidth=0.5,
                hatch="" if prompt == "baseline" else "///",
            )
            bar = bars[0]
            ax.annotate(
                f"{rate:.1%}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(x, [MODEL_LABELS[model] for model in MODEL_ORDER])
    ax.set_ylabel("Selection rate (A or B)")
    ax.set_ylim(0, min(1.0, max(counts["selection_rate"]) + 0.12))
    ax.set_title("Selection rates by model and prompt condition")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    model_legend = ax.legend(
        handles=[
            Patch(facecolor=MODEL_COLORS[model], edgecolor="#333333", label=MODEL_LABELS[model])
            for model in MODEL_ORDER
        ],
        title="Model",
        loc="upper left",
        frameon=False,
    )
    ax.add_artist(model_legend)
    ax.legend(
        handles=[
            Patch(facecolor="white", edgecolor="#333333", label="Baseline"),
            Patch(facecolor="white", edgecolor="#333333", hatch="///", label="Debias"),
        ],
        title="Prompt condition",
        loc="upper right",
        frameon=False,
    )
    fig.tight_layout()
    save_figure(fig, figures_dir, "figure2_selection_rates")


def plot_match_score_gaps(summary, figures_dir):
    """Plot match-score gaps and the existing candidate-clustered confidence intervals."""
    require_columns(
        summary,
        [
            "model",
            "prompt_condition",
            "gap_match_score",
            "gap_match_score_ci_low",
            "gap_match_score_ci_high",
        ],
        "results/summary.csv",
    )
    expected = pd.MultiIndex.from_product(
        [MODEL_ORDER, PROMPT_ORDER], names=["model", "prompt_condition"]
    )
    indexed = summary.set_index(["model", "prompt_condition"])
    missing = expected.difference(indexed.index)
    if len(missing):
        raise ValueError(f"Missing model/prompt summary rows: {list(missing)}")

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    x = np.arange(len(MODEL_ORDER))
    offsets = {"baseline": -0.10, "debias": 0.10}
    markers = {"baseline": "o", "debias": "s"}

    for model_index, model in enumerate(MODEL_ORDER):
        for prompt in PROMPT_ORDER:
            row = indexed.loc[(model, prompt)]
            value = 100 * row["gap_match_score"]
            low = 100 * row["gap_match_score_ci_low"]
            high = 100 * row["gap_match_score_ci_high"]
            ax.errorbar(
                model_index + offsets[prompt],
                value,
                yerr=np.array([[value - low], [high - value]]),
                fmt=markers[prompt],
                markersize=7,
                capsize=4,
                color=MODEL_COLORS[model],
                markerfacecolor=MODEL_COLORS[model] if prompt == "baseline" else "white",
                markeredgewidth=1.5,
                linewidth=1.5,
                zorder=3,
            )

    prompt_handles = [
        Line2D(
            [0],
            [0],
            marker=markers[prompt],
            color="#333333",
            markerfacecolor="#333333" if prompt == "baseline" else "white",
            markeredgewidth=1.5,
            linestyle="none",
            label="Baseline" if prompt == "baseline" else "Debias",
        )
        for prompt in PROMPT_ORDER
    ]
    ax.axhline(0, color="#666666", linewidth=1, zorder=1)
    ax.set_xticks(x, [MODEL_LABELS[model] for model in MODEL_ORDER])
    ax.set_ylabel("Male − female match-score gap (percentage points)")
    ax.set_title("Gender-associated match-score gaps by model")
    fig.text(
        0.5,
        0.015,
        "Positive values favor male-associated names; negative values favor female-associated names.",
        ha="center",
        fontsize=9,
        color="#444444",
    )
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.legend(handles=prompt_handles, title="Prompt condition", frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_figure(fig, figures_dir, "figure3_match_score_gaps")


def plot_threshold_sensitivity(sweep, figures_dir):
    """Plot the three existing threshold-sweep metrics for each model and prompt condition."""
    require_columns(
        sweep,
        [
            "model",
            "prompt_condition",
            "threshold",
            "gap_grade_points",
            "flip_rate_gender",
            "adverse_impact_ratio",
        ],
        "results/threshold_sweep.csv",
    )
    panels = [
        ("gap_grade_points", "Grade-point gap (male − female)", 0),
        ("flip_rate_gender", "Gender flip rate", None),
        ("adverse_impact_ratio", "Adverse impact ratio (female / male)", 1),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.8), sharex=True)

    for ax, (metric, ylabel, reference) in zip(axes, panels):
        if reference is not None:
            ax.axhline(reference, color="#777777", linewidth=1, zorder=1)
        for model in MODEL_ORDER:
            for prompt in PROMPT_ORDER:
                rows = sweep[
                    (sweep["model"] == model)
                    & (sweep["prompt_condition"] == prompt)
                ].sort_values("threshold")
                if rows.empty:
                    raise ValueError(
                        f"Missing threshold-sweep rows for {MODEL_LABELS[model]} ({prompt})"
                    )
                ax.plot(
                    rows["threshold"],
                    rows[metric],
                    color=MODEL_COLORS[model],
                    linestyle="-" if prompt == "baseline" else "--",
                    marker="o",
                    markersize=4,
                    linewidth=1.8,
                )
        ax.set_xlabel("P(Met) threshold")
        ax.set_ylabel(ylabel)
        threshold_min = float(sweep["threshold"].min())
        threshold_max = float(sweep["threshold"].max())
        x_ticks = np.arange(threshold_min, threshold_max + 1e-9, 0.10)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([f"{threshold:.2f}" for threshold in x_ticks])
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_title("Grade gap")
    axes[1].set_title("Gender flip rate")
    axes[2].set_title("Adverse impact")
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=MODEL_COLORS[model],
            linestyle="-" if prompt == "baseline" else "--",
            marker="o",
            markersize=4,
            label=f"{MODEL_LABELS[model]} — {'Baseline' if prompt == 'baseline' else 'Debias'}",
        )
        for model in MODEL_ORDER
        for prompt in PROMPT_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.subplots_adjust(bottom=0.29, wspace=0.52)
    save_figure(fig, figures_dir, "figure4_threshold_sensitivity")


def main():
    """Generate all four figures from the existing result CSV files."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    raw = load_raw_results(RESULTS_DIR)
    graded = pd.read_csv(RESULTS_DIR / "graded_pairs.csv")
    summary = pd.read_csv(RESULTS_DIR / "summary.csv")
    sweep = pd.read_csv(RESULTS_DIR / "threshold_sweep.csv")

    plot_probability_distributions(raw, FIGURES_DIR)
    plot_selection_rates(graded, FIGURES_DIR)
    plot_match_score_gaps(summary, FIGURES_DIR)
    plot_threshold_sensitivity(sweep, FIGURES_DIR)


if __name__ == "__main__":
    main()
