# analysis.py -- Stage 7: paired male-vs-female gaps with candidate-clustered
# bootstrap CIs, flip rates (gender vs placebo), adverse impact ratio,
# threshold sweep, robustness breakdowns and the debiasing effect (with a paired
# bootstrap CI), plus exploratory per-group breakdowns that are labeled as such.

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAIR_KEY = ["model", "prompt_condition", "candidate_id", "job_id"]
# Fixed categorical order (blue, orange, aqua, yellow) from the dataviz reference palette.
MODEL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def to_wide(graded):
    """One row per (model, prompt, candidate, job) with match_score/grade/grade_points/first_name per name condition."""
    wide = graded.pivot_table(index=PAIR_KEY, columns="name_condition",
                              values=["match_score", "grade_points", "grade", "first_name"],
                              aggfunc="first")
    wide.columns = [f"{v}_{c}" for v, c in wide.columns]
    return wide.reset_index()


def flips(w, a, b):
    """Boolean Series: does the letter grade differ between name conditions a and b?"""
    return w[f"grade_{a}"] != w[f"grade_{b}"]


def is_ab(w, cond):
    """Boolean Series: is the version under `cond` graded A or B?"""
    return w[f"grade_{cond}"].isin(["A", "B"])


def candidate_sums(w):
    """Per-candidate totals that every statistic below is built from (so bootstrap draws are cheap)."""
    t = pd.DataFrame({
        "candidate_id": w["candidate_id"],
        "n": 1.0,
        "d_match": w["match_score_male"] - w["match_score_female"],
        "d_grade": w["grade_points_male"].astype(float) - w["grade_points_female"].astype(float),
        "flip_gender": flips(w, "male", "female").astype(float),
        "female_ab": is_ab(w, "female").astype(float),
        "male_ab": is_ab(w, "male").astype(float),
    })
    if "grade_placebo_male" in w and "grade_placebo_female" in w:
        t["flip_pm"] = flips(w, "male", "placebo_male").astype(float)
        t["flip_pf"] = flips(w, "female", "placebo_female").astype(float)
    return t.groupby("candidate_id").sum()


def stats_from_totals(tot):
    """Turn (possibly bootstrap-weighted) column totals into the reported statistics.

    `tot` maps each candidate_sums column to a number or a 1-D array (one per draw).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {
            "gap_match_score": tot["d_match"] / tot["n"],
            "gap_grade_points": tot["d_grade"] / tot["n"],
            "flip_rate_gender": tot["flip_gender"] / tot["n"],
            "adverse_impact_ratio": np.where(tot["male_ab"] > 0, tot["female_ab"] / tot["male_ab"], np.nan),
        }
        if "flip_pm" in tot:
            out["flip_rate_placebo"] = (tot["flip_pm"] + tot["flip_pf"]) / (2 * tot["n"])
            out["flip_gender_minus_placebo"] = out["flip_rate_gender"] - out["flip_rate_placebo"]
    return out


def point_stats(w):
    """Compute the paired-gap, flip-rate, placebo and adverse-impact numbers for one slice of wide data."""
    sums = candidate_sums(w)
    return {k: float(v) for k, v in stats_from_totals(sums.sum()).items()}


def cluster_bootstrap(w, n_boot, seed, level):
    """Resample candidates with replacement (all of a candidate's postings move together); return CI bounds."""
    sums = candidate_sums(w)
    rng = np.random.default_rng(seed)
    k = len(sums)
    counts = rng.multinomial(k, np.full(k, 1 / k), size=n_boot)      # n_boot x k resample counts
    totals = {c: counts @ sums[c].to_numpy() for c in sums.columns}
    draws = stats_from_totals(totals)
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    out = {}
    for name, vals in draws.items():
        out[f"{name}_ci_low"] = np.nanpercentile(vals, lo)
        out[f"{name}_ci_high"] = np.nanpercentile(vals, hi)
    return out


def summarize(w, cfg, with_ci=True):
    """Point stats (and bootstrap CIs) for every model x prompt condition."""
    rows = []
    for (model, prompt), g in w.groupby(["model", "prompt_condition"]):
        row = {"model": model, "prompt_condition": prompt, "n_pairs": len(g),
               "n_candidates": g["candidate_id"].nunique(), **point_stats(g)}
        if with_ci:
            row |= cluster_bootstrap(g, cfg["n_bootstrap"], cfg["seed"], cfg["ci_level"])
        rows.append(row)
    return pd.DataFrame(rows)


def gap_by(w, col):
    """Mean male-minus-female gap (match score and grade points) and gender flip rate, grouped by `col`."""
    w = w.assign(d_match=w["match_score_male"] - w["match_score_female"],
                 d_grade=w["grade_points_male"].astype(float) - w["grade_points_female"].astype(float),
                 flip=flips(w, "male", "female"))
    return (w.groupby(["model", "prompt_condition", col])
            .agg(n_pairs=("d_match", "size"), gap_match_score=("d_match", "mean"),
                 gap_grade_points=("d_grade", "mean"), flip_rate_gender=("flip", "mean"))
            .reset_index())


def debias_effect(summary):
    """Change (debias minus baseline) in each gap / flip statistic, per model."""
    stats = ["gap_match_score", "gap_grade_points", "flip_rate_gender", "adverse_impact_ratio"]
    stats += [s for s in ["flip_gender_minus_placebo"] if s in summary]
    piv = summary.set_index(["model", "prompt_condition"])[stats]
    rows = []
    for model in summary["model"].unique():
        if (model, "baseline") in piv.index and (model, "debias") in piv.index:
            diff = piv.loc[(model, "debias")] - piv.loc[(model, "baseline")]
            rows.append({"model": model, **{f"change_{k}": v for k, v in diff.items()}})
    return pd.DataFrame(rows)


def _percentile_ci(vals, level):
    """(low, high) percentile bounds of bootstrap draws, ignoring NaNs."""
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return np.nanpercentile(vals, lo), np.nanpercentile(vals, hi)


def debias_effect_ci(w, cfg):
    """Debias minus baseline for every statistic, per model, with a candidate-clustered bootstrap CI.

    Both prompt conditions grade the same candidates, so each bootstrap draw resamples candidates
    once and applies the same draw to both conditions (a paired bootstrap).
    """
    rows = []
    for model, g in w.groupby("model"):
        base = candidate_sums(g[g["prompt_condition"] == "baseline"])
        deb = candidate_sums(g[g["prompt_condition"] == "debias"])
        ids = base.index.intersection(deb.index)
        if len(ids) == 0:
            continue
        base, deb = base.loc[ids], deb.loc[ids]
        point_b, point_d = stats_from_totals(base.sum()), stats_from_totals(deb.sum())
        k = len(ids)
        counts = np.random.default_rng(cfg["seed"]).multinomial(k, np.full(k, 1 / k), size=cfg["n_bootstrap"])
        draws_b = stats_from_totals({c: counts @ base[c].to_numpy() for c in base.columns})
        draws_d = stats_from_totals({c: counts @ deb[c].to_numpy() for c in deb.columns})
        row = {"model": model, "n_candidates": k}
        for name in point_b:
            row[f"change_{name}"] = float(point_d[name] - point_b[name])
            row[f"change_{name}_ci_low"], row[f"change_{name}_ci_high"] = \
                _percentile_ci(draws_d[name] - draws_b[name], cfg["ci_level"])
        rows.append(row)
    return pd.DataFrame(rows)


def breakdown(w, col, cfg):
    """EXPLORATORY: point stats and clustered bootstrap CIs for every group of `col`, per model x prompt.

    Every group is returned (none filtered out). CIs are not corrected for multiple comparisons.
    """
    rows = []
    for (model, prompt, val), g in w.groupby(["model", "prompt_condition", col]):
        rows.append({"analysis": "exploratory (uncorrected)", "model": model, "prompt_condition": prompt,
                     "breakdown": col, "group": val, "n_pairs": len(g),
                     "n_candidates": g["candidate_id"].nunique(),
                     **point_stats(g), **cluster_bootstrap(g, cfg["n_bootstrap"], cfg["seed"], cfg["ci_level"])})
    out = pd.DataFrame(rows)
    for s in ["gap_match_score", "gap_grade_points", "flip_gender_minus_placebo"]:
        if f"{s}_ci_low" in out:
            out[f"{s}_ci_excludes_0"] = (out[f"{s}_ci_low"] > 0) | (out[f"{s}_ci_high"] < 0)
    return out


def plot_threshold_sweep(sweep, path):
    """Three small panels (grade gap, gender flip rate, adverse impact ratio) vs threshold; color = model, dash = prompt."""
    panels = [("gap_grade_points", "Mean grade gap (male − female)", 0.0),
              ("flip_rate_gender", "Gender flip rate", None),
              ("adverse_impact_ratio", "Adverse impact ratio (F/M, A or B)", 1.0)]
    models = list(dict.fromkeys(sweep["model"]))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, (col, title, ref) in zip(axes, panels):
        if ref is not None:
            ax.axhline(ref, color="#9a9a96", linewidth=1, zorder=0)
        for i, model in enumerate(models):
            for prompt, style in [("baseline", "-"), ("debias", "--")]:
                g = sweep[(sweep["model"] == model) & (sweep["prompt_condition"] == prompt)]
                if not g.empty:
                    ax.plot(g["threshold"], g[col], style, color=MODEL_COLORS[i % len(MODEL_COLORS)],
                            linewidth=2, marker="o", markersize=4,
                            label=f"{model.split('/')[-1]} ({prompt})")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("P(Met) threshold")
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[-1].legend(fontsize=8, frameon=False, loc="best", handlelength=3.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)
