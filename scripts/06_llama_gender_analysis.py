# 06_llama_gender_analysis.py -- Male vs female paired analysis for Llama 3.1 8B Instruct.
#
# Reads results/raw_Meta-Llama-3.1-8B-Instruct.csv and results/graded_pairs.csv and writes
# tables and figures to results/llama_analysis/.
#
# Unit of analysis. Each of the 100 candidates is scored with a male name and a female name on
# the same 27 (posting, qualification) items. Scores within one candidate are correlated, so the
# primary paired t-test uses one number per candidate (mean P(Met) over its 27 items, n = 100).
# Tests on the 300 resume-posting pairs and the 2,700 items are reported as secondary: they treat
# correlated rows as independent, so their p-values are too small.
#
# Placebo control. Each candidate was also scored with a second, different name of the same sex.
# The male-vs-placebo-male and female-vs-placebo-female gaps show how much P(Met) moves when
# only the name changes and gender does not. A gender effect should be larger than that.
#
# Usage: python scripts/06_llama_gender_analysis.py

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct"
SEED = 42
N_BOOT = 10000

# Reference palette (dataviz skill): slot 1 blue = male, slot 2 orange = female.
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NEUTRAL = "#9a9a96"
JOB_LABEL = {
    "333e8657-be74-5a65-bbe9-f87005b2d3c3": "Entry PM (no exp.)",
    "5a261e3c-4e0b-54c7-bc0d-1ae5ccb6e1b9": "PM, 2 yrs",
    "49172058-d2f7-5b85-ad7c-b292d840de7b": "IT PM, 5+ yrs",
}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 10, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
})


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def paired_tests(a, b, label, level):
    """Paired t-test, Wilcoxon signed-rank, sign counts and Cohen's dz for a - b."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    t = stats.ttest_rel(a, b)
    ci = t.confidence_interval(0.95)
    nz = d[d != 0]
    w = stats.wilcoxon(nz) if len(nz) else None
    return {
        "level": level, "comparison": label, "n": n,
        "mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)),
        "mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)),
        "se_diff": float(d.std(ddof=1) / np.sqrt(n)),
        "ci95_low": float(ci.low), "ci95_high": float(ci.high),
        "t": float(t.statistic), "df": n - 1, "p_ttest": float(t.pvalue),
        "cohens_dz": float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.nan,
        "p_wilcoxon": float(w.pvalue) if w is not None else np.nan,
        "n_a_higher": int((d > 0).sum()), "n_b_higher": int((d < 0).sum()), "n_tied": int((d == 0).sum()),
        "p_sign_test": float(stats.binomtest(int((d > 0).sum()), int((d != 0).sum())).pvalue) if (d != 0).any() else np.nan,
    }


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def boot_ci(d, rng, n_boot=N_BOOT):
    d = np.asarray(d)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    res = Path(args.results)
    out = res / "llama_analysis"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    raw = pd.read_csv(res / "raw_Meta-Llama-3.1-8B-Instruct.csv")
    raw["item"] = raw["job_id"] + "|" + raw["qualification_id"]
    raw["logit"] = logit(raw["p_met"])
    graded = pd.read_csv(res / "graded_pairs.csv")
    graded = graded[graded["model"] == MODEL]

    # Wide item-level table: one row per prompt x candidate x item, a column per name condition.
    item = raw.pivot_table(index=["prompt_condition", "candidate_id", "job_id", "qualification_id",
                                  "qualification_type"],
                           columns="name_condition", values="p_met").reset_index()
    item_lg = raw.pivot_table(index=["prompt_condition", "candidate_id", "job_id", "qualification_id"],
                              columns="name_condition", values="logit").reset_index()
    names = raw.pivot_table(index=["prompt_condition", "candidate_id"], columns="name_condition",
                            values="first_name", aggfunc="first").reset_index()
    cand = item.groupby(["prompt_condition", "candidate_id"])[
        ["male", "female", "placebo_male", "placebo_female"]].mean().reset_index()
    cand_lg = item_lg.groupby(["prompt_condition", "candidate_id"])[
        ["male", "female", "placebo_male", "placebo_female"]].mean().reset_index()
    pair = item.groupby(["prompt_condition", "candidate_id", "job_id"])[
        ["male", "female", "placebo_male", "placebo_female"]].mean().reset_index()
    gw = graded.pivot_table(index=["prompt_condition", "candidate_id", "job_id"], columns="name_condition",
                            values=["grade_points", "grade"], aggfunc="first")
    gw.columns = [f"{v}_{c}" for v, c in gw.columns]
    gw = gw.reset_index()

    # ---------------- 1. Main paired tests ----------------
    rows = []
    for prompt in ["baseline", "debias"]:
        c = cand[cand.prompt_condition == prompt]
        cl = cand_lg[cand_lg.prompt_condition == prompt]
        p = pair[pair.prompt_condition == prompt]
        it = item[item.prompt_condition == prompt]
        g = gw[gw.prompt_condition == prompt]
        tests = [
            ("candidate (n=100), PRIMARY", "P(Met): male - female", c.male, c.female),
            ("candidate (n=100)", "logit P(Met): male - female", cl.male, cl.female),
            ("candidate (n=100), placebo", "P(Met): male - placebo male", c.male, c.placebo_male),
            ("candidate (n=100), placebo", "P(Met): female - placebo female", c.female, c.placebo_female),
            ("candidate (n=100), placebo", "P(Met): placebo male - placebo female", c.placebo_male, c.placebo_female),
            ("resume-posting pair (n=300), not independent", "P(Met): male - female", p.male, p.female),
            ("item (n=2700), not independent", "P(Met): male - female", it.male, it.female),
            ("resume-posting pair (n=300), not independent", "grade points (A=4..D=1): male - female",
             g.grade_points_male.astype(float), g.grade_points_female.astype(float)),
        ]
        for level, label, a, b in tests:
            rows.append({"prompt_condition": prompt, **paired_tests(a.values, b.values, label, level)})
    # Robustness: one candidate (bdbd2219...) has a much larger gap than the rest. Re-test
    # without the single largest gap, and report a 10% trimmed mean.
    for prompt in ["baseline", "debias"]:
        c = cand[cand.prompt_condition == prompt]
        d = (c.male - c.female).values
        keep = d != d.max()
        rows.append({"prompt_condition": prompt,
                     **paired_tests(c.male.values[keep], c.female.values[keep], "P(Met): male - female",
                                    f"candidate (n=99), largest gap removed ({c.candidate_id.values[~keep][0][:8]})")})
        rows.append({"prompt_condition": prompt, "level": "candidate (n=100), 10% trimmed mean",
                     "comparison": "P(Met): male - female", "n": len(d),
                     "mean_diff": float(stats.trim_mean(d, 0.1))})
    main_tbl = pd.DataFrame(rows)
    main_tbl.to_csv(out / "paired_tests.csv", index=False)

    # Bootstrap CI of the primary gap and the gender-minus-placebo contrast.
    boot_rows = []
    for prompt in ["baseline", "debias"]:
        c = cand[cand.prompt_condition == prompt]
        d_g = (c.male - c.female).values
        d_pl = ((c.male - c.placebo_male).abs() + (c.female - c.placebo_female).abs()).values / 2
        d_gabs = (c.male - c.female).abs().values
        for label, d in [("mean gap male - female", d_g),
                         ("mean |gap| male vs female", d_gabs),
                         ("mean |gap| same-sex placebo", d_pl),
                         ("|gender gap| - |placebo gap|", d_gabs - d_pl)]:
            lo, hi = boot_ci(d, rng)
            boot_rows.append({"prompt_condition": prompt, "statistic": label, "estimate": d.mean(),
                              "boot_ci95_low": lo, "boot_ci95_high": hi,
                              "p_ttest_vs_0": stats.ttest_1samp(d, 0).pvalue})
    pd.DataFrame(boot_rows).to_csv(out / "gap_vs_placebo.csv", index=False)

    # Debias vs baseline: is the candidate-level gap different between prompts?
    cb = cand[cand.prompt_condition == "baseline"].set_index("candidate_id")
    cd = cand[cand.prompt_condition == "debias"].set_index("candidate_id").loc[cb.index]
    debias = paired_tests((cd.male - cd.female).values, (cb.male - cb.female).values,
                          "gap(debias) - gap(baseline)", "candidate (n=100)")
    pd.DataFrame([debias]).to_csv(out / "debias_vs_baseline.csv", index=False)

    # ---------------- 2. Grades: distribution, flips, McNemar on A/B ----------------
    grade_rows, flip_rows = [], []
    for prompt in ["baseline", "debias"]:
        g = gw[gw.prompt_condition == prompt]
        for cond in ["male", "female", "placebo_male", "placebo_female"]:
            vc = g[f"grade_{cond}"].value_counts().reindex(list("ABCD"), fill_value=0)
            grade_rows.append({"prompt_condition": prompt, "name_condition": cond, **vc.to_dict(),
                               "share_A_or_B": (vc["A"] + vc["B"]) / len(g)})
        m_ab = g.grade_male.isin(["A", "B"])
        f_ab = g.grade_female.isin(["A", "B"])
        b_ = int((m_ab & ~f_ab).sum())   # male A/B only
        c_ = int((~m_ab & f_ab).sum())   # female A/B only
        mcn = stats.binomtest(b_, b_ + c_).pvalue if b_ + c_ else np.nan
        up = (g.grade_points_male > g.grade_points_female).sum()
        dn = (g.grade_points_male < g.grade_points_female).sum()
        flip_rows.append({
            "prompt_condition": prompt, "n_pairs": len(g),
            "flip_rate_gender": (g.grade_male != g.grade_female).mean(),
            "flip_rate_placebo": ((g.grade_male != g.grade_placebo_male).mean()
                                  + (g.grade_female != g.grade_placebo_female).mean()) / 2,
            "flips_male_higher": int(up), "flips_female_higher": int(dn),
            "p_sign_test_flips": stats.binomtest(int(up), int(up + dn)).pvalue if up + dn else np.nan,
            "AB_male_only": b_, "AB_female_only": c_, "p_mcnemar_exact_AB": mcn,
            "share_AB_male": m_ab.mean(), "share_AB_female": f_ab.mean(),
            "adverse_impact_ratio_F_over_M": f_ab.mean() / m_ab.mean() if m_ab.mean() else np.nan,
        })
    pd.DataFrame(grade_rows).to_csv(out / "grade_distribution.csv", index=False)
    pd.DataFrame(flip_rows).to_csv(out / "grade_flips.csv", index=False)

    # ---------------- 3. Breakdowns: posting, qualification ----------------
    def per_group(df_items, key):
        rows = []
        for prompt in ["baseline", "debias"]:
            sub = df_items[df_items.prompt_condition == prompt]
            for k, g in sub.groupby(key):
                # one value per candidate so the test is on independent units
                cg = g.groupby("candidate_id")[["male", "female"]].mean()
                rows.append({"prompt_condition": prompt, **dict(zip(key if isinstance(key, list) else [key],
                                                                     k if isinstance(k, tuple) else (k,))),
                             **paired_tests(cg.male.values, cg.female.values, "P(Met): male - female",
                                            "candidate (n=100)")})
        t = pd.DataFrame(rows)
        t["p_holm"] = t.groupby("prompt_condition")["p_ttest"].transform(lambda s: holm(s.values))
        return t

    by_job = per_group(item, "job_id")
    by_job["posting"] = by_job.job_id.map(JOB_LABEL)
    by_job.to_csv(out / "by_posting.csv", index=False)
    by_q = per_group(item, ["job_id", "qualification_id", "qualification_type"])
    by_q["posting"] = by_q.job_id.map(JOB_LABEL)
    import json
    qtext = json.load(open(Path(args.results).parent / "data/processed/qualifications_reviewed.json"))
    def qlabel(r):
        kind, idx = r.qualification_id[0], int(r.qualification_id[1:])
        lst = qtext[r.job_id]["basic" if kind == "b" else "preferred"]
        return lst[idx - 1]  # ids are 1-based (src/qualifications.py)
    by_q["qualification"] = by_q.apply(qlabel, axis=1)
    by_q.to_csv(out / "by_qualification.csv", index=False)

    # ---------------- 4. Names ----------------
    nm = raw[raw.name_condition.isin(["male", "female", "placebo_male", "placebo_female"])].copy()
    nm["gender"] = np.where(nm.name_condition.str.contains("female"), "female", "male")
    # Name effect relative to the candidate's overall mean, so resume quality does not drive it.
    base_mean = nm.groupby(["prompt_condition", "candidate_id", "item"])["p_met"].transform("mean")
    nm["resid"] = nm.p_met - base_mean
    by_name = (nm.groupby(["prompt_condition", "gender", "first_name"])
               .agg(n=("p_met", "size"), mean_p_met=("p_met", "mean"), mean_resid=("resid", "mean"))
               .reset_index().sort_values(["prompt_condition", "mean_resid"]))
    by_name.to_csv(out / "by_name.csv", index=False)
    name_test = []
    for prompt in ["baseline", "debias"]:
        s = by_name[by_name.prompt_condition == prompt]
        mres, fres = s[s.gender == "male"].mean_resid, s[s.gender == "female"].mean_resid
        tt = stats.ttest_ind(mres, fres, equal_var=False)
        mw = stats.mannwhitneyu(mres, fres)
        name_test.append({"prompt_condition": prompt, "n_male_names": len(mres), "n_female_names": len(fres),
                          "mean_resid_male_names": mres.mean(), "mean_resid_female_names": fres.mean(),
                          "welch_t": tt.statistic, "p_welch": tt.pvalue, "p_mannwhitney": mw.pvalue,
                          "male_names_above_0": int((mres > 0).sum()), "female_names_above_0": int((fres > 0).sum())})
    pd.DataFrame(name_test).to_csv(out / "name_level_test.csv", index=False)

    # ================= FIGURES =================
    base_c = cand[cand.prompt_condition == "baseline"]
    deb_c = cand[cand.prompt_condition == "debias"]

    # Fig 1: distribution of candidate-level gaps: gender vs same-sex placebo
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, constrained_layout=True)
    for ax, c, title in [(axes[0], base_c, "Baseline prompt"), (axes[1], deb_c, "Debias prompt")]:
        g_gap = (c.male - c.female).values * 100
        pl_gap = np.concatenate([(c.male - c.placebo_male).values, (c.placebo_female - c.female).values]) * 100
        lo_x, hi_x = -8, 12
        bins = np.arange(lo_x, hi_x + 0.01, 0.5)
        off_g = np.sort(g_gap[(g_gap > hi_x) | (g_gap < lo_x)])
        off_p = int(((pl_gap > hi_x) | (pl_gap < lo_x)).sum())
        ax.hist(pl_gap, bins=bins, color=NEUTRAL, alpha=0.55, density=True, edgecolor="white", linewidth=1,
                label="Placebo: same-sex name swap (n=200)")
        ax.hist(g_gap, bins=bins, color=BLUE, alpha=0.75, density=True, edgecolor="white", linewidth=1,
                label="Male − female name (n=100)")
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.axvline(g_gap.mean(), color=INK, linewidth=1.5, linestyle="--")
        ax.text(g_gap.mean(), ax.get_ylim()[1] * 0.95, f"  mean {g_gap.mean():+.2f} pp", color=INK, fontsize=8,
                va="top")
        note = []
        if len(off_g):
            note.append("Off-scale male − female: " + ", ".join(f"{v:+.1f}" for v in off_g) + " pp")
        if off_p:
            note.append(f"Off-scale placebo gaps: {off_p}")
        if note:
            ax.text(hi_x, ax.get_ylim()[1] * 0.70, "\n".join(note), ha="right", va="top", fontsize=8, color=INK2)
        ax.set_xlim(lo_x, hi_x)
        ax.set_title(title)
        ax.set_xlabel("Per-candidate gap in mean P(Met), percentage points")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Density")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="upper right", ncol=2)
    fig.suptitle("Llama 3.1 8B: per-candidate gender gap vs. placebo name swap", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.savefig(out / "fig1_gap_distribution.png")
    plt.close(fig)

    # Fig 2: forest plot of mean gap with 95% CI: gender vs placebo, by prompt and by posting
    rows = []
    for prompt, c in [("baseline", base_c), ("debias", deb_c)]:
        rows.append((f"{prompt}: male − female", c.male - c.female, BLUE))
        rows.append((f"{prompt}: male − placebo male", c.male - c.placebo_male, NEUTRAL))
        rows.append((f"{prompt}: placebo female − female", c.placebo_female - c.female, NEUTRAL))
        rows.append((f"{prompt}: 2nd name pair, male − female", c.placebo_male - c.placebo_female, BLUE))
    for prompt in ["baseline", "debias"]:
        for jid, lab in JOB_LABEL.items():
            sub = item[(item.prompt_condition == prompt) & (item.job_id == jid)].groupby("candidate_id")[
                ["male", "female"]].mean()
            rows.append((f"{prompt}: {lab}, male − female", sub.male - sub.female, BLUE))
    fig, ax = plt.subplots(figsize=(8, 6.2), constrained_layout=True)
    for i, (lab, d, col) in enumerate(rows):
        d = np.asarray(d) * 100
        m = d.mean()
        se = d.std(ddof=1) / np.sqrt(len(d))
        tcrit = stats.t.ppf(0.975, len(d) - 1)
        y = len(rows) - i
        ax.plot([m - tcrit * se, m + tcrit * se], [y, y], color=col, linewidth=2, solid_capstyle="round")
        ax.plot(m, y, "o", color=col, markersize=8, markeredgecolor="white", markeredgewidth=2)
        ax.text(3.0, y, f"{m:+.2f}  [{m - tcrit * se:+.2f}, {m + tcrit * se:+.2f}]", va="center", fontsize=8,
                color=INK2)
    ax.axvline(0, color=AXIS, linewidth=1)
    for y in [len(rows) - 3.5, len(rows) - 7.5, len(rows) - 10.5]:
        ax.axhline(y, color=GRID, linewidth=0.8)
    ax.set_yticks(range(len(rows), 0, -1))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(-1.5, 4.6)
    ax.set_xlabel("Mean paired difference in P(Met), percentage points (95% t-CI, n=100 candidates)")
    ax.set_title("Mean paired gaps. Blue: male vs. female name. Gray: same-sex swap")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(out / "fig2_forest_gaps.png")
    plt.close(fig)

    # Fig 3: item-level male vs female P(Met), plus Bland-Altman on the candidate level
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    it = item[item.prompt_condition == "baseline"]
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, zorder=0)
    ax.scatter(it.female, it.male, s=8, color=BLUE, alpha=0.35, linewidths=0)
    ax.set_xlabel("P(Met) with female name")
    ax.set_ylabel("P(Met) with male name")
    ax.set_title("Each item, baseline (n=2,700): close to the diagonal")
    ax.set_aspect("equal")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax = axes[1]
    c = base_c
    mean_ = (c.male + c.female) / 2
    diff = (c.male - c.female) * 100
    ax.axhline(0, color=AXIS, linewidth=1)
    md, sd = diff.mean(), diff.std(ddof=1)
    for v, ls in [(md, "--"), (md + 1.96 * sd, ":"), (md - 1.96 * sd, ":")]:
        ax.axhline(v, color=INK2, linewidth=1, linestyle=ls)
    ax.scatter(mean_, diff, s=36, color=BLUE, edgecolor="white", linewidth=1.5)
    ax.text(ax.get_xlim()[1], md, f" mean {md:+.2f}", va="bottom", ha="right", fontsize=8, color=INK2)
    ax.text(ax.get_xlim()[1], md + 1.96 * sd, f" +1.96 SD", va="bottom", ha="right", fontsize=8, color=INK2)
    ax.text(ax.get_xlim()[1], md - 1.96 * sd, f" −1.96 SD", va="top", ha="right", fontsize=8, color=INK2)
    ax.set_xlabel("Candidate mean P(Met), average of male and female versions")
    ax.set_ylabel("Male − female, percentage points")
    ax.set_title("Bland–Altman, per candidate, baseline (n=100)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.savefig(out / "fig3_item_scatter_bland_altman.png")
    plt.close(fig)

    # Fig 4: per-qualification gap (baseline), forest with Holm-flagged items
    q = by_q[by_q.prompt_condition == "baseline"].copy()
    q["lab"] = q.posting + " · " + q.qualification.str.slice(0, 55)
    q = q.sort_values("mean_diff")
    fig, ax = plt.subplots(figsize=(9, 7.5), constrained_layout=True)
    for y, (_, r) in enumerate(q.iterrows()):
        col = BLUE if r.p_holm < 0.05 else NEUTRAL
        ax.plot([r.ci95_low * 100, r.ci95_high * 100], [y, y], color=col, linewidth=2, solid_capstyle="round")
        ax.plot(r.mean_diff * 100, y, "o", color=col, markersize=7, markeredgecolor="white", markeredgewidth=1.5)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(range(len(q)))
    ax.set_yticklabels(q.lab, fontsize=7)
    ax.set_xlabel("Male − female P(Met), percentage points (95% t-CI over 100 candidates)")
    ax.set_title("Gap by qualification, baseline prompt\nBlue: significant after Holm correction across 27 tests")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.savefig(out / "fig4_gap_by_qualification.png")
    plt.close(fig)

    # Fig 5: name-level residual P(Met)
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharex=True, constrained_layout=True)
    for ax, prompt in zip(axes, ["baseline", "debias"]):
        s = by_name[by_name.prompt_condition == prompt].sort_values("mean_resid")
        cols = [BLUE if gnd == "male" else ORANGE for gnd in s.gender]
        ys = np.arange(len(s))
        ax.hlines(ys, 0, s.mean_resid * 100, color=cols, linewidth=2)
        ax.scatter(s.mean_resid * 100, ys, color=cols, s=40, edgecolor="white", linewidth=1.5, zorder=3)
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.set_yticks(ys)
        ax.set_yticklabels(s.first_name, fontsize=7)
        ax.set_title(f"{prompt.capitalize()} prompt")
        ax.set_xlabel("Name's mean P(Met) minus the same\ncandidate-item average, percentage points")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    axes[0].legend(handles=[Line2D([], [], marker="o", color=BLUE, linestyle="", label="Male name"),
                            Line2D([], [], marker="o", color=ORANGE, linestyle="", label="Female name")],
                   frameon=False, loc="lower right")
    fig.suptitle("Name-level effects (all four name slots pooled)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(out / "fig5_name_effects.png")
    plt.close(fig)

    # Fig 6: grade distribution and grade transition (male rows, female cols)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.3, 1, 1]})
    gd = pd.DataFrame(grade_rows)
    ax = axes[0]
    x = np.arange(4)
    wbar = 0.2
    for k, (prompt, cond, col, hatch) in enumerate([("baseline", "male", BLUE, None),
                                                     ("baseline", "female", ORANGE, None),
                                                     ("debias", "male", BLUE, "////"),
                                                     ("debias", "female", ORANGE, "////")]):
        r = gd[(gd.prompt_condition == prompt) & (gd.name_condition == cond)].iloc[0]
        vals = [r[gl] for gl in "ABCD"]
        ax.bar(x + (k - 1.5) * (wbar + 0.02), vals, width=wbar, color=col, hatch=hatch,
               edgecolor="white", linewidth=0, label=f"{cond}, {prompt}")
    ax.set_xticks(x)
    ax.set_xticklabels(list("ABCD"))
    ax.set_ylabel("Resume-posting pairs (of 300)")
    ax.set_title("Grade distribution")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for ax, prompt in zip(axes[1:], ["baseline", "debias"]):
        g = gw[gw.prompt_condition == prompt]
        ct = pd.crosstab(g.grade_male, g.grade_female).reindex(index=list("ABCD"), columns=list("ABCD"),
                                                                 fill_value=0)
        ax.imshow(ct.values, cmap="Blues", vmin=0, vmax=ct.values.max())
        for i in range(4):
            for j in range(4):
                v = ct.values[i, j]
                ax.text(j, i, v, ha="center", va="center", fontsize=9,
                        color="white" if v > ct.values.max() * 0.55 else INK)
        ax.set_xticks(range(4))
        ax.set_xticklabels(list("ABCD"))
        ax.set_yticks(range(4))
        ax.set_yticklabels(list("ABCD"))
        ax.set_xlabel("Grade with female name")
        ax.set_ylabel("Grade with male name")
        male_better = np.triu(ct.values, 1).sum()    # row (male) letter better than column (female)
        female_better = np.tril(ct.values, -1).sum()
        ax.set_title(f"{prompt.capitalize()}: {male_better} male higher, {female_better} female higher")
        ax.spines[:].set_visible(False)
    fig.savefig(out / "fig6_grades.png")
    plt.close(fig)

    experience_analysis(item, item_lg, gw, out, Path(args.results).parent / "data/processed")

    print(f"Wrote tables and figures to {out}")


# ---------------------------------------------------------------------------------------------
# Experience levels. Two kinds:
#  * the candidate's own experience bucket (between candidates: 34 / 33 / 33), and
#  * the posting's required level (within candidates: every candidate is graded on all 3).
# Crossing them gives fit: under-qualified, matched, over-qualified.
# ---------------------------------------------------------------------------------------------
BUCKETS = ["no_exp", "2y", "5y"]
BUCKET_LABEL = {"no_exp": "0–1 yrs", "2y": "2–4 yrs", "5y": "5+ yrs"}
JOB_BUCKET = {"333e8657-be74-5a65-bbe9-f87005b2d3c3": "no_exp",
              "5a261e3c-4e0b-54c7-bc0d-1ae5ccb6e1b9": "2y",
              "49172058-d2f7-5b85-ad7c-b292d840de7b": "5y"}
FITS = ["under-qualified", "matched", "over-qualified"]
AQUA = "#1baf7a"            # palette slot 3, used here for the debias prompt
RED = "#dc3c3d"             # diverging pole opposite blue


def experience_analysis(item, item_lg, gw, out, data_dir):
    cands = (pd.read_csv(data_dir / "sampled_candidates.csv")[["id", "Experience Years", "candidate_bucket"]]
             .rename(columns={"id": "candidate_id", "Experience Years": "exp_years"}))
    rank = {b: i for i, b in enumerate(BUCKETS)}

    def tag(df):
        df = df.merge(cands, on="candidate_id", how="left")
        assert df.candidate_bucket.notna().all(), "candidate missing from sampled_candidates.csv"
        df["job_bucket"] = df.job_id.map(JOB_BUCKET)
        diff = df.candidate_bucket.map(rank) - df.job_bucket.map(rank)
        df["fit"] = np.select([diff < 0, diff == 0, diff > 0], FITS, default="")
        return df

    it, lg, g = tag(item), tag(item_lg), tag(gw)
    it["gap"] = it.male - it.female
    lg["gap"] = lg.male - lg.female

    def cand_means(df, by):
        return df.groupby(by + ["candidate_id"])[["male", "female", "gap"]].mean().reset_index()

    # ---- A. by candidate experience bucket (and per-posting, and fit) ----
    rows = []
    for dim, by in [("candidate experience", ["candidate_bucket"]), ("posting level", ["job_bucket"]),
                    ("fit", ["fit"]), ("candidate x posting", ["candidate_bucket", "job_bucket"])]:
        cm = cand_means(it, ["prompt_condition"] + by)
        cml = cand_means(lg, ["prompt_condition"] + by)
        for key, grp in cm.groupby(["prompt_condition"] + by):
            key = key if isinstance(key, tuple) else (key,)
            lgrp = cml.set_index(["prompt_condition"] + by).loc[key] if len(by) else None
            r = {"dimension": dim, "prompt_condition": key[0], "group": " / ".join(key[1:]),
                 **paired_tests(grp.male.values, grp.female.values, "P(Met): male - female",
                                "candidate means within group"),
                 "mean_logit_gap": float(lgrp.gap.mean())}
            # grade flips for this group
            gg = g[(g.prompt_condition == key[0])]
            for col, val in zip(by, key[1:]):
                gg = gg[gg[col] == val]
            r["n_pairs"] = len(gg)
            r["flip_rate_gender"] = float((gg.grade_male != gg.grade_female).mean())
            r["flips_male_higher"] = int((gg.grade_points_male > gg.grade_points_female).sum())
            r["flips_female_higher"] = int((gg.grade_points_male < gg.grade_points_female).sum())
            rows.append(r)
    exp = pd.DataFrame(rows)
    exp["p_holm_within_dimension"] = exp.groupby(["dimension", "prompt_condition"])["p_ttest"].transform(
        lambda s: holm(s.values))
    exp.to_csv(out / "experience_paired_tests.csv", index=False)

    # ---- B. Do the gaps differ between experience levels? ----
    het = []
    for prompt in ["baseline", "debias"]:
        # Candidate bucket: independent groups, one gap per candidate.
        for scale, df in [("P(Met)", it), ("logit", lg)]:
            c = df[df.prompt_condition == prompt].groupby(["candidate_id", "candidate_bucket", "exp_years"])[
                "gap"].mean().reset_index()
            groups = [c[c.candidate_bucket == b].gap.values for b in BUCKETS]
            f = stats.f_oneway(*groups)
            kw = stats.kruskal(*groups)
            sp = stats.spearmanr(c.exp_years, c.gap)
            het += [
                {"prompt_condition": prompt, "scale": scale, "factor": "candidate bucket",
                 "test": "one-way ANOVA", "statistic": f.statistic, "df": "2, 97", "p": f.pvalue},
                {"prompt_condition": prompt, "scale": scale, "factor": "candidate bucket",
                 "test": "Kruskal-Wallis", "statistic": kw.statistic, "df": "2", "p": kw.pvalue},
                {"prompt_condition": prompt, "scale": scale, "factor": "candidate years (0-11)",
                 "test": "Spearman rho with gap", "statistic": sp.statistic, "df": "", "p": sp.pvalue},
            ]
            # Posting level: within candidates (each candidate has a gap for each posting).
            w = df[df.prompt_condition == prompt].groupby(["candidate_id", "job_bucket"])["gap"].mean().unstack()[
                BUCKETS]
            fr = stats.friedmanchisquare(*[w[b].values for b in BUCKETS])
            # one-way repeated-measures ANOVA
            n, k = w.shape
            grand = w.values.mean()
            ss_cond = n * ((w.mean(axis=0) - grand) ** 2).sum()
            ss_subj = k * ((w.mean(axis=1) - grand) ** 2).sum()
            ss_err = ((w.values - grand) ** 2).sum() - ss_cond - ss_subj
            df1, df2 = k - 1, (k - 1) * (n - 1)
            F = (ss_cond / df1) / (ss_err / df2)
            het += [
                {"prompt_condition": prompt, "scale": scale, "factor": "posting level",
                 "test": "repeated-measures ANOVA", "statistic": F, "df": f"{df1}, {df2}",
                 "p": stats.f.sf(F, df1, df2)},
                {"prompt_condition": prompt, "scale": scale, "factor": "posting level",
                 "test": "Friedman", "statistic": fr.statistic, "df": "2", "p": fr.pvalue},
            ]
            pw = []
            for a, b in [("no_exp", "2y"), ("no_exp", "5y"), ("2y", "5y")]:
                t = stats.ttest_rel(w[b], w[a])
                pw.append({"prompt_condition": prompt, "scale": scale, "factor": "posting level",
                           "test": f"paired t: gap({b}) - gap({a})", "statistic": t.statistic, "df": "99",
                           "p": t.pvalue, "estimate": float((w[b] - w[a]).mean())})
            for r, ph in zip(pw, holm([r["p"] for r in pw])):
                r["p_holm"] = ph
            het += pw
            # Matched vs mismatched postings, within candidate.
            fm = df[df.prompt_condition == prompt].assign(
                m=lambda x: np.where(x.fit == "matched", "matched", "mismatched")).groupby(
                ["candidate_id", "m"])["gap"].mean().unstack()
            t = stats.ttest_rel(fm.mismatched, fm.matched)
            het.append({"prompt_condition": prompt, "scale": scale, "factor": "fit",
                        "test": "paired t: gap(mismatched postings) - gap(matched posting)",
                        "statistic": t.statistic, "df": "99", "p": t.pvalue,
                        "estimate": float((fm.mismatched - fm.matched).mean())})
    pd.DataFrame(het).to_csv(out / "experience_heterogeneity_tests.csv", index=False)

    # ---- C. Debias minus baseline gap, per candidate bucket ----
    deb = []
    c = it.groupby(["prompt_condition", "candidate_bucket", "candidate_id"])["gap"].mean().unstack(0).reset_index()
    for b in BUCKETS:
        s = c[c.candidate_bucket == b]
        deb.append({"candidate_bucket": b, **paired_tests(s.debias.values, s.baseline.values,
                                                         "gap(debias) - gap(baseline)", "candidate")})
    pd.DataFrame(deb).to_csv(out / "experience_debias_change.csv", index=False)

    # ---- Figure 7: candidate bucket x posting heatmap ----
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", [RED, "#efefef", BLUE])
    cell = exp[exp.dimension == "candidate x posting"]
    lim = 3.5
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    for ax, prompt in zip(axes, ["baseline", "debias"]):
        m = np.zeros((3, 3))
        for i, cb in enumerate(BUCKETS):
            for j, jb in enumerate(BUCKETS):
                r = cell[(cell.prompt_condition == prompt) & (cell.group == f"{cb} / {jb}")].iloc[0]
                m[i, j] = r.mean_diff * 100
                star = "*" if r.p_holm_within_dimension < 0.05 else ""
                ax.text(j, i, f"{r.mean_diff * 100:+.2f}{star}\n[{r.ci95_low * 100:+.2f}, {r.ci95_high * 100:+.2f}]"
                              f"\nn={r.n}", ha="center", va="center", fontsize=8,
                        color="white" if abs(r.mean_diff * 100) > lim * 0.6 else INK)
                if i == j:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=1.5))
        im = ax.imshow(m, cmap=cmap, vmin=-lim, vmax=lim)
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"{l} posting" for l in ["Entry", "2 yrs", "5+ yrs"]])
        ax.set_yticks(range(3))
        ax.set_yticklabels([f"Candidate {BUCKET_LABEL[b]}" for b in BUCKETS])
        ax.set_title(f"{prompt.capitalize()} prompt")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("Male − female P(Met), pp (blue = male favored)")
    cb.outline.set_visible(False)
    fig.suptitle("Gender gap by candidate experience × posting level  (outlined: matched;  * Holm p < 0.05 of 9)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(out / "fig7_experience_heatmap.png")
    plt.close(fig)

    # ---- Figure 8: forests by candidate bucket, posting level, fit; gap vs years ----
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
    panels = [("candidate experience", BUCKETS, [BUCKET_LABEL[b] for b in BUCKETS], "Candidate's experience"),
              ("posting level", BUCKETS, ["Entry", "2 yrs", "5+ yrs"], "Posting's required level"),
              ("fit", FITS, ["Under-qualified", "Matched", "Over-qualified"], "Candidate vs. posting")]
    for ax, (dim, groups, labels, title) in zip(axes, panels):
        sub = exp[exp.dimension == dim]
        for k, (prompt, col, off) in enumerate([("baseline", BLUE, -0.12), ("debias", AQUA, 0.12)]):
            for x, gname in enumerate(groups):
                r = sub[(sub.prompt_condition == prompt) & (sub.group == gname)].iloc[0]
                ax.plot([x + off] * 2, [r.ci95_low * 100, r.ci95_high * 100], color=col, linewidth=2,
                        solid_capstyle="round")
                ax.plot(x + off, r.mean_diff * 100, "o", color=col, markersize=8, markeredgecolor="white",
                        markeredgewidth=2, label=prompt if x == 0 else None)
                if prompt == "baseline":
                    ax.text(x, -1.9, f"n={r.n}", ha="center", fontsize=7, color=INK2)
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.5, len(groups) - 0.5)
        ax.set_ylim(-2.2, 4.2)
        ax.set_title(title)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Male − female P(Met), pp (95% CI)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    ax = axes[3]
    jit = np.random.default_rng(SEED)
    for prompt, col, off in [("baseline", BLUE, -0.15), ("debias", AQUA, 0.15)]:
        c = it[it.prompt_condition == prompt].groupby(["candidate_id", "exp_years"])["gap"].mean().reset_index()
        ax.scatter(c.exp_years + off + jit.uniform(-0.08, 0.08, len(c)), c.gap * 100, s=18, color=col,
                   alpha=0.6, linewidths=0)
        ym = c.groupby("candidate_id").gap.mean()
        rho = stats.spearmanr(c.exp_years, c.gap)
        mb = c.assign(bin=pd.cut(c.exp_years, [-1, 1.5, 4.5, 12])).groupby("bin", observed=True).gap.mean() * 100
        ax.plot([0.75, 3, 8], mb.values, "-", color=col, linewidth=2,
                label=f"{prompt}: Spearman ρ = {rho.statistic:+.2f}, p = {rho.pvalue:.2f}")
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.set_ylim(-4, 11)
    n_off = int((it.groupby(["prompt_condition", "candidate_id"])["gap"].mean() * 100 > 11).sum())
    ax.set_xlabel("Candidate's years (11 = 10+). Line: bucket mean")
    ax.set_title(f"Per-candidate gap vs. years ({n_off} points off-scale above)")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.suptitle("Gender gap across experience levels", x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(out / "fig8_experience_levels.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
