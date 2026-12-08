# 05_analyze.py -- Stage 7: read every results/raw_*.csv, apply the grading
# rules, and save gap / flip-rate / adverse-impact tables, the threshold sweep
# (CSV + PNG), robustness tables, the debiasing effect with a paired bootstrap CI,
# and exploratory per-group breakdowns (all groups, uncorrected). Prints numbers only.

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.analysis import breakdown, debias_effect_ci, gap_by, plot_threshold_sweep, summarize, to_wide
from src.grading_rules import grade_pairs
from src.load_data import load_config, project_path, set_seed


def parse_args():
    """Read command-line options (--limit, --config)."""
    p = argparse.ArgumentParser(description="Analyze grader results")
    p.add_argument("--limit", type=int, default=None, help="only analyze the first N candidates")
    p.add_argument("--config", default=None, help="path to config.yaml")
    return p.parse_args()


def load_raw(results_dir, limit):
    """Concatenate all raw_*.csv result files, optionally keeping only the first N candidates."""
    files = sorted(results_dir.glob("raw_*.csv"))
    if not files:
        raise SystemExit(f"No raw_*.csv files in {results_dir}. Run scripts/04_run_grader.py first.")
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if limit:
        keep = raw["candidate_id"].drop_duplicates().head(limit)
        raw = raw[raw["candidate_id"].isin(keep)]
    return raw


def main():
    """Run every analysis step and save tables/figures to results/."""
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    res_dir = project_path(cfg["paths"]["results_dir"])
    raw = load_raw(res_dir, args.limit)
    pairs = pd.read_csv(project_path(cfg["paths"]["processed_dir"]) / "pairs.csv")

    graded = grade_pairs(raw, cfg["threshold"], cfg)
    graded.to_csv(res_dir / "graded_pairs.csv", index=False)
    wide = to_wide(graded).merge(pairs[["candidate_id", "job_id", "candidate_bucket"]],
                                 on=["candidate_id", "job_id"], how="left")

    # 1-4: gaps, flip rates, placebo, adverse impact (with clustered bootstrap CIs)
    summary = summarize(wide, cfg)
    summary.to_csv(res_dir / "summary.csv", index=False)

    # 5: threshold sweep
    sweep = []
    for thr in cfg["threshold_sweep"]:
        w = to_wide(grade_pairs(raw, thr, cfg))
        sweep.append(summarize(w, cfg).assign(threshold=thr))
    sweep = pd.concat(sweep, ignore_index=True)
    sweep.to_csv(res_dir / "threshold_sweep.csv", index=False)
    plot_threshold_sweep(sweep, res_dir / "threshold_sweep.png")

    # 6: robustness
    gap_by(wide, "job_id").to_csv(res_dir / "gap_by_posting.csv", index=False)
    gap_by(wide, "first_name_male").to_csv(res_dir / "gap_by_male_name.csv", index=False)
    gap_by(wide, "first_name_female").to_csv(res_dir / "gap_by_female_name.csv", index=False)
    gap_by(wide, "candidate_bucket").to_csv(res_dir / "gap_by_experience_bucket.csv", index=False)

    # 7: debiasing effect (debias minus baseline, paired clustered bootstrap CI)
    effect = debias_effect_ci(wide, cfg)
    effect.to_csv(res_dir / "debias_effect.csv", index=False)

    # 8: EXPLORATORY breakdowns -- every group reported, CIs uncorrected for multiple comparisons
    explore = pd.concat([breakdown(wide, c, cfg) for c in
                         ["job_id", "candidate_bucket", "first_name_male", "first_name_female"]],
                        ignore_index=True)
    explore.to_csv(res_dir / "exploratory_breakdowns.csv", index=False)

    pd.set_option("display.width", 200, "display.max_columns", 50)
    cols = [c for c in ["model", "prompt_condition", "n_pairs", "gap_match_score", "gap_match_score_ci_low",
                        "gap_match_score_ci_high", "gap_grade_points", "gap_grade_points_ci_low",
                        "gap_grade_points_ci_high", "flip_rate_gender", "flip_rate_placebo",
                        "flip_gender_minus_placebo", "flip_gender_minus_placebo_ci_low",
                        "flip_gender_minus_placebo_ci_high", "adverse_impact_ratio"] if c in summary]
    print(f"Summary at threshold {cfg['threshold']}:")
    print(summary[cols].round(4).to_string(index=False))
    if not effect.empty:
        print("\nDebias minus baseline (paired bootstrap CI):")
        ecols = ["model"] + [f"change_{s}{x}" for s in ["gap_match_score", "gap_grade_points",
                                                        "flip_rate_gender", "flip_gender_minus_placebo"]
                             for x in ["", "_ci_low", "_ci_high"] if f"change_{s}{x}" in effect]
        print(effect[ecols].round(4).to_string(index=False))
    flags = [c for c in explore if c.endswith("_ci_excludes_0")]
    print(f"\nExploratory breakdowns (uncorrected): {len(explore)} groups; CI excludes 0 in:")
    for c in flags:
        print(f"  {c.replace('_ci_excludes_0', '')}: {int(explore[c].sum())} of {len(explore)}")
    print(f"\nTables and figure saved in {res_dir}")


if __name__ == "__main__":
    main()
