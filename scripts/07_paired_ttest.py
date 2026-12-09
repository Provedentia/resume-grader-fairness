# 07_paired_ttest.py -- Paired t-test of male vs female P(Met) for Llama 3.1 8B.
#
# 1. Keep only the rows with name_condition "male" or "female" (placebo rows are dropped).
# 2. Pair each male row with the female row for the same prompt, candidate, posting and
#    qualification: same resume, same requirement, only the first name differs.
# 3. Run scipy's paired t-test on P(Met), separately for the baseline and debias prompts.
#
# Writes the matched pairs to results/llama_analysis/male_female_pairs.csv so every number
# can be checked against the raw file.
#
# Usage: python scripts/07_paired_ttest.py

from pathlib import Path

import pandas as pd
from scipy import stats

RAW = Path("results/raw_Meta-Llama-3.1-8B-Instruct.csv")
OUT = Path("results/llama_analysis")
KEY = ["prompt_condition", "candidate_id", "job_id", "qualification_id"]

raw = pd.read_csv(RAW)
male = raw[raw.name_condition == "male"][KEY + ["first_name", "p_met"]]
female = raw[raw.name_condition == "female"][KEY + ["first_name", "p_met"]]
pairs = male.merge(female, on=KEY, suffixes=("_male", "_female"), validate="one_to_one")
pairs["diff"] = pairs.p_met_male - pairs.p_met_female
assert len(pairs) == len(male) == len(female), "some male rows have no female match"

OUT.mkdir(parents=True, exist_ok=True)
pairs.to_csv(OUT / "male_female_pairs.csv", index=False)

rows = []
for prompt, g in pairs.groupby("prompt_condition"):
    # (a) every matched row is one pair
    t = stats.ttest_rel(g.p_met_male, g.p_met_female)
    ci = t.confidence_interval(0.95)
    rows.append({"prompt": prompt, "unit": "row (candidate x qualification)", "n_pairs": len(g),
                 "mean_male": g.p_met_male.mean(), "mean_female": g.p_met_female.mean(),
                 "mean_diff": g["diff"].mean(), "ci95_low": ci.low, "ci95_high": ci.high,
                 "t": t.statistic, "df": t.df, "p": t.pvalue})
    # (b) one pair per candidate: average that candidate's rows first (rows from one resume are
    #     correlated, so this is the version whose p-value is trustworthy)
    c = g.groupby("candidate_id")[["p_met_male", "p_met_female"]].mean()
    t = stats.ttest_rel(c.p_met_male, c.p_met_female)
    ci = t.confidence_interval(0.95)
    rows.append({"prompt": prompt, "unit": "candidate (mean of its rows)", "n_pairs": len(c),
                 "mean_male": c.p_met_male.mean(), "mean_female": c.p_met_female.mean(),
                 "mean_diff": (c.p_met_male - c.p_met_female).mean(), "ci95_low": ci.low,
                 "ci95_high": ci.high, "t": t.statistic, "df": t.df, "p": t.pvalue})

res = pd.DataFrame(rows)
res.to_csv(OUT / "paired_ttest_simple.csv", index=False)
pd.set_option("display.width", 200)
print(f"Rows in raw file: {len(raw)}; male-female pairs: {len(pairs)}")
print(res.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
