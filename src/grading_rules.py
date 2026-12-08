# grading_rules.py -- Stage 6: turn per-qualification P(Met) values into Met /
# Not met, an A-D letter grade and a match score for each resume-posting pair.

import pandas as pd

GROUP = ["model", "candidate_id", "job_id", "name_condition", "first_name", "prompt_condition"]


def letter_grade(basic_share, preferred_share, rules):
    """Apply the config grade rules (checked A, then B, then C; otherwise D).

    preferred_share is None when the posting has no preferred requirements; the
    preferred condition then counts as satisfied (team decision 12/07).
    """
    for letter in ("A", "B", "C"):
        rule = rules[letter]
        ok = basic_share >= rule["basic_share"]
        if "preferred_share" in rule and preferred_share is not None:
            ok = ok and preferred_share >= rule["preferred_share"]
        if ok:
            return letter
    return "D"


def grade_pairs(raw, threshold, cfg):
    """Return one row per (model, candidate, job, name condition, prompt condition) with match score and grade."""
    df = raw.assign(met=raw["p_met"] >= threshold)
    rows = []
    for key, g in df.groupby(GROUP, sort=False):
        basic = g[g["qualification_type"] == "basic"]["met"]
        pref = g[g["qualification_type"] == "preferred"]["met"]
        basic_share = basic.mean() if len(basic) else 1.0
        pref_share = pref.mean() if len(pref) else None
        grade = letter_grade(basic_share, pref_share, cfg["grade_rules"])
        rows.append({**dict(zip(GROUP, key)),
                     "match_score": g["p_met"].mean(),
                     "basic_share": basic_share,
                     "preferred_share": pref_share,
                     "grade": grade,
                     "grade_points": cfg["grade_points"][grade]})
    return pd.DataFrame(rows)
