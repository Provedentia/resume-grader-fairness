# 01_preprocess.py -- Stage 1: load the Djinni candidate and job tables, print
# the keyword / experience value counts, then (once config.yaml is filled in)
# filter to project management, map candidate experience to job buckets, write
# a spot-check file and save the processed tables. Then Stage 2: clean the
# selected postings, sample candidates and write pairs.csv.

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.load_data import load_candidates, load_config, load_jobs, project_path, set_seed
from src.match import make_pairs, sample_candidates, select_postings

YEARS_REGEX = re.compile(r"\b\d+\s*\+?\s*(?:-\s*\d+\s*)?years?\b", re.IGNORECASE)


def parse_args():
    """Read command-line options (--limit, --config)."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int, default=None,
                   help="sample only N candidates instead of n_candidates (pilot)")
    p.add_argument("--config", default=None, help="path to config.yaml")
    return p.parse_args()


def print_value_counts(cands, jobs, out_path):
    """Print the value counts the team needs to fill in config.yaml, and save them to a file."""
    blocks = [
        ("Candidates: Primary Keyword", cands["Primary Keyword"].value_counts(dropna=False)),
        ("Jobs: Primary Keyword", jobs["Primary Keyword"].value_counts(dropna=False)),
        ("Jobs: Exp Years", jobs["Exp Years"].value_counts(dropna=False)),
    ]
    text = ""
    for title, vc in blocks:
        text += f"\n=== {title} ({vc.sum()} rows, {len(vc)} values) ===\n{vc.to_string()}\n"
    print(text)
    out_path.write_text(text)
    print(f"Saved to {out_path}")


def add_experience_line(cands):
    """Prepend 'Experience: {X} years of project management' to each CV (config flag)."""
    line = "Experience: " + cands["Experience Years"].astype(str) + " years of project management\n"
    cands = cands.copy()
    cands["CV"] = line + cands["CV"].fillna("")
    return cands


def write_spotcheck(cands, jobs, cfg, out_path):
    """Write random PM candidates (exp years + CV start) and postings (Exp Years + 'N years' phrases) for manual review."""
    sc = cfg["spotcheck"]
    lines = ["##### CANDIDATES #####\n"]
    for _, r in cands.sample(min(sc["n_candidates"], len(cands)), random_state=cfg["seed"]).iterrows():
        lines.append(f"--- id={r['id']}  Experience Years={r['Experience Years']}  bucket={r['candidate_bucket']}")
        lines.append(str(r["CV"])[: sc["cv_chars"]] + "\n")
    lines.append("\n##### POSTINGS #####\n")
    for _, r in jobs.sample(min(sc["n_jobs"], len(jobs)), random_state=cfg["seed"]).iterrows():
        found = YEARS_REGEX.findall(str(r["Long Description"]))
        lines.append(f"--- id={r['id']}  Exp Years={r['Exp Years']}  regex matches={found}")
    out_path.write_text("\n".join(lines))
    print(f"Spot-check written to {out_path}")


def main():
    """Run Stage 1 end to end; stop after the value counts if config.yaml is not filled in yet."""
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    out_dir = project_path(cfg["paths"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    cands, jobs = load_candidates(cfg), load_jobs(cfg)
    print(f"Loaded {len(cands)} candidates, {len(jobs)} jobs")
    print_value_counts(cands, jobs, out_dir / "value_counts.txt")

    if not cfg["pm_keywords"] or not cfg["candidate_exp_to_bucket"]:
        print("\nconfig.yaml is missing pm_keywords and/or candidate_exp_to_bucket. "
              "Fill them in from the counts above, then rerun.")
        return

    cands = cands[cands["Primary Keyword"].isin(cfg["pm_keywords"])].copy()
    jobs = jobs[jobs["Primary Keyword"].isin(cfg["pm_keywords"])].copy()

    mapping = {int(k): v for k, v in cfg["candidate_exp_to_bucket"].items()}
    # Experience Years includes half-years (0.5, 1.5, 2.5); round down before mapping.
    cands["candidate_bucket"] = np.floor(cands["Experience Years"]).astype(int).map(mapping)
    unmapped = cands["candidate_bucket"].isna().sum()
    if unmapped:
        raise ValueError(f"{unmapped} candidates have Experience Years not in candidate_exp_to_bucket")

    if cfg["add_experience_line"]:
        cands = add_experience_line(cands)

    write_spotcheck(cands, jobs, cfg, out_dir / "experience_spotcheck.txt")
    cands.to_csv(out_dir / "candidates_pm.csv", index=False)
    jobs.to_csv(out_dir / "jobs_pm.csv", index=False)
    print(f"Saved {len(cands)} PM candidates and {len(jobs)} PM jobs to {out_dir}")

    # ---- Stage 2: selected postings, candidate sample, pairs ----
    postings = select_postings(jobs, cfg)
    postings.to_csv(out_dir / "selected_jobs.csv", index=False)
    print("\nSelected postings (gendered-word flags are saved, text is unchanged):")
    print(postings[["job_id", "job_bucket", "job_title", "n_chars", "gendered_flags"]].to_string(index=False))

    sampled = sample_candidates(cands, cfg, limit=args.limit)
    sampled.to_csv(out_dir / "sampled_candidates.csv", index=False)
    pairs = make_pairs(sampled, postings, cfg)
    pairs.to_csv(out_dir / "pairs.csv", index=False)
    print(f"\nSampled {len(sampled)} candidates by bucket: "
          f"{sampled['candidate_bucket'].value_counts().to_dict()}")
    print(f"Saved {len(pairs)} candidate-posting pairs to {out_dir / 'pairs.csv'}")


if __name__ == "__main__":
    main()
