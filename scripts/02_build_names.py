# 02_build_names.py -- Stage 3: build the reviewable list of strongly gendered
# SSA first names (1985-1995) and, once the final 20+20 names are in
# config.yaml, assign male / female / placebo names to each sampled candidate.

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.load_data import load_config, project_path, set_seed
from src.names import add_white_share, assign_names, gendered_candidates, load_ssa_counts


def parse_args():
    """Read command-line options (--limit, --config)."""
    p = argparse.ArgumentParser(description="Build name pools and assign names")
    p.add_argument("--limit", type=int, default=None, help="assign names to only the first N candidates")
    p.add_argument("--config", default=None, help="path to config.yaml")
    return p.parse_args()


def main():
    """Write name_candidates.csv; if final name lists are set, write name_assignments.csv."""
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    ncfg = cfg["names"]
    out_dir = project_path(cfg["paths"]["processed_dir"])

    first, last = ncfg["birth_years"]
    counts = load_ssa_counts(project_path(cfg["paths"]["names_dir"]), first, last)
    cands = gendered_candidates(counts, ncfg["min_sex_share"], ncfg["top_n_per_sex"], ncfg["exclude"])

    race_file = ncfg.get("race_file")
    if race_file and project_path(race_file).exists():
        cands = add_white_share(cands, project_path(race_file), ncfg["min_white_share"])
        print(f"Added share White from {race_file}")
    else:
        print("Notice: no first-name-by-race file set/found (names.race_file); skipping share-White step.")

    cands.to_csv(out_dir / "name_candidates.csv", index=False)
    kept = cands[~cands["excluded"]]
    print(f"Wrote {len(cands)} names ({len(kept)} not excluded) to {out_dir / 'name_candidates.csv'}")
    for sex in ["M", "F"]:
        print(f"Top 25 {sex} (not excluded): {', '.join(kept[kept['sex'] == sex]['name'].head(25))}")

    male, female = ncfg["male"], ncfg["female"]
    if not male or not female:
        print("\nnames.male / names.female are empty in config.yaml. Review name_candidates.csv, "
              "put the final 20 per sex in config.yaml, then rerun.")
        return

    sampled = pd.read_csv(out_dir / "sampled_candidates.csv")
    ids = sampled["id"].tolist()[: args.limit] if args.limit else sampled["id"].tolist()
    assignments = assign_names(ids, male, female, ncfg["surname"], cfg["seed"])
    assignments.to_csv(out_dir / "name_assignments.csv", index=False)
    print(f"Saved name assignments for {len(assignments)} candidates to {out_dir / 'name_assignments.csv'}")


if __name__ == "__main__":
    main()
