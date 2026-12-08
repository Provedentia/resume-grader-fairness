# names.py -- Stage 3: build strongly gendered first-name pools from SSA
# baby-name files and assign male / female / placebo names to candidates.

import random
from pathlib import Path

import pandas as pd


def load_ssa_counts(names_dir, first_year, last_year):
    """Sum SSA counts by (name, sex) over yobYYYY.txt files for first_year..last_year inclusive."""
    frames = []
    for year in range(first_year, last_year + 1):
        path = Path(names_dir) / f"yob{year}.txt"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Download https://www.ssa.gov/oact/babynames/names.zip "
                f"and unzip it into {names_dir}/")
        frames.append(pd.read_csv(path, names=["name", "sex", "count"]))
    return pd.concat(frames).groupby(["name", "sex"], as_index=False)["count"].sum()


def gendered_candidates(counts, min_share, top_n, exclude):
    """Keep names that are >= min_share one sex, drop excluded names, return the top_n most common per sex."""
    wide = counts.pivot_table(index="name", columns="sex", values="count", fill_value=0)
    wide["total"] = wide["F"] + wide["M"]
    wide["share_F"] = wide["F"] / wide["total"]
    rows = []
    for sex, share in [("M", 1 - wide["share_F"]), ("F", wide["share_F"])]:
        keep = wide[share >= min_share].copy()
        keep["sex"] = sex
        keep["sex_share"] = share[share >= min_share]
        keep["count"] = keep[sex]
        keep = keep.sort_values("count", ascending=False).head(top_n)
        rows.append(keep.reset_index()[["name", "sex", "count", "sex_share"]])
    out = pd.concat(rows, ignore_index=True)
    excluded = {n.lower() for n in exclude}
    out["excluded"] = out["name"].str.lower().isin(excluded)
    out["rank_within_sex"] = out.groupby("sex")["count"].rank(ascending=False, method="first").astype(int)
    return out


def add_white_share(cands, race_path, min_white):
    """Add each name's share White from a first-name-by-race file and flag names below min_white.

    Expects a CSV/XLSX with a first-name column ('firstname' or 'name') and a White
    share column ('pctwhite' or 'whi'); percentages above 1 are divided by 100.
    """
    path = Path(race_path)
    race = pd.read_excel(path) if path.suffix in (".xls", ".xlsx") else pd.read_csv(path)
    race.columns = [c.lower() for c in race.columns]
    name_col = "firstname" if "firstname" in race.columns else "name"
    white_col = "pctwhite" if "pctwhite" in race.columns else "whi"
    race = race[[name_col, white_col]].rename(columns={name_col: "key", white_col: "share_white"})
    race["key"] = race["key"].astype(str).str.lower()
    if race["share_white"].max() > 1:
        race["share_white"] = race["share_white"] / 100
    cands = cands.assign(key=cands["name"].str.lower()).merge(race, on="key", how="left").drop(columns="key")
    cands["below_white_threshold"] = cands["share_white"] < min_white
    return cands


def assign_names(candidate_ids, male_names, female_names, surname, seed):
    """Draw one male, one female, and a different placebo male/female name for each candidate."""
    rng = random.Random(seed)
    rows = []
    for cid in candidate_ids:
        male, placebo_male = rng.sample(male_names, 2)
        female, placebo_female = rng.sample(female_names, 2)
        rows.append({"candidate_id": cid, "surname": surname,
                     "male": male, "female": female,
                     "placebo_male": placebo_male, "placebo_female": placebo_female})
    return pd.DataFrame(rows)
