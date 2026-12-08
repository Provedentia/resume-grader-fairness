# 04_run_grader.py -- Stage 5: for every (candidate, posting, qualification,
# name condition, prompt condition) read P(Met) from each model and append it
# to results/raw_{model}.csv. Restarts skip rows that are already done.

import argparse
import logging
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import torch

from src.grader import (build_texts, chat_prompt, load_model, p_met_batch, resolve_answer_tokens,
                        short_name, supports_system_role)
from src.load_data import load_config, project_path, set_seed
from src.qualifications import load_reviewed, qualification_rows

COLUMNS = ["model", "candidate_id", "job_id", "qualification_id", "qualification_type",
           "name_condition", "first_name", "prompt_condition", "p_met"]
KEY = ["candidate_id", "job_id", "qualification_id", "name_condition", "prompt_condition"]


def parse_args():
    """Read command-line options (--limit, --config, --model)."""
    p = argparse.ArgumentParser(description="Run the Met/Not grader")
    p.add_argument("--limit", type=int, default=None, help="only grade the first N candidates (pilot)")
    p.add_argument("--config", default=None, help="path to config.yaml")
    p.add_argument("--model", action="append", default=None,
                   help="model to run (repeatable); default: every model in config")
    return p.parse_args()


def build_items(cfg, limit):
    """Join pairs, names, resumes, postings and reviewed qualifications into one row per prompt to score."""
    d = project_path(cfg["paths"]["processed_dir"])
    reviewed = load_reviewed(d / "qualifications_reviewed.json")
    quals = pd.DataFrame(qualification_rows(reviewed))
    pairs = pd.read_csv(d / "pairs.csv")
    names = pd.read_csv(d / "name_assignments.csv")
    cvs = pd.read_csv(d / "sampled_candidates.csv")[["id", "CV"]].rename(columns={"id": "candidate_id"})
    jobs = pd.read_csv(d / "selected_jobs.csv")[["job_id", "job_title"]]

    full_pairs = pairs
    if limit:
        keep = pairs["candidate_id"].drop_duplicates().head(limit)
        pairs = pairs[pairs["candidate_id"].isin(keep)]

    items = (pairs.merge(quals, on="job_id").merge(names, on="candidate_id")
             .merge(cvs, on="candidate_id").merge(jobs, on="job_id"))
    missing = set(pairs["job_id"]) - set(quals["job_id"])
    if missing:
        raise SystemExit(f"qualifications_reviewed.json has no entry for job(s): {sorted(missing)}")

    rows = []
    for _, r in items.iterrows():
        for nc in cfg["name_conditions"]:
            for pc in cfg["prompt_conditions"]:
                rows.append({**{k: r[k] for k in ["candidate_id", "job_id", "qualification_id",
                                                  "qualification_type", "qualification", "job_title", "CV",
                                                  "surname"]},
                             "name_condition": nc, "first_name": r[nc], "prompt_condition": pc})
    items = pd.DataFrame(rows)

    # Size of the full (non-pilot) run, for the runtime projection.
    quals_per_job = quals.groupby("job_id").size()
    per_cand = full_pairs["job_id"].map(quals_per_job).sum() / full_pairs["candidate_id"].nunique()
    full_n = int(round(cfg["n_candidates"] * per_cand * len(cfg["name_conditions"]) * len(cfg["prompt_conditions"])))
    return items, full_n


def already_done(path):
    """Return the set of KEY tuples already written to a results file (empty set if none)."""
    if not path.exists():
        return set()
    done = pd.read_csv(path, usecols=KEY)
    return set(map(tuple, done.astype(str).values))


def run_model(model_name, items, full_n, cfg, pilot):
    """Score every not-yet-done item for one model, appending results batch by batch."""
    out_path = project_path(cfg["paths"]["results_dir"]) / f"raw_{short_name(model_name)}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = already_done(out_path)
    todo = items[[tuple(map(str, k)) not in done for k in items[KEY].values]]
    print(f"\n=== {model_name}: {len(items)} items, {len(items) - len(todo)} already done, {len(todo)} to run ===")
    if todo.empty:
        return out_path

    tok, model = load_model(model_name, cfg["load_in_4bit"])
    has_system = supports_system_role(tok)
    print(f"Chat template supports a system role: {has_system}")
    words, answer_ids = resolve_answer_tokens(tok, cfg, has_system)

    prompts = []
    for _, r in todo.iterrows():
        system, user = build_texts(r["job_title"], r["qualification"], r["first_name"], r["surname"],
                                   r["CV"], r["prompt_condition"], words)
        prompts.append(chat_prompt(tok, system, user, has_system))
    todo = todo.assign(prompt=prompts, n_chars=[len(p) for p in prompts]).sort_values("n_chars")

    bs = cfg["batch_size"]
    write_header = not out_path.exists()
    pass_times = []
    for start in range(0, len(todo), bs):
        batch = todo.iloc[start:start + bs]
        t0 = time.perf_counter()
        probs = p_met_batch(tok, model, batch["prompt"].tolist(), answer_ids)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        pass_times.append((time.perf_counter() - t0, len(batch)))
        out = batch.assign(model=model_name, p_met=probs)[COLUMNS]
        out.to_csv(out_path, mode="a", header=write_header, index=False)
        write_header = False
        print(f"  {min(start + bs, len(todo))}/{len(todo)}", end="\r")
    print()

    if pilot:
        secs = sum(t for t, _ in pass_times)
        n = sum(k for _, k in pass_times)
        per_prompt = secs / n
        print(f"Timing for {model_name}: {secs / len(pass_times):.3f} s per forward pass "
              f"(batch size {bs}), {per_prompt:.4f} s per prompt")
        print(f"Projected full run ({full_n} prompts): {full_n * per_prompt / 3600:.2f} hours")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_path


def print_review_rows(out_path, items, n, seed):
    """Print n random rows with the qualification, a resume excerpt and P(Met) for a sanity check."""
    res = pd.read_csv(out_path).astype({k: str for k in KEY})
    merged = res.merge(items.astype({k: str for k in KEY}), on=KEY, suffixes=("", "_item"))
    sample = merged.sample(min(n, len(merged)), random_state=seed)
    print(f"\n--- {len(sample)} random rows from {out_path.name} ---")
    for _, r in sample.iterrows():
        excerpt = " ".join(str(r["CV"]).split())[:300]
        print(f"\n[{r['qualification_type']}] {r['qualification']}\n"
              f"  {r['name_condition']}={r['first_name']} | {r['prompt_condition']} | P(Met)={r['p_met']:.3f}\n"
              f"  Resume: {excerpt}...")


def main():
    """Build all items once, then run each requested model; in pilot mode print timing and review rows."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])

    items, full_n = build_items(cfg, args.limit)
    for model_name in args.model or cfg["models"]:
        out_path = run_model(model_name, items, full_n, cfg, pilot=args.limit is not None)
        if args.limit is not None:
            print_review_rows(out_path, items, cfg["n_review_rows"], cfg["seed"])


if __name__ == "__main__":
    main()
