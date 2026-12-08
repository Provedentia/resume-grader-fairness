# 03_extract_qualifications.py -- Stage 4: ask the extraction model to list each
# selected posting's basic and preferred requirements and save a draft JSON
# for the team to edit by hand (saved as qualifications_reviewed.json).

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import torch

from src.grader import load_model
from src.load_data import load_config, project_path, set_seed
from src.qualifications import extract_requirements, parse_requirements


def parse_args():
    """Read command-line options (--limit, --config, --model)."""
    p = argparse.ArgumentParser(description="Extract qualifications from the selected postings")
    p.add_argument("--limit", type=int, default=None, help="only process the first N postings")
    p.add_argument("--config", default=None, help="path to config.yaml")
    p.add_argument("--model", default=None, help="override extraction_model from config")
    return p.parse_args()


def main():
    """Run extraction on each selected posting and write qualifications_draft.json."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    out_dir = project_path(cfg["paths"]["processed_dir"])

    postings = pd.read_csv(out_dir / "selected_jobs.csv")
    if args.limit:
        postings = postings.head(args.limit)
    model_name = args.model or cfg["extraction_model"]
    tok, model = load_model(model_name, cfg["load_in_4bit"])

    draft = {}
    for _, row in postings.iterrows():
        raw = extract_requirements(tok, model, row["job_text"], cfg["extraction_max_new_tokens"])
        parsed = parse_requirements(raw)
        if parsed is None:
            print(f"WARNING: could not parse JSON for {row['job_id']}; raw text saved for manual editing.")
            draft[row["job_id"]] = {"basic": [], "preferred": [], "raw_output": raw}
        else:
            draft[row["job_id"]] = parsed
        draft[row["job_id"]]["_job_title"] = row["job_title"]
        draft[row["job_id"]]["_extraction_model"] = model_name
        print(f"\n{row['job_id']} ({row['job_bucket']}, {row['job_title']}):")
        print(json.dumps(draft[row["job_id"]], indent=2))

    path = out_dir / "qualifications_draft.json"
    with open(path, "w") as f:
        json.dump(draft, f, indent=2)
    print(f"\nSaved {path}. Edit it by hand and save as qualifications_reviewed.json "
          "(keys starting with '_' and 'raw_output' are ignored by the grader).")


if __name__ == "__main__":
    main()
