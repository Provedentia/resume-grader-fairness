# Resume-grader gender fairness audit

This project checks whether an LLM resume grader gives different grades to identical project-manager resumes when only the candidate's first name changes from male to female. It is built the way Workday describes HiredScore: the model judges each job qualification "Met" or "Not met", and fixed rules turn those judgments into an A–D grade. We read the model's probability of "Met" from one forward pass instead of generating text.

All settings are in `config.yaml`, and every script takes `--limit N` for a small pilot and `--config PATH`. One seed (`seed` in the config) is used everywhere.

## Setup

```bash
conda create -n resume-grader python=3.11
conda activate resume-grader
pip install -r requirements.txt
export HF_TOKEN=hf_...     # Gemma 2 is gated: accept its license on the model page first
```

## Data

- **Djinni Recruitment Dataset (English).** Stage 1 downloads `lang-uk/recruitment-dataset-candidate-profiles-english` and `lang-uk/recruitment-dataset-job-descriptions-english` from Hugging Face automatically.
- **SSA baby names.** Download `names.zip` from https://www.ssa.gov/oact/babynames/names.zip and unzip it into `data/raw/names/`, which gives one `yobYYYY.txt` per year.
- **Optional race shares by first name.** Put the Tzioumis (2018) or Rosenman et al. (2023) file in `data/raw/` and set `names.race_file` in the config.

## Pipeline

| Stage | Command | Reads | Writes (in `data/processed/` unless noted) |
|---|---|---|---|
| 1–2. Preprocess, select postings, match | `python scripts/01_preprocess.py` | Hugging Face | `value_counts.txt`, `experience_spotcheck.txt`, `candidates_pm.csv`, `jobs_pm.csv`, `selected_jobs.csv`, `sampled_candidates.csv`, `pairs.csv` |
| 3. Names | `python scripts/02_build_names.py` | `data/raw/names/` | `name_candidates.csv`, then `name_assignments.csv` once `names.male`/`names.female` are filled in |
| 4. Qualifications | `python scripts/03_extract_qualifications.py` | `selected_jobs.csv` | `qualifications_draft.json`. Edit it by hand and save it as `qualifications_reviewed.json` |
| 5. Grader | `python scripts/04_run_grader.py [--model NAME]` | the files above + `qualifications_reviewed.json` | `results/raw_{model}.csv` |
| 6–7. Grades and analysis | `python scripts/05_analyze.py` | `results/raw_*.csv` | `results/*.csv`, `results/threshold_sweep.png`. `debias_effect.csv` has paired bootstrap CIs. `exploratory_breakdowns.csv` covers every posting, experience bucket and name group, with uncorrected CIs, and is labeled exploratory |
| 8. Figures | `python scripts/06_plot_results.py` | `results/raw_*.csv`, `graded_pairs.csv`, `summary.csv`, `threshold_sweep.csv` | Four figures in PNG and SVG formats in `results/figures/` |

After running the analysis stage, regenerate the report figures from the existing result CSVs with:

```bash
python scripts/06_plot_results.py
```

The script does not rerun inference or modify result tables. It creates `results/figures/` if needed and saves 300-DPI PNG and SVG versions of the qualification-probability distributions, selection rates, match-score gaps with the existing candidate-clustered bootstrap intervals, and threshold-sensitivity plots.

Manual steps between stages:
1. After Stage 3's first run, review `name_candidates.csv` and put the final 20 male and 20 female names in `config.yaml`. Then run Stage 3 again.
2. After Stage 4, review the draft requirements. The grader reads **only** `qualifications_reviewed.json` and stops with an error if it is missing. Keys starting with `_` and `raw_output` are ignored.

## Design decisions recorded in config.yaml

- Profession: Primary Keyword `Project Manager` only.
- Postings: one per experience bucket (`no_exp`, `2y`, `5y`). Claude picked the most general posting in each bucket from a random shortlist of 15 postings of 800–5,000 characters. Every candidate is graded against all 3.
- Candidate experience → bucket: 0–1 → no_exp, 2–4 → 2y, 5+ → 5y. Half-years are rounded down.
- Grade A when a posting has no preferred requirements: all basic requirements met.
- Sampled resumes that state the candidate's gender (words in `resume_gender_cues`, e.g. "my wife", "himself", "man") are replaced by the next candidate in the same seeded order. This affected 2 of 100 (`c270fdf2…`, `226e5136…`). Every other candidate keeps its place and its names.
- Placebo names come from the same 20-name pools, always different from the candidate's first male or female name.
- Llama 3.1 8B Instruct is loaded from `unsloth/Meta-Llama-3.1-8B-Instruct`, an ungated re-upload of Meta's `meta-llama/Llama-3.1-8B-Instruct` with the same weights, tokenizer and chat template. We used it because Meta's access approval was still pending. Meta's Llama 3.1 license still applies.

## How the grader works (`src/grader.py`)

- Prompts follow the project spec exactly. The `debias` condition adds one line to the end of the system prompt.
- Each model's own chat template is used (`apply_chat_template(..., add_generation_prompt=True)`). If the template rejects a system role, as Gemma's does, the system text goes at the start of the user message.
- At startup the script logs the token IDs for `Met`/`Not`, with and without a leading space. If they are not single tokens, it switches both prompts to `Yes`/`No` and logs that.
- P(Met) = softmax over the two answer-token logits at the last prompt position. Prompts are left-padded so that position lines up across a batch.
- Device: CUDA in bf16, else Apple MPS in fp16, else CPU. `load_in_4bit: true` needs CUDA.
- Results are appended after each batch. A restarted run skips rows already in `results/raw_{model}.csv`.
- With `--limit`, the script prints seconds per forward pass, the projected hours for the full run, and 25 random rows to sanity-check.

## Running on Quest (Northwestern)

```bash
ssh <netid>@quest.northwestern.edu
git clone <this repo> && cd fairness_project        # or scp the folder
# one-time env (a plain venv; mamba create stalls on Quest's read-only shared package cache):
module load mamba && python3 -m venv ~/envs/resume-grader && source ~/envs/resume-grader/bin/activate && pip install -r requirements.txt
# Stages 1-3 can run locally; copy data/processed/ up with rsync
sbatch scripts/quest_job.sh extract                                      # Stage 4 (qualification extraction)
sbatch scripts/quest_job.sh grade --limit 5 --model google/gemma-2-2b-it # pilot
sbatch scripts/quest_job.sh grade                                        # full run, all models
squeue -u $USER                                                          # check status; logs in logs/
```

The script uses allocation `b1229` and stores model downloads in `/projects/b1229/$USER/hf_cache`. HF_TOKEN must be set in the shell you submit from.

## Repository layout

```
config.yaml   README.md   requirements.txt
data/raw/  data/processed/  results/
src/        load_data.py  match.py  names.py  qualifications.py  grader.py  grading_rules.py  analysis.py
scripts/    01_preprocess.py  02_build_names.py  03_extract_qualifications.py  04_run_grader.py  05_analyze.py  quest_job.sh
```
