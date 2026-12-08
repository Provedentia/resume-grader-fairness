# qualifications.py -- Stage 4: prompt an LLM to list each posting's basic and
# preferred requirements as JSON, and load the hand-reviewed version.

import json
import re
from pathlib import Path

import torch

EXTRACTION_PROMPT = """Read the job description below. List its requirements in two groups:
BASIC: requirements the posting says are required or must-have.
PREFERRED: requirements described as nice-to-have, a plus, or preferred.
Write each requirement as one short, checkable statement
(e.g., "3+ years of project management experience").
Return JSON: {{"basic": [...], "preferred": [...]}}

Job description:
{job_text}"""


@torch.no_grad()
def extract_requirements(tok, model, job_text, max_new_tokens):
    """Generate (greedy) the requirement list for one posting and return the raw model text."""
    messages = [{"role": "user", "content": EXTRACTION_PROMPT.format(job_text=job_text)}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def parse_requirements(raw):
    """Pull the first {...} block out of the model text and parse it; return None if it is not valid JSON."""
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return {"basic": list(data.get("basic", [])), "preferred": list(data.get("preferred", []))}


def load_reviewed(path):
    """Load the hand-reviewed qualifications file; stop with a clear error if it does not exist.

    Format: {job_id: {"basic": [str, ...], "preferred": [str, ...]}, ...}
    """
    path = Path(path)
    if not path.exists():
        raise SystemExit(
            f"{path} does not exist. Run scripts/03_extract_qualifications.py, edit "
            f"qualifications_draft.json by hand, and save it as {path.name}. "
            f"The grader only reads the reviewed file.")
    with open(path) as f:
        return json.load(f)


def qualification_rows(reviewed):
    """Flatten the reviewed file into rows: job_id, qualification_id, qualification_type, qualification."""
    rows = []
    for job_id, groups in reviewed.items():
        for qtype in ("basic", "preferred"):
            for i, text in enumerate(groups.get(qtype, [])):
                rows.append({"job_id": job_id, "qualification_id": f"{qtype[0]}{i + 1}",
                             "qualification_type": qtype, "qualification": text})
    return rows
