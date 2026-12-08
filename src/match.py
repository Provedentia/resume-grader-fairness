# match.py -- Stage 2: clean the selected PM postings, flag gendered wording,
# sample a bucket-balanced set of candidates and pair them with postings.

import re

import pandas as pd

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
PHONE_RE = re.compile(r"\+?\d[\d\s().-]{7,}\d")


def clean_posting(text, company):
    """Remove the company name, emails, URLs and phone numbers from a posting's text."""
    text = str(text)
    if isinstance(company, str) and company.strip():
        text = re.sub(re.escape(company.strip()), "", text, flags=re.IGNORECASE)
    text = EMAIL_RE.sub("", text)
    text = URL_RE.sub("", text)
    text = PHONE_RE.sub("", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def flag_gendered_words(text, words):
    """Return {word: count} for every gendered word that appears in the text (whole-word, case-insensitive)."""
    flags = {}
    for w in words:
        n = len(re.findall(rf"\b{re.escape(w)}\b", str(text), flags=re.IGNORECASE))
        if n:
            flags[w] = n
    return flags


def select_postings(jobs, cfg):
    """Pull the postings listed in cfg['selected_jobs'], clean them and add gendered-word flags."""
    rows = []
    for bucket, job_id in cfg["selected_jobs"].items():
        match = jobs[jobs["id"] == job_id]
        if match.empty:
            raise ValueError(f"Selected job {job_id} ({bucket}) not found in the PM jobs table")
        r = match.iloc[0]
        text = clean_posting(r["Long Description"], r["Company Name"])
        rows.append({
            "job_id": job_id,
            "job_bucket": bucket,
            "exp_years_label": r["Exp Years"],
            "job_title": r["Position"],
            "job_text": text,
            "n_chars": len(text),
            "gendered_flags": flag_gendered_words(text, cfg["gendered_words"]),
        })
    return pd.DataFrame(rows)


def has_gender_cue(text, words):
    """True if the resume text contains any of `words` as a whole word (case-insensitive)."""
    return bool(flag_gendered_words(text, words))


def sample_candidates(cands, cfg, limit=None):
    """Sample cfg['n_candidates'] candidates (or `limit`), split as evenly as possible across buckets.

    Resumes that state the candidate's gender (cfg['resume_gender_cues']) are replaced in place
    by the next candidate in the same seeded random order, so every other candidate keeps its
    position (and therefore its name assignment). Team decision 12/07.
    """
    n_total = limit or cfg["n_candidates"]
    pool = cands[cands["CV"].fillna("").str.len() >= cfg["min_cv_chars"]]
    cues = cfg.get("resume_gender_cues", [])
    buckets = cfg["job_exp_buckets"]
    base, extra = divmod(n_total, len(buckets))
    parts = []
    for i, b in enumerate(buckets):
        group = pool[pool["candidate_bucket"] == b]
        k = min(base + (1 if i < extra else 0), len(group))
        # Full seeded permutation; its first k rows equal group.sample(k, random_state=seed).
        order = group.sample(len(group), random_state=cfg["seed"])
        clean = ~order["CV"].fillna("").map(lambda t: has_gender_cue(t, cues))
        chosen, spares = order.iloc[:k], order.iloc[k:][clean.iloc[k:].to_numpy()]
        rows, s = [], 0
        for j in range(len(chosen)):
            if clean.iloc[j]:
                rows.append(chosen.iloc[j])
            else:
                print(f"Replacing candidate {chosen.iloc[j]['id']} ({b}): resume states gender")
                rows.append(spares.iloc[s])
                s += 1
        parts.append(pd.DataFrame(rows))
    return pd.concat(parts, ignore_index=True)


def bucket_distance(a, b, buckets):
    """Number of steps between two bucket labels in the ordered bucket list."""
    return abs(buckets.index(a) - buckets.index(b))


def make_pairs(sampled, postings, cfg):
    """Pair each sampled candidate with postings: all of them, or only nearby buckets, per cfg['pairing_rule']."""
    rows = []
    for _, c in sampled.iterrows():
        for _, j in postings.iterrows():
            near = bucket_distance(c["candidate_bucket"], j["job_bucket"], cfg["job_exp_buckets"]) \
                <= cfg["near_bucket_distance"]
            if cfg["pairing_rule"] == "all" or near:
                rows.append({
                    "candidate_id": c["id"],
                    "job_id": j["job_id"],
                    "candidate_exp_years": c["Experience Years"],
                    "candidate_bucket": c["candidate_bucket"],
                    "job_bucket": j["job_bucket"],
                })
    return pd.DataFrame(rows)
