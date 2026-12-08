# load_data.py -- shared helpers: read config, seed RNGs, load the Djinni
# candidate and job datasets from Hugging Face as pandas DataFrames.

import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None):
    """Read config.yaml (default: project root) and return it as a dict."""
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def project_path(rel):
    """Turn a path from config.yaml (relative to the project root) into an absolute Path."""
    return PROJECT_ROOT / rel


def set_seed(seed):
    """Seed Python's and NumPy's random number generators with the config seed."""
    random.seed(seed)
    np.random.seed(seed)


def load_hf_table(name, split="train"):
    """Download one Hugging Face dataset split and return it as a pandas DataFrame."""
    return load_dataset(name, split=split).to_pandas()


def load_candidates(cfg):
    """Load the English candidate-profiles table named in the config."""
    return load_hf_table(cfg["datasets"]["candidates"], cfg["datasets"]["split"])


def load_jobs(cfg):
    """Load the English job-descriptions table named in the config."""
    return load_hf_table(cfg["datasets"]["jobs"], cfg["datasets"]["split"])
