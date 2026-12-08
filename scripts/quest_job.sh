#!/bin/bash
# quest_job.sh -- Slurm batch script for the GPU stages on Northwestern's Quest
# cluster (allocation b1229). First argument picks the stage; the rest are
# passed to that Python script:
#   sbatch scripts/quest_job.sh extract                                   # Stage 4
#   sbatch scripts/quest_job.sh grade --limit 5 --model google/gemma-2-2b-it   # pilot
#   sbatch scripts/quest_job.sh grade                                     # full run

#SBATCH --account=b1229
#SBATCH --partition=b1229                # lab priority node qgpu0601: 7x NVIDIA L4 (24 GB), no time limit
#SBATCH --gres=gpu:l4:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --job-name=resume-grader
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

module purge
module load mamba                         # provides the base python the venv was built from
source ~/envs/resume-grader/bin/activate  # created once: see README "Running on Quest"

# Keep model downloads (~35 GB for all models) out of the small home directory.
export HF_HOME=/projects/b1229/$USER/hf_cache
mkdir -p "$HF_HOME"
# HF_TOKEN must be set (Gemma 2 is gated), e.g. in ~/.bashrc.
: "${HF_TOKEN:?HF_TOKEN is not set}"

nvidia-smi
stage="${1:?usage: sbatch scripts/quest_job.sh extract|grade [args...]}"
shift
case "$stage" in
  extract) python scripts/03_extract_qualifications.py "$@" ;;
  grade)   python scripts/04_run_grader.py "$@" ;;
  *)       echo "unknown stage: $stage (use extract or grade)"; exit 1 ;;
esac
