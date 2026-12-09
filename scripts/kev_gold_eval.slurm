#!/bin/bash
# Kev on Sun et al.'s 150 hand-labelled comments, as a batch job (same steps as notebooks/05_kev_validation.ipynb).
#
# 1. Once, on a login node (needs internet; ~15 GB for Kev-4B, so use project/scratch space, not a small $HOME):
#      export KEV_WORK=/path/with/space/kev_work
#      python3 notebooks/kev_setup.py all --work-dir "$KEV_WORK" --model jaredpalmer/kev-4b@v1.0
# 2. From the repo root:
#      sbatch --export=ALL,KEV_WORK="$KEV_WORK" scripts/kev_gold_eval.slurm
#    Kev-9B instead: add KEV_MODEL=jaredpalmer/kev-9b@v1.0 to --export (and run step 1 with that --model too).
#    If compute nodes have no internet, also add KEV_OFFLINE=1.
#
# Partition and GPU names differ between clusters: `sinfo -o "%P %G"` lists them. To ask for the A5000 specifically,
# change --gres below to its name there (e.g. --gres=gpu:a5000:1) and add --partition if GPUs have their own.
#SBATCH --job-name=kev-gold150
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=kev-gold150-%j.out

set -euo pipefail
: "${KEV_WORK:?set KEV_WORK to the folder you used with kev_setup.py}"
MODEL="${KEV_MODEL:-jaredpalmer/kev-4b@v1.0}"
cd "${SLURM_SUBMIT_DIR:-.}"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
# kev-env's Python has pandas and requests (Kev depends on them), so the judge runs in it too.
"$KEV_WORK/kev-env/bin/python" notebooks/kev_judge.py gold-eval \
    --work-dir "$KEV_WORK" --model "$MODEL" --start-server ${KEV_OFFLINE:+--offline}
