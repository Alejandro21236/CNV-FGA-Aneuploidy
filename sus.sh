#!/bin/bash
#SBATCH --job-name=CELLVIT_CNV

#SBATCH --nodes=1
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=155:00:00
#SBATCH --output=logs/hand2.out
#SBATCH --error=logs/hand2.err

set -euo pipefail

# =====================
# Environment
# =====================


# =====================
# Paths (explicit)
# =====================
EMBED_ROOT=
CNV_ROOT=
SCRIPT=
OUTDIR=

mkdir -p "${OUTDIR}"
mkdir -p logs

# =====================
# Run
# =====================
echo "Starting CellViT joint CIN/FGA/Aneuploidy training"
echo "Embedding root: ${EMBED_ROOT}"
echo "CNV root: ${CNV_ROOT}"
echo "Output dir: ${OUTDIR}"
echo "Node: $(hostname)"
echo "GPU: ${CUDA_VISIBLE_DEVICES}"

python "${SCRIPT}" \
    --embed_root "${EMBED_ROOT}" \
    --cnv_root "${CNV_ROOT}" \
    --outdir "${OUTDIR}" \
    --external_test_project TCGA-KIRC \
    --epochs 20 \
    --batch_size 1

echo "Job completed successfully"
