#!/usr/bin/env bash
set -euo pipefail
DATASET=${DATASET:-sudoku-extreme}
DATA_DIR=${DATA_DIR:-data/sudoku-extreme-1k-aug-1000}
NETWORK=${NETWORK:-tropical_attention}
DIM=${DIM:-512}
DEPTH=${DEPTH:-2}
BATCH_SIZE=${BATCH_SIZE:-16}
EPOCHS=${EPOCHS:-1}
LR=${LR:-1e-4}
Q_DROPOUT=${Q_DROPOUT:-0.05}
K_DROPOUT=${K_DROPOUT:-0.05}
V_DROPOUT=${V_DROPOUT:-0.05}
SAVE_DIR=${SAVE_DIR:-outputs/trm_tropical_sudoku}
DEVICE=${DEVICE:-cpu}
python scripts/run_trm_tropical_experiment.py \
  --dataset "$DATASET" --data-dir "$DATA_DIR" --network "$NETWORK" \
  --dim "$DIM" --depth "$DEPTH" --batch-size "$BATCH_SIZE" --epochs "$EPOCHS" \
  --lr "$LR" --q-dropout "$Q_DROPOUT" --k-dropout "$K_DROPOUT" --v-dropout "$V_DROPOUT" \
  --save-dir "$SAVE_DIR" --device "$DEVICE" "$@"
