#!/usr/bin/env bash
set -euo pipefail
TARGET=${1:-sudoku-extreme}
FORCE=${FORCE:-0}
case "$TARGET" in
  sudoku-extreme)
    OUT=${OUT_DIR:-data/sudoku-extreme-1k-aug-1000}
    if [[ -d "$OUT" && "$FORCE" != "1" ]]; then echo "Dataset exists at $OUT (skip). Set FORCE=1 to rebuild."; exit 0; fi
    python dataset/build_sudoku_dataset.py --output-dir "$OUT" --subsample-size 1000 --num-aug 1000
    ;;
  maze-hard)
    echo "Maze-Hard preparation is not yet ported in this repository. Use SamsungSAILMontreal/TinyRecursiveModels dataset builder and place train/valid/test files under data/maze-hard."; exit 2 ;;
  arc-agi-1|arc-agi-2)
    echo "ARC builder is not yet ported. Download ARC data and convert to train.pt + valid.pt dictionaries containing inputs and labels token tensors."; exit 2 ;;
  *) echo "Usage: $0 {sudoku-extreme|maze-hard|arc-agi-1|arc-agi-2}"; exit 1 ;;
esac
