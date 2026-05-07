
<img width="300" alt="trm-fig1" src="https://github.com/user-attachments/assets/950db79e-5f9c-4fec-a4e4-7b9355b39ce8" />

## Tiny Recursive Model (TRM)

Implementation of [Tiny Recursive Model](https://arxiv.org/abs/2510.04871) (TRM), improvement to [HRM](https://github.com/lucidrains/hrm) from Sapient AI, by [Alexia Jolicoeur-Martineau](https://ajolicoeur.wordpress.com/about/)

Official repository is [here](https://github.com/SamsungSAILMontreal/TinyRecursiveModels)

[Interview with Alexia!](https://www.youtube.com/watch?v=P9zzUM0PrBM)

[Paper review by bycloud](https://www.youtube.com/watch?v=ZgwHaI2C-9s)

[URM](https://arxiv.org/abs/2512.14693)

<img width="300" alt="trm-fig3" src="https://github.com/user-attachments/assets/bfe3dd2a-e859-492a-84d5-faf37339f534" />

## Install

```bash
$ pip install tiny-recursive-model
```

## Usage

```python
import torch
from tiny_recursive_model import TinyRecursiveModel, MLPMixer1D, Trainer

trm = TinyRecursiveModel(
    dim = 16,
    num_tokens = 256,
    network = MLPMixer1D(
        dim = 16,
        depth = 2,
        seq_len = 256
    ),
)

# mock dataset

from torch.utils.data import Dataset
class MockDataset(Dataset):
    def __len__(self):
        return 16

    def __getitem__(self, idx):
        inp = torch.randint(0, 256, (256,))
        out = torch.randint(0, 256, (256,))
        return inp, out

mock_dataset = MockDataset()

# trainer

trainer = Trainer(
    trm,
    mock_dataset,
    epochs = 1,
    batch_size = 16,
    cpu = True
)

trainer()

# inference

pred_answer, exit_indices = trm.predict(
    torch.randint(0, 256, (1, 256)),
    max_deep_refinement_steps = 12,
    halt_prob_thres = 0.1
)

# save to collection of specialized networks for tool call

torch.save(trm.state_dict(), 'saved-trm.pt')

```

## Citations

```bibtex
@misc{jolicoeurmartineau2025morerecursivereasoningtiny,
    title   = {Less is More: Recursive Reasoning with Tiny Networks}, 
    author  = {Alexia Jolicoeur-Martineau},
    year    = {2025},
    eprint  = {2510.04871},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2510.04871}, 
}
```

## Tropical Attention TRM Experiment Harness

Added:
- `TropicalAttention1D` and `TropicalTransformer1D` for TRM refinement network swaps.
- Native `Transformer1D` baseline (`network=attention`) for self-contained comparison.
- Dataset adapters and benchmark harness targeting official TRM benchmark families: Sudoku-Extreme, Maze-Hard, ARC-AGI-1, ARC-AGI-2 (Sudoku fully wired first).
- Experiment CLI and Slurm-friendly shell wrapper.

Why these datasets: the official TRM benchmarks reported in the paper/repo focus on Sudoku-Extreme, Maze-Hard, ARC-AGI-1, and ARC-AGI-2, so this harness is aligned for apples-to-apples comparison.

### Prepare benchmark-style data

```bash
bash scripts/prepare_trm_datasets.sh sudoku-extreme
```

### Quick CPU smoke run

```bash
python scripts/run_trm_tropical_experiment.py \
  --smoke-test \
  --network tropical_attention \
  --device cpu \
  --epochs 1 \
  --batch-size 2 \
  --dim 32 \
  --depth 1
```

### Train tropical TRM on Sudoku-Extreme

```bash
NETWORK=tropical_attention \
DATASET=sudoku-extreme \
DATA_DIR=data/sudoku-extreme-1k-aug-1000 \
DIM=512 \
DEPTH=2 \
BATCH_SIZE=16 \
EPOCHS=1000 \
Q_DROPOUT=0.05 \
K_DROPOUT=0.05 \
V_DROPOUT=0.05 \
SAVE_DIR=outputs/trm_tropical_sudoku \
bash scripts/run_tropical_trm.sh
```

### Baseline comparison

```bash
NETWORK=mlp_mixer bash scripts/run_tropical_trm.sh
NETWORK=attention bash scripts/run_tropical_trm.sh
```

### Research comparison setup

Use the same recursion settings (`num_refinement_blocks`, `num_latent_refinements`, halting threshold), same `dim/depth/seq_len/num_tokens`, and same train/eval split; then compare `mlp_mixer`, `attention`, and `tropical_attention` outputs via `metrics.json` (token and exact-sequence accuracy) plus checkpoints under `save-dir`.
