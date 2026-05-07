from __future__ import annotations
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset

class TensorPairDataset(Dataset):
    def __init__(self, x, y, num_tokens):
        assert x.shape == y.shape
        assert x.dtype == torch.long and y.dtype == torch.long
        if x.numel() > 0:
            assert x.min().item() >= 0 and x.max().item() < num_tokens
            assert y.min().item() >= 0 and y.max().item() < num_tokens
        self.x, self.y = x, y
    def __len__(self): return self.x.shape[0]
    def __getitem__(self, idx): return self.x[idx], self.y[idx]

def _load_pt_json(data_dir: Path, split: str):
    pt = data_dir / f"{split}.pt"
    if pt.exists():
        obj = torch.load(pt, map_location='cpu')
        if isinstance(obj, dict):
            for xi, yi in [("inputs", "labels"), ("x", "y")]:
                if xi in obj and yi in obj:
                    return obj[xi].long(), obj[yi].long()
        if isinstance(obj, (tuple, list)) and len(obj) == 2:
            return obj[0].long(), obj[1].long()
    js = data_dir / f"{split}.jsonl"
    if js.exists():
        xs, ys = [], []
        for line in js.read_text().splitlines():
            row = json.loads(line)
            xs.append(row['inputs'])
            ys.append(row['labels'])
        return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)
    raise FileNotFoundError(f"Could not find {split}.pt or {split}.jsonl in {data_dir}")

def build_dataset(dataset_name: str, data_dir: str, num_tokens: int, smoke_test=False, limit_train_examples=None, limit_eval_examples=None):
    name = dataset_name.lower()
    if smoke_test:
        x = torch.randint(0, num_tokens, (16, 81), dtype=torch.long)
        y = torch.randint(0, num_tokens, (16, 81), dtype=torch.long)
        return TensorPairDataset(x[:12], y[:12], num_tokens), TensorPairDataset(x[12:], y[12:], num_tokens), 81

    if name in {"maze-hard", "arc-agi-1", "arc-agi-2"}:
        raise NotImplementedError(f"{name} loader scaffold exists but full official builder/format integration is pending")

    if name != "sudoku-extreme":
        raise ValueError(f"Unknown dataset: {dataset_name}")

    dd = Path(data_dir)
    train_x, train_y = _load_pt_json(dd, 'train')
    eval_x, eval_y = _load_pt_json(dd, 'valid') if (dd / 'valid.pt').exists() or (dd / 'valid.jsonl').exists() else _load_pt_json(dd, 'test')

    if limit_train_examples:
        train_x, train_y = train_x[:limit_train_examples], train_y[:limit_train_examples]
    if limit_eval_examples:
        eval_x, eval_y = eval_x[:limit_eval_examples], eval_y[:limit_eval_examples]

    seq_len = train_x.shape[1]
    return TensorPairDataset(train_x, train_y, num_tokens), TensorPairDataset(eval_x, eval_y, num_tokens), seq_len
