#!/usr/bin/env python
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tiny_recursive_model import TinyRecursiveModel, MLPMixer1D, TropicalTransformer1D, Transformer1D
from tiny_recursive_model.datasets import build_dataset


def make_network(args, seq_len):
    if args.network == 'mlp_mixer':
        return MLPMixer1D(dim=args.dim, depth=args.depth, seq_len=seq_len, dropout=args.dropout)
    if args.network == 'attention':
        return Transformer1D(dim=args.dim, depth=args.depth, heads=args.heads, dropout=args.dropout)
    if args.network == 'tropical_attention':
        return TropicalTransformer1D(dim=args.dim, seq_len=seq_len, depth=args.depth, heads=args.heads, dropout=args.dropout, q_dropout=args.q_dropout, k_dropout=args.k_dropout, v_dropout=args.v_dropout, tropical_norm=args.tropical_norm)
    raise ValueError(args.network)

def eval_model(model, ds, device, batch_size):
    dl=DataLoader(ds,batch_size=batch_size)
    model.eval(); tok_correct=tok_total=seq_correct=seq_total=0
    with torch.no_grad():
        for x,y in dl:
            x,y=x.to(device),y.to(device)
            p,_=model.predict(x, halt_prob_thres=0.5, max_deep_refinement_steps=4)
            tok_correct += (p==y).sum().item(); tok_total += y.numel()
            seq_correct += (p==y).all(dim=1).sum().item(); seq_total += y.shape[0]
    return {"token_accuracy": tok_correct/max(1,tok_total), "exact_sequence_accuracy": seq_correct/max(1,seq_total)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset', default='sudoku-extreme', choices=['sudoku-extreme','maze-hard','arc-agi-1','arc-agi-2'])
    ap.add_argument('--data-dir', default='data/sudoku-extreme-1k-aug-1000')
    ap.add_argument('--network', default='tropical_attention', choices=['mlp_mixer','attention','tropical_attention'])
    ap.add_argument('--dim', type=int, default=512); ap.add_argument('--depth', type=int, default=2)
    ap.add_argument('--seq-len', type=int, default=None); ap.add_argument('--num-tokens', type=int, default=10)
    ap.add_argument('--batch-size', type=int, default=16); ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--num-refinement-blocks', type=int, default=3); ap.add_argument('--num-latent-refinements', type=int, default=6)
    ap.add_argument('--halt-prob-thres', type=float, default=0.5); ap.add_argument('--max-recurrent-steps', type=int, default=4)
    ap.add_argument('--q-dropout', type=float, default=0.0); ap.add_argument('--k-dropout', type=float, default=0.0); ap.add_argument('--v-dropout', type=float, default=0.0)
    ap.add_argument('--dropout', type=float, default=0.0); ap.add_argument('--heads', type=int, default=8); ap.add_argument('--tropical-norm', default='none', choices=['none','max'])
    ap.add_argument('--device', default='cpu'); ap.add_argument('--save-dir', default='outputs/trm')
    ap.add_argument('--eval-only', action='store_true'); ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--limit-train-examples', type=int, default=None); ap.add_argument('--limit-eval-examples', type=int, default=None); ap.add_argument('--smoke-test', action='store_true')
    args=ap.parse_args()

    train_ds, eval_ds, inferred_seq = build_dataset(args.dataset, args.data_dir, args.num_tokens, smoke_test=args.smoke_test, limit_train_examples=args.limit_train_examples, limit_eval_examples=args.limit_eval_examples)
    seq_len = args.seq_len or inferred_seq
    device=torch.device(args.device)
    net=make_network(args, seq_len)
    model=TinyRecursiveModel(dim=args.dim, num_tokens=args.num_tokens, network=net, num_refinement_blocks=args.num_refinement_blocks, num_latent_refinements=args.num_latent_refinements).to(device)
    if args.checkpoint: model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    save_dir=Path(args.save_dir); save_dir.mkdir(parents=True, exist_ok=True)
    if not args.eval_only:
        opt=torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        dl=DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        model.train()
        for _ in range(args.epochs):
            for x,y in dl:
                x,y=x.to(device),y.to(device)
                outputs, latents = model.get_initial()
                loss_total = 0.
                for _ in range(args.max_recurrent_steps):
                    loss, _, outputs, latents, _, halt = model(x, outputs, latents, labels=y)
                    loss.backward(); loss_total += float(loss.item())
                    mask = halt >= args.halt_prob_thres
                    if mask.any():
                        x,y,outputs,latents = x[~mask],y[~mask],outputs[~mask],latents[~mask]
                        if x.numel()==0: break
                opt.step(); opt.zero_grad(set_to_none=True)
        torch.save(model.state_dict(), save_dir / 'last.pt')

    metrics=eval_model(model, eval_ds, device, args.batch_size)
    with (save_dir/'metrics.json').open('w') as f: json.dump(metrics, f, indent=2)
    print(json.dumps({"network":args.network,"dataset":args.dataset,**metrics}, indent=2))

if __name__ == '__main__':
    main()
