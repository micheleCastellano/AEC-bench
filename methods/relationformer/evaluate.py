"""Evaluation of a checkpoint on a split of the preprocessed dataset.

Run from the repository root (``DATA.ROOT`` and the checkpoint paths are relative to it)::

    python -m methods.relationformer.evaluate --checkpoint trained_weights/relationformer/runs/run1/best.pt \
        --split test --out results/relationformer/run1 --save-graphs

The configuration stored in the checkpoint is used unless ``--config`` is given. Results are printed overall
and per source and written to ``<out>/metrics.json``; ``--save-graphs`` also writes the predicted graphs as
GraphML files in pixels of the original images. The metrics are computed by the shared ``aec2graph.evaluate``
code; the predictions are saved to ``<out>/predictions.npz`` so that they can be re-evaluated with
``aec2graph-evaluate``.
"""
import argparse
import os

import torch
from torch.utils.data import DataLoader

from aec2graph.dataset import AECGraphDataset, collate
from aec2graph.evaluate import run_evaluation, save_predictions

from .engine import load_trained_model, predict


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--config', default=None, help='override the configuration stored in the checkpoint')
    p.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    p.add_argument('--data-root', default=None)
    p.add_argument('--sources', nargs='*', default=None, help='evaluate only these sources')
    p.add_argument('--exclude-classes', nargs='*', default=[], help='node classes ignored by the plans_excl level')
    p.add_argument('-b', '--batch-size', type=int, default=2)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', default=None, help='output directory for metrics.json and graphs')
    p.add_argument('--save-graphs', action='store_true')
    p.add_argument('--no-overlays', action='store_true',
                   help='do not write <out>/overlays/<image>.png (predicted graph drawn on every image)')
    p.add_argument('--device', default='cuda')
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model, config = load_trained_model(args.checkpoint, device, args.config)
    if args.data_root:
        config.DATA.ROOT = args.data_root

    dataset = AECGraphDataset(config.DATA.ROOT, args.split, sources=args.sources)
    if dataset.meta['node_classes'] != config.DATA.NODE_CLASSES:
        raise SystemExit(f'the classes of {config.DATA.ROOT} differ from the classes of the checkpoint')
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate,
                        pin_memory=device.type == 'cuda')
    print(f'{args.split}: {len(dataset)} plans')

    preds, _ = predict(model, loader, config, device)
    preds = {i: pred for i, (pred, _) in preds.items()}
    if args.out:
        save_predictions(os.path.join(args.out, 'predictions.npz'), preds, dataset)
    run_evaluation(preds, dataset, config.EVAL.IOU_THRESH, out=args.out, save_graphs=args.save_graphs,
                   settings={'checkpoint': args.checkpoint}, exclude_classes=args.exclude_classes,
                   save_overlays=not args.no_overlays)


if __name__ == '__main__':
    main()
