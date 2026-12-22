"""Model-agnostic evaluation of saved predictions.

A method saves its predictions on a split with ``save_predictions`` (format: see ``aec2graph.pipeline``), then
evaluates them with the shared code::

    aec2graph-evaluate --predictions results/<method>/<run>/predictions.npz --split test \\
        --out results/<method>/<run> --save-graphs

Results are written to ``<out>/metrics.json``, the predicted graphs (``--save-graphs``) to
``<out>/graphs/<image>.graphml`` in pixels of the original images. ``--exclude-classes`` adds the level
``plans_excl``, computed without these classes (e.g. ``UnknownItem``).
"""
import argparse
import json
import os

import numpy as np

from .graphset import GraphSet
from .pipeline import LEVELS, evaluate_predictions, format_table, write_graphs, write_overlays

PRED_FIELDS = ('boxes', 'labels', 'scores', 'edges', 'edge_scores')


def save_predictions(path, preds, dataset):
    """``{dataset index: prediction}`` -> ``.npz`` keyed by image name, independent of the dataset ordering."""
    arrays = {'__images__': np.array([dataset.samples[i]['image'] for i in preds])}
    for k, pred in enumerate(preds.values()):
        for field in PRED_FIELDS:
            arrays[f'{k}.{field}'] = np.asarray(pred[field])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_predictions(path, dataset):
    """``.npz`` written by ``save_predictions`` -> ``{dataset index: prediction}`` for the samples of ``dataset``."""
    image_to_idx = {s['image']: i for i, s in enumerate(dataset.samples)}
    preds = {}
    with np.load(path) as data:
        for k, image in enumerate(data['__images__'].tolist()):
            if image in image_to_idx:
                preds[image_to_idx[image]] = {field: data[f'{k}.{field}'] for field in PRED_FIELDS}
    return preds


def run_evaluation(preds, dataset, iou_thr, out=None, save_graphs=False, settings=None, exclude_classes=(),
                   save_overlays=False):
    """Evaluate ``{dataset index: prediction}``, print the tables and (if ``out``) write ``metrics.json``, the
    GraphML files (``save_graphs``) and the overlays of the predicted graphs on the images (``save_overlays``).
    ``settings`` are added to the ``settings`` entry of ``metrics.json``."""
    exclude_classes = tuple(exclude_classes or ())
    results = evaluate_predictions(preds, dataset, iou_thr, exclude_classes=exclude_classes)
    for level in LEVELS:
        if level in results:
            title = 'All classes' if level == LEVELS[0] else f'Without {", ".join(exclude_classes)}'
            print(format_table(f'\n{title}', results[level]))
    results['settings'] = {'split': dataset.meta.get('split'), 'iou_thresh': iou_thr,
                           'node_classes': dataset.meta['node_classes'], 'exclude_classes': list(exclude_classes),
                           **(settings or {})}
    if out:
        os.makedirs(out, exist_ok=True)
        if save_graphs:
            write_graphs(preds, dataset, out)
        if save_overlays:
            write_overlays(preds, dataset, out)
        with open(os.path.join(out, 'metrics.json'), 'w') as f:
            json.dump(results, f, indent=2)
        print(f'\nMetrics written to {os.path.join(out, "metrics.json")}')
    return results


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--predictions', required=True, help='.npz written by save_predictions')
    p.add_argument('--data-root', default='./data/aec_graphs')
    p.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    p.add_argument('--sources', nargs='*', default=None, help='evaluate only these sources (e.g. 2000 6000)')
    p.add_argument('--iou-thresh', type=float, default=0.5)
    p.add_argument('--exclude-classes', nargs='*', default=[], help='node classes ignored by the plans_excl level')
    p.add_argument('--out', default=None, help='output directory for metrics.json and graphs')
    p.add_argument('--save-graphs', action='store_true')
    p.add_argument('--no-overlays', action='store_true',
                   help='do not write <out>/overlays/<image>.png (predicted graph drawn on every image)')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    dataset = GraphSet(args.data_root, args.split, sources=args.sources)
    preds = load_predictions(args.predictions, dataset)
    print(f'{args.split}: {len(preds)}/{len(dataset)} plans with predictions')
    run_evaluation(preds, dataset, args.iou_thresh, out=args.out, save_graphs=args.save_graphs,
                   exclude_classes=args.exclude_classes, save_overlays=not args.no_overlays)


if __name__ == '__main__':
    main()
