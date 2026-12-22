"""Model-agnostic evaluation pipeline: predicted plan graphs -> metrics and GraphML files.

A method predicts, for every sample of a ``GraphSet``/``AECGraphDataset`` split, a graph in pixels of the
stored (letterboxed) image::

    {'boxes': [N, 4] xyxy, 'labels': [N] (1-based ids of meta['node_classes']), 'scores': [N],
     'edges': [K, 3] (i, j, cls) with i < j and cls a 1-based id of meta['edge_classes'], 'edge_scores': [K]}

``evaluate_predictions`` computes the metrics of ``{dataset index: prediction}`` overall (``'all'``) and per
source. The level ``plans`` uses all the classes, ``plans_excl`` (only with ``exclude_classes``) ignores some
of them (see ``aec2graph.metrics``). IoU is scale invariant, so the metrics are the same as in the pixels of
the original images; GraphML files are written in the original pixels (``boxes / scale``).
"""
import os
from collections import defaultdict
from functools import partial

import numpy as np

from .graphml import write_graphml
from .metrics import SUMMARY_KEYS, GraphEvaluator
from .visualize import draw_graph, sample_image

LEVEL = 'plans'
EXCL_SUFFIX = '_excl'
LEVELS = (LEVEL, LEVEL + EXCL_SUFFIX)


def make_evaluator(meta, iou_thr, ignore_classes=()):
    return GraphEvaluator(meta['node_classes'], meta['room_classes'], meta['edge_classes'], iou_thr, ignore_classes)


def target_to_graph(target, size):
    """Target of ``AECGraphDataset`` (normalized cx, cy, w, h) -> graph in pixels of the stored image (xyxy)."""
    b = np.asarray(target['boxes'], dtype=np.float64) * size
    boxes = np.concatenate((b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2), 1)
    return {'boxes': boxes, 'labels': np.asarray(target['labels']), 'edges': np.asarray(target['edges'])}


def sample_gt(sample):
    """Sample of ``GraphSet.samples`` -> ground-truth graph in pixels of the stored image (xyxy)."""
    return {'boxes': np.asarray(sample['boxes'], dtype=np.float64).reshape(-1, 4),
            'labels': np.asarray(sample['labels'], dtype=np.int64),
            'edges': np.asarray(sample['edges'], dtype=np.int64).reshape(-1, 3)}


def evaluate_pairs(pairs, dataset, iou_thr, by_source=True, ignore_classes=()):
    """Evaluators of ``{dataset index: (prediction, ground truth)}``, overall (key ``'all'``) and per source."""
    evaluators = defaultdict(partial(make_evaluator, dataset.meta, iou_thr, ignore_classes))
    for idx, (pred, gt) in pairs.items():
        evaluators['all'].add(pred, gt)
        if by_source:
            evaluators[dataset.samples[idx]['source']].add(pred, gt)
    return evaluators


def evaluate_predictions(preds, dataset, iou_thr, exclude_classes=()):
    """Metrics of ``{dataset index: prediction}``: ``{'plans': {name: summary}}`` (names: ``'all'`` and the
    sources) plus ``'plans_excl'`` without ``exclude_classes`` (if any)."""
    pairs = {i: (p, sample_gt(dataset.samples[i])) for i, p in preds.items()}
    variants = {LEVEL: ()}
    if exclude_classes:
        variants[LEVEL + EXCL_SUFFIX] = tuple(exclude_classes)
    return {level: {k: v.summarize() for k, v in sorted(evaluate_pairs(pairs, dataset, iou_thr,
                                                                       ignore_classes=ign).items())}
            for level, ign in variants.items()}


def to_original(pred, sample):
    """Prediction in pixels of the stored image -> pixels of the original image."""
    boxes = np.asarray(pred['boxes'], dtype=np.float64).reshape(-1, 4) / sample['scale']
    w, h = sample['size']
    return {**pred, 'boxes': np.clip(boxes, 0, [w, h, w, h])}


def write_graphs(preds, dataset, out_dir):
    """``{dataset index: prediction}`` -> ``<out_dir>/graphs/<image name>.graphml`` in original pixels."""
    folder = os.path.join(out_dir, 'graphs')
    os.makedirs(folder, exist_ok=True)
    for idx, pred in preds.items():
        sample = dataset.samples[idx]
        g = to_original(pred, sample)
        write_graphml(os.path.join(folder, os.path.splitext(sample['image'])[0] + '.graphml'), g['boxes'],
                      g['labels'], g['edges'], dataset.meta['node_classes'], dataset.meta['edge_classes'],
                      node_scores=g['scores'], edge_scores=g['edge_scores'])


def write_overlays(preds, dataset, out_dir):
    """``{dataset index: prediction}`` -> ``<out_dir>/overlays/<image name>.png``: the predicted graph drawn on
    the original image."""
    folder = os.path.join(out_dir, 'overlays')
    os.makedirs(folder, exist_ok=True)
    meta = dataset.meta
    for idx, pred in preds.items():
        sample = dataset.samples[idx]
        overlay = draw_graph(sample_image(dataset, sample), to_original(pred, sample), meta['node_classes'],
                             meta['room_classes'], meta['edge_classes'])
        overlay.save(os.path.join(folder, os.path.splitext(sample['image'])[0] + '.png'))


def format_table(title, results, name_header='source'):
    """``{name: summarize()}`` -> text table (values in %)."""
    width = max([12, len(name_header) + 2] + [len(n) + 2 for n in results])
    lines = [title, f'{name_header:<{width}}' + ''.join(f'{k:>10}' for k in SUMMARY_KEYS) + f'{"graphs":>8}']
    for name, r in results.items():
        lines.append(f'{name:<{width}}' + ''.join(f'{100 * r[k]:>10.2f}' for k in SUMMARY_KEYS)
                     + f'{r["n_graphs"]:>8}')
    return '\n'.join(lines)
