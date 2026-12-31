"""Strict class-aware graph evaluation for ModPipe."""

from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from aec2graph.constants import EDGE_CLASSES, NODE_LABELS
from aec2graph.graphml import read_graphml
from aec2graph.metrics import box_iou
from aec2graph.preprocess import load_rgb
from methods.modpipe.yolo import IOU


def load_target(graph_path, size):
    boxes, names, edges = read_graphml(graph_path)
    if not np.isfinite(boxes).all():
        raise ValueError(f'{graph_path}: nonfinite ground truth box')
    boxes = np.clip(boxes, 0, [*size, *size])
    if np.any(boxes[:, 2:] <= boxes[:, :2]):
        raise ValueError(f'{graph_path}: degenerate ground truth box')
    return {'boxes': boxes, 'labels': np.array([NODE_LABELS.index(c) + 1 for c in names], dtype=int),
            'scores': np.ones(len(names)), 'edges': edges, 'edge_scores': np.ones(len(edges))}


def map_nodes(pred, gt):
    iou, _ = box_iou(pred['boxes'], gt['boxes'])
    eligible = (iou >= IOU) & (pred['labels'][:, None] == gt['labels'])
    # Give a valid match priority over any possible gain in summed IoU.
    score = np.where(eligible, min(iou.shape) + 1 + iou, 0)
    rows, cols = linear_sum_assignment(score, maximize=True)
    return {int(i): int(j) for i, j in zip(rows, cols) if eligible[i, j]}


def edge_counts(pred, gt, identity=False, *, node_class=None):
    mapping = dict(enumerate(range(len(gt['labels'])))) if identity else map_nodes(pred, gt)
    expected = {(int(a), int(b), int(k)) for a, b, k in gt['edges']
                if node_class is None or node_class in (gt['labels'][a], gt['labels'][b])}
    hits = set()
    counts = {k: Counter({'annotated': 0, 'predicted': 0, 'true_positive': 0, 'missing_endpoints': 0})
              for k in EDGE_CLASSES}
    for a, b, k in pred['edges']:
        if node_class is not None and node_class not in (pred['labels'][a], pred['labels'][b]):
            continue
        counts[EDGE_CLASSES[k - 1]]['predicted'] += 1
        if a in mapping and b in mapping:
            pair = (*sorted((mapping[a], mapping[b])), int(k))
            if pair in expected and pair not in hits:
                hits.add(pair)
                counts[EDGE_CLASSES[k - 1]]['true_positive'] += 1
    available = set(mapping.values())
    for a, b, k in expected:
        counts[EDGE_CLASSES[k - 1]]['annotated'] += 1
        counts[EDGE_CLASSES[k - 1]]['missing_endpoints'] += int(a not in available or b not in available)
    return counts


def summarize(per_image):
    totals = {k: dict(sum((Counter(plan[k]) for plan in per_image.values()), Counter())) for k in EDGE_CLASSES}
    for row in totals.values():
        tp, n, p = (row.get(k, 0) for k in ('true_positive', 'annotated', 'predicted'))
        row.update(annotated=n, predicted=p, true_positive=tp, missing_endpoints=row.get('missing_endpoints', 0),
                   precision=tp / p if p else 0, recall=tp / n if n else 0,
                   f1=2 * tp / (p + n) if p + n else 0)
    return totals


def plan_data(samples, args):
    plans = {}
    for sample in samples:
        name, original = sample['image'], sample['original']
        path = args.images / original
        with load_rgb(path) as image:
            size = image.size
        plans[name] = (path, size, load_target(args.graphs / Path(name).with_suffix('.graphml'), size))
    if len(plans) != len(samples):
        raise ValueError('Duplicate exported plan name')
    return plans
