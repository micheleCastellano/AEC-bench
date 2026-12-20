"""Graph metrics (Section III-E of Stuermer et al., arXiv:2411.13929, adapted to rooms and items).

Node metrics are COCO-style APs at IoU ``iou_thr`` (101-point interpolation):

* ``node_mAP``: mean of the per-class APs over all the node classes with ground truth;
* ``room_mAP`` / ``item_mAP``: the same mean restricted to the room classes / item classes;
* ``node_AP``: AP of all the nodes with a single class (localization only, any predicted class);
* ``room_AP`` / ``item_AP``: class-agnostic AP of the rooms / items (predicted rooms vs annotated rooms).

``edge_mAP`` follows Algorithm A1 of the paper: GT and predicted nodes are matched with the Hungarian algorithm
on the GIoU of their boxes; every predicted edge is a TP when the matched GT nodes are connected by an edge of
the same class, otherwise a FP; GT edges without a predicted edge between the matched nodes are FN. The AP of
every edge class (``contains``, ``connected_to``) is the non-interpolated AP with the FN counted as positives
that are never retrieved; ``edge_mAP`` is their mean.

Predictions and ground truths are accumulated over the whole dataset before computing AP.

``ignore_classes`` are evaluated as COCO "ignore" regions: their AP is not computed, GT nodes of these classes
are neither positives nor misses, predictions of these classes are dropped and an unmatched prediction
overlapping an ignored GT node (IoU >= threshold) is not a FP. Edges with an endpoint that is (or is
Hungarian-matched to) an ignored node are dropped from both the predictions and the ground truth.
"""
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

SUMMARY_KEYS = ('room_mAP', 'item_mAP', 'node_mAP', 'room_AP', 'item_AP', 'node_AP', 'edge_mAP')


def box_iou(a, b):
    a, b = np.asarray(a, dtype=np.float64).reshape(-1, 4), np.asarray(b, dtype=np.float64).reshape(-1, 4)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    union = area_a[:, None] + area_b[None] - inter
    return inter / np.maximum(union, 1e-12), union


def generalized_box_iou(a, b):
    a, b = np.asarray(a, dtype=np.float64).reshape(-1, 4), np.asarray(b, dtype=np.float64).reshape(-1, 4)
    iou, union = box_iou(a, b)
    lt = np.minimum(a[:, None, :2], b[None, :, :2])
    rb = np.maximum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    area = wh[..., 0] * wh[..., 1]
    return iou - (area - union) / np.maximum(area, 1e-12)


def coco_ap(scores, tps, n_gt):
    """AP with COCO 101-point interpolation."""
    if n_gt == 0:
        return float('nan')
    order = np.argsort(-np.asarray(scores), kind='mergesort')
    tp = np.asarray(tps, dtype=np.float64)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    precision = np.maximum.accumulate(precision[::-1])[::-1] if len(precision) else precision
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        k = np.searchsorted(recall, r, side='left')
        ap += precision[k] if k < len(precision) else 0.0
    return ap / 101


def ranked_ap(scores, tps, n_pos):
    """Non-interpolated AP (area under the step-wise PR curve, as scikit-learn's
    ``average_precision_score``) where ``n_pos`` also counts positives that were never predicted."""
    if n_pos == 0:
        return float('nan')
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind='mergesort')
    tp = np.asarray(tps, dtype=np.float64)[order]
    precision = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    return float(np.sum(precision * tp) / n_pos)


def match_detections(pred_boxes, pred_scores, gt_boxes, iou_thr=0.5):
    """Greedy COCO matching of one image and one class. Returns tp flags in prediction order."""
    tp = np.zeros(len(pred_boxes), dtype=bool)
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return tp
    iou, _ = box_iou(pred_boxes, gt_boxes)
    used = np.zeros(len(gt_boxes), dtype=bool)
    for k in np.argsort(-pred_scores, kind='mergesort'):
        cand = np.where(used, -1.0, iou[k])
        g = int(np.argmax(cand))
        if cand[g] >= iou_thr:
            used[g] = True
            tp[k] = True
    return tp


def _mean(values):
    valid = [v for v in values if not np.isnan(v)]
    return float(np.mean(valid)) if valid else float('nan')


class GraphEvaluator:
    """Accumulates predictions/ground truths and computes the node and edge metrics.

    Graph dicts contain numpy arrays: boxes [N, 4] xyxy, labels [N] (1-based ids of ``node_classes``),
    edges [E, 3] (i, j, cls) and, for predictions, scores [N] and edge_scores [E].
    """

    def __init__(self, node_classes, room_classes, edge_classes, iou_thr=0.5, ignore_classes=()):
        self.node_classes = list(node_classes)
        self.room_classes = list(room_classes)
        self.edge_classes = list(edge_classes)
        self.iou_thr = iou_thr
        self.ignore_classes = tuple(ignore_classes)
        unknown = set(self.ignore_classes) - set(self.node_classes)
        if unknown:
            raise ValueError(f'unknown node classes to ignore: {sorted(unknown)}')
        self.ignore_ids = np.array([self.node_classes.index(c) + 1 for c in self.ignore_classes], dtype=np.int64)
        self.room_ids = np.array([self.node_classes.index(c) + 1 for c in self.room_classes], dtype=np.int64)
        self.det = defaultdict(lambda: {'scores': [], 'tp': [], 'n_gt': 0})  # key: class id, node, room or item
        self.edge = defaultdict(lambda: {'scores': [], 'tp': [], 'n_fn': 0})  # key: edge class id
        self.n_graphs = 0

    def add(self, pred, gt):
        self.n_graphs += 1
        pb, pl, ps = pred['boxes'], pred['labels'], pred['scores']
        gb, gl = gt['boxes'], gt['labels']
        p_ign, g_ign = np.isin(pl, self.ignore_ids), np.isin(gl, self.ignore_ids)
        p_room, g_room = np.isin(pl, self.room_ids), np.isin(gl, self.room_ids)
        ign_boxes = gb[g_ign]
        for c in range(1, len(self.node_classes) + 1):
            if c not in self.ignore_ids:
                self._add_det(c, pb[pl == c], ps[pl == c], gb[gl == c], ign_boxes)
        for key, pm, gm in (('node', ~p_ign, ~g_ign), ('room', p_room & ~p_ign, g_room & ~g_ign),
                            ('item', ~p_room & ~p_ign, ~g_room & ~g_ign)):
            self._add_det(key, pb[pm], ps[pm], gb[gm], ign_boxes)
        self._add_edges(pred, gt, p_ign, g_ign)

    def _add_det(self, key, boxes, scores, gt_boxes, ignored_gt_boxes):
        tp = match_detections(boxes, scores, gt_boxes, self.iou_thr)
        if len(ignored_gt_boxes) and len(boxes):
            keep = tp | (box_iou(boxes, ignored_gt_boxes)[0].max(1) < self.iou_thr)
            tp, scores = tp[keep], scores[keep]
        d = self.det[key]
        d['scores'].extend(np.asarray(scores).tolist())
        d['tp'].extend(tp.tolist())
        d['n_gt'] += len(gt_boxes)

    def _add_edges(self, pred, gt, p_ign, g_ign):
        gt_edges = {frozenset((int(i), int(j))): int(c) for i, j, c in gt['edges']
                    if not (g_ign[int(i)] or g_ign[int(j)])}
        if len(gt['boxes']) and len(pred['boxes']):
            rows, cols = linear_sum_assignment(-generalized_box_iou(gt['boxes'], pred['boxes']))
        else:
            rows = cols = np.zeros(0, dtype=np.int64)
        gt_to_pred = dict(zip(rows.tolist(), cols.tolist()))
        pred_to_gt = dict(zip(cols.tolist(), rows.tolist()))

        def ignored(n):
            g = pred_to_gt.get(n)
            return p_ign[n] or (g is not None and g_ign[g])

        pred_edges = set()
        for (u, v, c), s in zip(pred['edges'], pred['edge_scores']):
            u, v, c = int(u), int(v), int(c)
            pred_edges.add(frozenset((u, v)))
            if ignored(u) or ignored(v):
                continue
            gu, gv = pred_to_gt.get(u), pred_to_gt.get(v)
            hit = gu is not None and gv is not None and gt_edges.get(frozenset((gu, gv))) == c
            self.edge[c]['scores'].append(float(s))
            self.edge[c]['tp'].append(bool(hit))
        for key, c in gt_edges.items():
            a, b = tuple(key)
            pa, pb = gt_to_pred.get(a), gt_to_pred.get(b)
            if pa is None or pb is None or frozenset((pa, pb)) not in pred_edges:
                self.edge[c]['n_fn'] += 1

    def merge(self, other):
        assert self.ignore_classes == other.ignore_classes, 'cannot merge evaluators with different ignore_classes'
        for k, d in other.det.items():
            for f in ('scores', 'tp'):
                self.det[k][f].extend(d[f])
            self.det[k]['n_gt'] += d['n_gt']
        for k, d in other.edge.items():
            for f in ('scores', 'tp'):
                self.edge[k][f].extend(d[f])
            self.edge[k]['n_fn'] += d['n_fn']
        self.n_graphs += other.n_graphs

    def state(self):
        return {'det': {k: dict(v) for k, v in self.det.items()},
                'edge': {k: dict(v) for k, v in self.edge.items()}, 'n_graphs': self.n_graphs,
                'node_classes': self.node_classes, 'room_classes': self.room_classes,
                'edge_classes': self.edge_classes, 'ignore_classes': list(self.ignore_classes)}

    @classmethod
    def from_state(cls, state, iou_thr=0.5):
        ev = cls(state['node_classes'], state['room_classes'], state['edge_classes'], iou_thr,
                 state.get('ignore_classes', ()))
        for k, v in state['det'].items():
            ev.det[k] = v
        for k, v in state['edge'].items():
            ev.edge[k] = v
        ev.n_graphs = state['n_graphs']
        return ev

    def summarize(self):
        per_class = {}
        for c, name in enumerate(self.node_classes, 1):
            if c not in self.ignore_ids:
                d = self.det[c]
                per_class[name] = coco_ap(d['scores'], d['tp'], d['n_gt'])
        res = {'room_mAP': _mean(v for k, v in per_class.items() if k in self.room_classes),
               'item_mAP': _mean(v for k, v in per_class.items() if k not in self.room_classes),
               'node_mAP': _mean(per_class.values())}
        for key in ('room', 'item', 'node'):
            d = self.det[key]
            res[f'{key}_AP'] = coco_ap(d['scores'], d['tp'], d['n_gt'])
        edge = {}
        for c, name in enumerate(self.edge_classes, 1):
            d = self.edge[c]
            edge[name] = ranked_ap(d['scores'], d['tp'], int(np.sum(d['tp'])) + d['n_fn'])
        res['edge_mAP'] = _mean(edge.values())
        res.update({f'AP_node/{k}': v for k, v in per_class.items()})
        res.update({f'AP_edge/{k}': v for k, v in edge.items()})
        res['n_graphs'] = self.n_graphs
        return res
