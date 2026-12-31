"""Convert a floor-plan image to GraphML with separate YOLO detectors and geometric edges."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from aec2graph.constants import EDGE_CLASSES, ITEM_LABELS, NODE_LABELS, ROOM_LABELS
from aec2graph.graphml import write_graphml
from aec2graph.preprocess import letterbox, load_rgb
from aec2graph.visualize import draw_graph
from methods.modpipe.ocr import DEFAULT_TESSDATA, open_ocr, recognize, relabel
from methods.modpipe.yolo import OVERLAY_CONF, SIZE, infer, load_model, write_json

ROOMS = len(ROOM_LABELS)
DOOR = NODE_LABELS.index('Doors') + 1
PASSAGE = NODE_LABELS.index('OpenSpace') + 1
WINDOW = NODE_LABELS.index('Window') + 1
CONNECTED = EDGE_CLASSES.index('connected_to') + 1
CONTAINS = EDGE_CLASSES.index('contains') + 1
ROOM_FRACTION = 0.50
APERTURE_MARGIN = 12
WINDOW_WALL_MARGIN = 8
WINDOW_WALL_GAP = 0.05
WALLS = ('left', 'right', 'top', 'bottom')


def aperture_candidates(box, rooms, margin, respect_aspect):
    """Return scores for walls whose interior faces the opening, indexed by axis and wall side."""
    center = (box[:2] + box[2:]) / 2
    half = (box[2:] - box[:2]) / 2
    scores = np.zeros((len(rooms), 4))
    for axis in (0, 1):
        tangent = 1 - axis
        if respect_aspect and half[axis] >= 2 * half[tangent]:
            continue
        overlap = np.maximum(0, np.minimum(box[tangent + 2], rooms[:, tangent + 2])
                             - np.maximum(box[tangent], rooms[:, tangent])) / (2 * half[tangent])
        for side in (0, 1):
            distance = np.abs(rooms[:, axis + 2 * side] - center[axis])
            valid = (overlap >= 0.25) & (distance <= half[axis] + margin)
            scores[valid, 2 * axis + side] = overlap[valid] / (1 + distance[valid] / (half[axis] + margin))
    return scores


def choose_aperture(scores, passage):
    candidates = [(int(r), int(side), float(scores[r, side])) for r, side in zip(*np.nonzero(scores))]
    pairs = [(a, b) for a in candidates for b in candidates if a[0] != b[0] and a[1] in (0, 2) and b[1] == a[1] + 1]
    if pairs:
        return max(pairs, key=lambda p: (min(p[0][2], p[1][2]), p[0][2] + p[1][2]))
    if candidates and not passage:
        return (max(candidates, key=lambda c: c[2]),)
    return ()


def window_wall_candidates(box, rooms, margin):
    walls = aperture_candidates(box, rooms, margin, respect_aspect=True)
    best_side = walls.argmax(axis=1)
    candidates = [(r, int(side), float(walls[r, side])) for r, side in enumerate(best_side) if walls[r, side] > 0]
    return sorted(candidates, key=lambda x: -x[2])


def build_graph(nodes, image_size, *, room_fraction=ROOM_FRACTION, aperture_margin=APERTURE_MARGIN,
                window_wall_margin=None, window_wall_gap=WINDOW_WALL_GAP):
    """Build AEC-bench edges from original-pixel boxes without changing node IDs."""
    boxes = np.asarray(nodes['boxes'], dtype=float).reshape(-1, 4)
    labels = np.asarray(nodes['labels'], dtype=int)
    confidence = np.asarray(nodes['scores'], dtype=float)
    if (len(labels) != len(boxes) or len(confidence) != len(boxes) or not np.isfinite(boxes).all()
            or not np.isfinite(confidence).all() or np.any(boxes[:, :2] < 0)
            or np.any(boxes[:, 2:] > image_size) or np.any(boxes[:, 2:] <= boxes[:, :2])
            or np.any((labels < 1) | (labels > len(NODE_LABELS)))):
        raise ValueError('Expected positive, in-bounds XYXY boxes, 1-based AEC-bench classes and finite scores')
    if not 0 < room_fraction <= 1 or not np.isfinite(aperture_margin) or aperture_margin < 0:
        raise ValueError('Room fraction must be in (0, 1] and aperture margin must be nonnegative and finite')
    if window_wall_margin is not None and (not np.isfinite(window_wall_margin) or window_wall_margin < 0
                                           or not 0 <= window_wall_gap <= 1):
        raise ValueError('Window wall margin must be nonnegative and finite and the score gap must be in [0, 1]')
    room_ids = np.flatnonzero(labels <= ROOMS)
    rooms = boxes[room_ids]
    room_areas = np.prod(rooms[:, 2:] - rooms[:, :2], axis=1)
    scale = max(image_size) / SIZE
    margin = aperture_margin * scale
    edges, edge_scores, audit = [], [], []

    def add(room, item, kind, score):
        room = int(room_ids[room])
        edges.append((*sorted((room, item)), kind))
        edge_scores.append(float(min(confidence[room], confidence[item]) * score))

    for item in np.flatnonzero(labels > ROOMS).tolist():
        box = boxes[item]
        if labels[item] in (DOOR, PASSAGE):
            scores = aperture_candidates(box, rooms, margin, labels[item] == PASSAGE)
            chosen = choose_aperture(scores, labels[item] == PASSAGE)
            for room, _, score in chosen:
                add(room, item, CONNECTED, score)
            audit.append({'node': item, 'label': NODE_LABELS[labels[item] - 1],
                          'rooms': [int(room_ids[r]) for r, _, _ in chosen],
                          'candidates': [{'room': int(room_ids[r]), 'wall': WALLS[s],
                                          'score': float(scores[r, s])} for r, s in zip(*np.nonzero(scores))],
                          'reason': ('paired' if len(chosen) == 2 else 'one_known_side' if chosen
                                     else 'no_opposite_rooms' if np.any(scores) else 'no_nearby_wall')})
        else:
            overlap = np.maximum(0, np.minimum(rooms[:, 2:], box[2:]) - np.maximum(rooms[:, :2], box[:2]))
            fraction = np.prod(overlap, axis=1) / np.prod(box[2:] - box[:2])
            candidates = np.flatnonzero(fraction >= room_fraction)
            center = (box[:2] + box[2:]) / 2
            centered = np.all((center >= rooms[:, :2]) & (center <= rooms[:, 2:]), axis=1)
            chosen = min(candidates, key=lambda r: (-fraction[r], not centered[r], room_areas[r], r),
                         default=None)
            entry = {'node': item, 'label': NODE_LABELS[labels[item] - 1],
                     'rooms': [], 'candidates': [{'room': int(room_ids[r]), 'fraction': float(fraction[r])}
                                                 for r in candidates], 'reason': 'insufficient_overlap'}
            if chosen is not None:
                add(chosen, item, CONTAINS, fraction[chosen])
                entry.update(rooms=[int(room_ids[chosen])], reason='contained')
            elif labels[item] == WINDOW and window_wall_margin is not None:
                options = window_wall_candidates(box, rooms, window_wall_margin * scale)
                entry['candidates'] = [{'room': int(room_ids[r]), 'wall': WALLS[side], 'score': score}
                                       for r, side, score in options]
                if not options:
                    entry['reason'] = 'window_no_nearby_wall'
                elif len(options) > 1 and options[0][2] - options[1][2] <= window_wall_gap:
                    entry['reason'] = 'window_ambiguous_wall'
                else:
                    room, _, score = options[0]
                    add(room, item, CONTAINS, score)
                    entry.update(rooms=[int(room_ids[room])], reason='window_wall')
            audit.append(entry)
    return {**nodes, 'edges': np.asarray(edges, dtype=int).reshape(-1, 3), 'edge_scores': np.asarray(edge_scores)}, audit


def detector_nodes(rooms, items, size, scale):
    boxes = np.concatenate((rooms['boxes'], items['boxes'])) / scale
    boxes = np.clip(boxes, 0, [*size, *size])
    labels = np.concatenate((rooms['labels'], items['labels'] + ROOMS))
    scores = np.concatenate((rooms['scores'], items['scores']))
    keep = (scores >= OVERLAY_CONF) & np.all(boxes[:, 2:] > boxes[:, :2], axis=1)
    return {'boxes': boxes[keep], 'labels': labels[keep], 'scores': scores[keep]}


def detect(rooms_model, items_model, image, device):
    canvas, scale = letterbox(image, SIZE)
    return infer(rooms_model, canvas, device), infer(items_model, canvas, device), scale


def predict_graph(models, path, image, device, *, ocr_api=None, window_wall=False):
    rooms, items, scale = detect(*models, image, device)
    ocr = []
    if ocr_api is not None:
        rooms, ocr = relabel(rooms, recognize(ocr_api, path, SIZE), tie_by_score=True)
    graph, audit = build_graph(detector_nodes(rooms, items, image.size, scale), image.size,
                               window_wall_margin=WINDOW_WALL_MARGIN if window_wall else None)
    return graph, {'edges': audit, 'ocr': ocr}


def save_graph(root, name, image, graph, audit):
    for folder in ('graphs', 'overlays', 'audit'):
        (root / folder).mkdir(parents=True, exist_ok=True)
    stem = Path(name).stem
    write_graphml(root / 'graphs' / f'{stem}.graphml', graph['boxes'], graph['labels'], graph['edges'],
                  NODE_LABELS, EDGE_CLASSES, node_scores=graph['scores'], edge_scores=graph['edge_scores'])
    draw_graph(image, graph, NODE_LABELS, ROOM_LABELS, EDGE_CLASSES).save(root / 'overlays' / f'{stem}.png')
    write_json(root / 'audit' / f'{stem}.json', audit)


def main(argv=None, *, room_weights=None, item_weights=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', nargs='+', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--room-weights', type=Path, required=room_weights is None, default=room_weights)
    parser.add_argument('--item-weights', type=Path, required=item_weights is None, default=item_weights)
    parser.add_argument('--device', default='0')
    parser.add_argument('--ocr-b', action='store_true')
    parser.add_argument('--window-wall', action='store_true', help='enable the window wall fallback calibrated on val')
    parser.add_argument('--tessdata', type=Path, default=DEFAULT_TESSDATA)
    args = parser.parse_args(argv)
    if len({p.stem for p in args.images}) != len(args.images):
        parser.error('input image stems must be unique')
    models = (load_model(args.room_weights, ROOM_LABELS), load_model(args.item_weights, ITEM_LABELS))
    args.out.mkdir(parents=True)
    with open_ocr(args.tessdata) if args.ocr_b else nullcontext() as api:
        for path in args.images:
            with load_rgb(path) as image:
                graph, audit = predict_graph(models, path, image, args.device, ocr_api=api, window_wall=args.window_wall)
                save_graph(args.out, path.name, image, graph, audit)
            print(f'{path.name}: {len(graph["labels"])} nodes, {len(graph["edges"])} edges')


if __name__ == '__main__':
    main()
