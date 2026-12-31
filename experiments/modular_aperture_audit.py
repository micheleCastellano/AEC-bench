"""Diagnose connected_to errors on validation using frozen modular predictions."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from aec2graph.constants import ITEM_LABELS, NODE_LABELS
from aec2graph.metrics import box_iou
from aec2graph.preprocess import letterbox, load_rgb
from experiments.modular_graph_eval import ITEM_WEIGHTS, load_target, map_nodes, plan_data
from experiments.yolo_items import MAX_DET, SIZE
from experiments.yolo_joint import ROOM_RUN, infer, load_model
from experiments.yolo_rooms import IOU, OVERLAY_CONF, read_manifest, write_json
from methods.modular import (
    APERTURE_MARGIN,
    CONNECTED,
    DOOR,
    PASSAGE,
    ROOM_FRACTION,
    ROOMS,
    WINDOW_WALL_GAP,
    WINDOW_WALL_MARGIN,
    build_graph,
)

APERTURES = (DOOR, PASSAGE)
MODES = ('oracle', 'predicted_rooms', 'predicted_items', 'separate')
SETTINGS = {'room_fraction': ROOM_FRACTION, 'aperture_margin': APERTURE_MARGIN,
            'window_wall_margin': WINDOW_WALL_MARGIN, 'window_wall_gap': WINDOW_WALL_GAP}
FRAGMENT_IOU = 0.20
FRAGMENT_INSIDE = 0.80
PASSAGE_CONFIDENCES = (0.20, 0.15, 0.10, 0.05)


def connected_pairs(graph):
    pairs = set()
    for a, b, relation in graph['edges']:
        if relation != CONNECTED:
            continue
        room, opening = sorted((int(a), int(b)), key=lambda n: graph['labels'][n])
        if graph['labels'][room] > ROOMS or graph['labels'][opening] not in APERTURES:
            raise ValueError(f'Invalid connected_to endpoints: {a}, {b}')
        pairs.add((room, opening))
    return pairs


def door_fragments(boxes, target, candidates, ious):
    # Screen for two unmatched interior boxes, not for confirmed physical door leaves.
    inner = boxes[candidates]
    overlap = np.maximum(0, np.minimum(inner[:, 2:], target[2:]) - np.maximum(inner[:, :2], target[:2]))
    coverage = np.prod(overlap, axis=1) / np.prod(inner[:, 2:] - inner[:, :2], axis=1)
    eligible = candidates[(coverage >= FRAGMENT_INSIDE) & (ious[candidates] >= FRAGMENT_IOU)
                          & (ious[candidates] < IOU)]
    best = None
    for a, b in combinations(eligible, 2):
        x, y = boxes[a], boxes[b]
        if box_iou(x[None], y[None])[0].item() > FRAGMENT_IOU:
            continue
        union_box = np.r_[np.minimum(x[:2], y[:2]), np.maximum(x[2:], y[2:])]
        union_iou = box_iou(union_box[None], target[None])[0].item()
        if union_iou >= IOU and (best is None or union_iou > best['enclosing_iou']):
            best = {'nodes': [int(a), int(b)], 'ious': [float(ious[a]), float(ious[b])], 'enclosing_iou': union_iou}
    return best


def diagnose(pred, gt, audit, *, identity=False):
    mapping = dict(enumerate(range(len(gt['labels'])))) if identity else map_nodes(pred, gt)
    inverse = {g: p for p, g in mapping.items()}
    expected, actual = connected_pairs(gt), connected_pairs(pred)
    decisions = {a['node']: a for a in audit if a['label'] in ('Doors', 'OpenSpace')}
    iou, _ = box_iou(pred['boxes'], gt['boxes'])
    unmatched_doors = np.array([i for i in np.flatnonzero(pred['labels'] == DOOR) if i not in mapping], dtype=int)

    def alternatives(node):
        same_group = (pred['labels'] <= ROOMS) == (gt['labels'][node] <= ROOMS)
        overlaps = np.flatnonzero(same_group & (iou[:, node] >= IOU))
        return [{'node': int(i), 'label': NODE_LABELS[pred['labels'][i] - 1], 'iou': float(iou[i, node]),
                 'matched_to': mapping.get(int(i))}
                for i in overlaps]

    fragments = {}
    rows = []
    for room, opening in sorted(expected):
        p_room, p_opening = inverse.get(room), inverse.get(opening)
        row = {'class': NODE_LABELS[gt['labels'][opening] - 1], 'annotated': [room, opening],
               'room_class': NODE_LABELS[gt['labels'][room] - 1], 'matched': [p_room, p_opening]}
        if p_room is None:
            row['room_overlap_alternatives'] = alternatives(room)
        if p_opening is None:
            row['opening_overlap_alternatives'] = alternatives(opening)
            if gt['labels'][opening] == DOOR:
                if opening not in fragments:
                    fragments[opening] = door_fragments(pred['boxes'], gt['boxes'][opening], unmatched_doors,
                                                        iou[:, opening])
                if fragments[opening] is not None:
                    row['door_fragments'] = fragments[opening]
        if p_opening is not None:
            row['decision'] = decisions[p_opening]
        if p_room is None and p_opening is None:
            cause = 'both_unmatched'
        elif p_room is None:
            cause = 'room_unmatched'
        elif p_opening is None:
            cause = 'opening_unmatched'
        elif (p_room, p_opening) in actual:
            cause = 'hit'
        elif any(c['room'] == p_room for c in row['decision']['candidates']):
            cause = 'candidate_not_selected'
        else:
            cause = 'room_not_candidate'
        rows.append({**row, 'cause': cause})

    false_positives = []
    for room, opening in sorted(actual):
        mapped = (mapping.get(room), mapping.get(opening))
        if mapped in expected:
            continue
        false_positives.append({'class': NODE_LABELS[pred['labels'][opening] - 1],
                                'predicted': [room, opening], 'matched': mapped,
                                'cause': 'unmatched_endpoint' if None in mapped else 'wrong_connection'})
    return {'annotated_edges': rows, 'false_positives': false_positives}


def summarize(per_image):
    result = {}

    def evidence(options, label):
        if not options:
            return 'no_box_at_iou_threshold'
        if any(option['label'] == label for option in options):
            return 'matching_conflict'
        return 'other_class_only'

    for label in ('Doors', 'OpenSpace'):
        causes, fp_causes = Counter(), Counter()
        room_evidence, opening_evidence = Counter(), Counter()
        fragment_edges = fragment_openings = 0
        for plan in per_image.values():
            openings = set()
            for row in plan['annotated_edges']:
                if row['class'] == label:
                    causes[row['cause']] += 1
                    if 'room_overlap_alternatives' in row:
                        room_evidence[evidence(row['room_overlap_alternatives'], row['room_class'])] += 1
                    if 'opening_overlap_alternatives' in row:
                        opening_evidence[evidence(row['opening_overlap_alternatives'], label)] += 1
                    if 'door_fragments' in row:
                        fragment_edges += 1
                        openings.add(row['annotated'][1])
            fragment_openings += len(openings)
            fp_causes.update(row['cause'] for row in plan['false_positives'] if row['class'] == label)
        tp = causes.pop('hit', 0)
        annotated, predicted = tp + sum(causes.values()), tp + sum(fp_causes.values())
        result[label] = {'true_positive': tp, 'annotated': annotated, 'predicted': predicted,
                         'precision': tp / predicted if predicted else 0, 'recall': tp / annotated if annotated else 0,
                         'f1': 2 * tp / (annotated + predicted) if annotated + predicted else 0,
                         'false_negative_causes': dict(causes), 'false_positive_causes': dict(fp_causes),
                         'unmatched_room_evidence': dict(room_evidence), 'unmatched_opening_evidence': dict(opening_evidence),
                         'fragment_candidate_edges': fragment_edges, 'fragment_candidate_openings': fragment_openings}
    return result


def mixed_nodes(rooms, items):
    return {k: np.concatenate((rooms[k][rooms['labels'] <= ROOMS], items[k][items['labels'] > ROOMS]))
            for k in ('boxes', 'labels', 'scores')}


def passage_proposals(items, size, scale, archived):
    boxes = np.clip(items['boxes'] / scale, 0, [*size, *size])
    mask = (items['labels'] + ROOMS == PASSAGE) & np.all(boxes[:, 2:] > boxes[:, :2], axis=1)
    scores = items['scores']
    existing = boxes[mask & (scores >= OVERLAY_CONF)]
    frozen = archived['boxes'][archived['labels'] == PASSAGE]
    if existing.shape != frozen.shape or not np.allclose(existing, frozen, rtol=0, atol=0.006):
        raise ValueError('Live OpenSpace boxes above the baseline threshold do not match the archive')
    low = mask & (scores < OVERLAY_CONF)
    return {'boxes': boxes[low], 'labels': items['labels'][low] + ROOMS, 'scores': scores[low]}


def append_proposals(archived, proposals, conf):
    keep = proposals['scores'] >= conf
    return {k: np.concatenate((archived[k], proposals[k][keep])) for k in ('boxes', 'labels', 'scores')}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--predictions', type=Path,
                        default=Path('results/modular/window-wall-validation-v1/window_wall/separate/graphs'))
    parser.add_argument('--images', type=Path, default=Path('data/all-images'))
    parser.add_argument('--graphs', type=Path, default=Path('data/graphml'))
    parser.add_argument('--probe-openspace', action='store_true', help='lower only the OpenSpace detection threshold')
    parser.add_argument('--device', default='0')
    args = parser.parse_args(argv)
    manifest = read_manifest(ROOM_RUN / 'data')
    if manifest['mode'] != 'by-verification' or manifest['imgsz'] != SIZE:
        raise ValueError('Expected the 1024 px by-verification manifest')
    plans = plan_data(manifest['samples']['val'], args)
    if {p.stem for p in args.predictions.glob('*.graphml')} != {Path(n).stem for n in plans}:
        raise ValueError('Archived predictions do not match the validation image IDs')

    per_mode = {mode: {} for mode in MODES}
    probe = {conf: {} for conf in PASSAGE_CONFIDENCES}
    added = {conf: {} for conf in PASSAGE_CONFIDENCES}
    model = load_model(ITEM_WEIGHTS, ITEM_LABELS) if args.probe_openspace else None
    for name, (path, size, gt) in plans.items():
        archived = load_target(args.predictions / Path(name).with_suffix('.graphml'), size)
        inputs = (gt, mixed_nodes(archived, gt), mixed_nodes(gt, archived), archived)
        for mode, nodes in zip(MODES, inputs):
            graph, audit = build_graph(nodes, size, **SETTINGS)
            if mode == 'separate' and connected_pairs(graph) != connected_pairs(archived):
                raise ValueError(f'{name}: rebuilt connected_to edges differ from the frozen export')
            per_mode[mode][name] = diagnose(graph, gt, audit, identity=mode == 'oracle')
        if model is not None:
            with load_rgb(path) as image:
                canvas, scale = letterbox(image, SIZE)
            items = infer(model, canvas, args.device, MAX_DET)
            proposals = passage_proposals(items, size, scale, archived)
            count = len(archived['labels'])
            frozen_edges = {tuple(e) for e in archived['edges']}
            for conf in PASSAGE_CONFIDENCES:
                nodes = append_proposals(archived, proposals, conf)
                graph, audit = build_graph(nodes, size, **SETTINGS)
                existing_edges = {(a, b, k) for a, b, k in graph['edges'] if a < count and b < count}
                if existing_edges != frozen_edges:
                    raise ValueError(f'{name}: OpenSpace threshold {conf} changed existing edges')
                probe[conf][name] = diagnose(graph, gt, audit)
                added[conf][name] = len(nodes['labels']) - count
            print(f'val/{name}: checked OpenSpace proposals', flush=True)

    metrics = {mode: {'metrics': summarize(rows), 'per_image': rows} for mode, rows in per_mode.items()}
    threshold_probe = {}
    if model is not None:
        variants = [{'confidence': OVERLAY_CONF, 'added_nodes': 0, 'metrics': metrics['separate']['metrics']}]
        for conf, rows in probe.items():
            trial = summarize(rows)
            baseline_doors = metrics['separate']['metrics']['Doors']
            if any(trial['Doors'][k] != baseline_doors[k] for k in ('true_positive', 'predicted', 'annotated')):
                raise ValueError(f'OpenSpace threshold {conf} changed the Doors edge scores')
            variants.append({'confidence': conf, 'added_nodes': sum(added[conf].values()), 'metrics': trial})
        threshold_probe = {'openspace_probe': {'weights': str(ITEM_WEIGHTS), 'variants': variants}}
    args.out.mkdir(parents=True)
    write_json(args.out / 'metrics.json', {
        'split': 'val', 'n_plans': len(plans), 'predictions': str(args.predictions),
        'manifest': str(ROOM_RUN / 'data/splits.json'), 'annotation_graphs': str(args.graphs),
        'settings': SETTINGS, 'archived_node_confidence': OVERLAY_CONF, 'endpoint_iou': IOU,
        'fragment_individual_iou': FRAGMENT_IOU, 'fragment_inside': FRAGMENT_INSIDE,
        'modes': metrics, **threshold_probe,
    })


if __name__ == '__main__':
    main()
