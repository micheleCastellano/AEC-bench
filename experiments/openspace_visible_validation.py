"""Compare two item checkpoints against a split-specific visible-passage reference."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from aec2graph.constants import ITEM_LABELS, ROOM_LABELS
from aec2graph.preprocess import letterbox, load_rgb
from experiments.modular_aperture_audit import SETTINGS, connected_pairs, diagnose
from experiments.modular_graph_eval import ITEM_WEIGHTS, edge_counts, gt_group, map_nodes, plan_data, summarize
from experiments.openspace_train_review import BLIND_CAPACITY, read_decisions, render_packet, sheet_outcomes
from experiments.yolo_items import MAX_DET, SIZE, read_json
from experiments.yolo_joint import ROOM_RUN, infer, load_model
from experiments.yolo_rooms import IOU, OVERLAY_CONF, read_manifest, write_json
from methods.modular import DOOR, PASSAGE, ROOMS, build_graph, detector_nodes

FILTERED = Path('output/yolo-items/by-verification/aec-openspace-filtered-20261230-203714/train-full/weights/best.pt')


def reference_packet(plans, manifest, graphs, images, *, split='val'):
    rows = []
    for name, (path, _, gt) in sorted(plans.items()):
        for node in np.flatnonzero(gt['labels'] == PASSAGE):
            rows.append({'plan': name, 'original': str(path.relative_to(images)), 'node': int(node),
                         'box': gt['boxes'][node].tolist()})
    return {'split': split, 'manifest': str(manifest), 'annotation_graphs': str(graphs),
            'sheets': {f'{i // BLIND_CAPACITY + 1:02}': rows[i:i + BLIND_CAPACITY]
                       for i in range(0, len(rows), BLIND_CAPACITY)}}


def visible_predictions(pred, gt, subtypes):
    if set(subtypes) != set(np.flatnonzero(gt['labels'] == PASSAGE)):
        raise ValueError('Visible reference must cover every annotated OpenSpace')
    mapping = map_nodes(pred, gt)
    visible = {node for node, subtype in subtypes.items() if subtype == 'varco'}
    expected_edges = {(room, node) for room, node in connected_pairs(gt) if node in visible}
    boxes, edges, box_hits, edge_hits = [], [], set(), set()

    def outcome(opening):
        target = mapping.get(opening)
        if target is None:
            return 'unmatched'
        return {'varco': 'hit', 'confine': 'functional', 'incerto': 'ignored'}[subtypes[target]]

    for opening in np.flatnonzero(pred['labels'] == PASSAGE).tolist():
        result = outcome(opening)
        target = mapping.get(opening)
        if result == 'hit':
            box_hits.add(target)
        boxes.append({'node': opening, 'target': target, 'score': float(pred['scores'][opening]), 'outcome': result})
    for room, opening in sorted(connected_pairs(pred)):
        if pred['labels'][opening] != PASSAGE:
            continue
        result = outcome(opening)
        pair = mapping.get(room), mapping.get(opening)
        if result == 'hit':
            if pair in expected_edges:
                edge_hits.add(pair)
            else:
                result = 'wrong_room'
        edges.append({'nodes': (room, opening), 'target': pair, 'outcome': result})
    return {'visible_boxes': {'annotated': len(visible), 'predictions': boxes, 'missed': sorted(visible - box_hits)},
            'visible_edges': {'annotated': len(expected_edges), 'predictions': edges,
                              'missed': sorted(expected_edges - edge_hits)}}


def visible_metrics(plans, field):
    rows = [p[field] for p in plans.values()]
    annotated = sum(r['annotated'] for r in rows)
    outcomes = Counter(p['outcome'] for r in rows for p in r['predictions'])
    predicted = sum(outcomes.values()) - outcomes['ignored']
    tp = outcomes['hit']
    return {'annotated': annotated, 'predicted': predicted, 'true_positive': tp, 'outcomes': dict(outcomes),
            'precision': tp / predicted if predicted else 0, 'recall': tp / annotated if annotated else 0,
            'f1': 2 * tp / (annotated + predicted) if annotated + predicted else 0}


def audit_localized_edges(pred, pred_audit, mixed, mixed_audit, gt, subtypes):
    pred_items, mixed_items = pred['labels'] > ROOMS, mixed['labels'] > ROOMS
    for field in ('boxes', 'labels', 'scores'):
        if not np.array_equal(pred[field][pred_items], mixed[field][mixed_items]):
            raise ValueError(f'Room substitution changed frozen item {field}')

    def localized_rows(graph, audit):
        return {tuple(r['annotated']): r for r in diagnose(graph, gt, audit)['annotated_edges']
                if subtypes.get(r['annotated'][1]) == 'varco' and r['matched'][1] is not None}

    initial = localized_rows(pred, pred_audit)
    annotated_rooms = localized_rows(mixed, mixed_audit)
    if initial.keys() != annotated_rooms.keys():
        raise ValueError('Room substitution changed the matched visible-opening cohort')
    return [{'annotated': list(pair), 'room_box': gt['boxes'][pair[0]].tolist(),
             'opening_box': pred['boxes'][initial[pair]['matched'][1]].tolist(),
             'predicted_rooms': initial[pair], 'annotated_rooms': annotated_rooms[pair]} for pair in initial]


def summarize_room_audit(per_image):
    rows = [r for p in per_image.values() for r in p['localized_edges']]
    causes = {mode: Counter(r[mode]['cause'] for r in rows) for mode in ('predicted_rooms', 'annotated_rooms')}
    transitions = Counter(f'{r["predicted_rooms"]["cause"]}->{r["annotated_rooms"]["cause"]}' for r in rows)
    return {'localized_openings': sum(len({r['annotated'][1] for r in p['localized_edges']})
                                      for p in per_image.values()),
            'localized_edges': len(rows), 'causes': causes, 'transitions': transitions,
            'annotated_rooms_visible_edges': visible_metrics(per_image, 'visible_edges'), 'per_image': per_image}


def compare(plans, reference, args):
    weights = {'baseline': ITEM_WEIGHTS, 'filtered': args.filtered_weights}
    models = {k: load_model(v, ITEM_LABELS) for k, v in weights.items()}
    room_model = load_model(ROOM_RUN / 'train/weights/best.pt', ROOM_LABELS)
    results = {mode: {} for mode in models}
    room_audit = {}
    for name, (path, size, gt) in plans.items():
        with load_rgb(path) as image:
            canvas, scale = letterbox(image, SIZE)
        rooms = infer(room_model, canvas, args.device, MAX_DET)
        subtypes = reference.get(name, {})
        for mode, model in models.items():
            items = infer(model, canvas, args.device, MAX_DET)
            nodes = detector_nodes(rooms, items, size, scale)
            graph, audit = build_graph(nodes, size, **SETTINGS)
            results[mode][name] = {**visible_predictions(graph, gt, subtypes),
                                   'all_edges': edge_counts(graph, gt),
                                   'door_edges': edge_counts(graph, gt, node_class=DOOR),
                                   'all_passage_edges': edge_counts(graph, gt, node_class=PASSAGE)}
            if args.room_audit and mode == 'filtered':
                mixed = detector_nodes(gt_group(gt, scale, True), items, size, scale)
                mixed_graph, mixed_audit = build_graph(mixed, size, **SETTINGS)
                room_audit[name] = {**visible_predictions(mixed_graph, gt, subtypes), 'localized_edges':
                                    audit_localized_edges(graph, audit, mixed_graph, mixed_audit, gt, subtypes)}
        print(f'{args.split}/{name}: compared both fixed checkpoints', flush=True)

    metrics = {'models': {mode: {'weights': str(weights[mode]), 'per_image': per_image,
                                 **{field: visible_metrics(per_image, field) for field in ('visible_boxes', 'visible_edges')},
                                 **{field: summarize({n: r[field] for n, r in per_image.items()})
                                    for field in ('all_edges', 'door_edges', 'all_passage_edges')}}
                          for mode, per_image in results.items()}}
    if args.room_audit:
        metrics['room_audit'] = summarize_room_audit(room_audit)
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--split', choices=('val', 'test'), default='val',
                        help='test requires its own reference packet; use for secondary evaluation only')
    parser.add_argument('--reference', type=Path, help='review outcomes TSV; without it, only render the reference packet')
    parser.add_argument('--room-audit', action='store_true', help='also replace room predictions with labels for the filtered model')
    parser.add_argument('--filtered-weights', type=Path, default=FILTERED)
    parser.add_argument('--images', type=Path, default=Path('data/all-images'))
    parser.add_argument('--graphs', type=Path, default=Path('data/graphml'))
    parser.add_argument('--device', default='0')
    args = parser.parse_args(argv)
    if args.room_audit and args.reference is None:
        parser.error('--room-audit requires --reference')
    manifest = read_manifest(ROOM_RUN / 'data')
    if manifest['mode'] != 'by-verification' or manifest['imgsz'] != SIZE:
        raise ValueError('Expected the 1024 px by-verification manifest')
    plans = plan_data(manifest['samples'][args.split], args)
    packet = reference_packet(plans, ROOM_RUN / 'data/splits.json', args.graphs, args.images, split=args.split)
    if args.reference is None:
        args.out.mkdir(parents=True)
        render_packet(args.out, packet, args.images, blind=True)
        write_json(args.out / 'packet.json', packet)
        return
    if read_json(args.reference.parent / 'packet.json') != packet:
        raise ValueError(f'Reference packet does not match the {args.split} annotations')
    reference, review = defaultdict(dict), []
    for row, tile, subtype in sheet_outcomes(packet, read_decisions(args.reference)):
        reference[row['plan']][row['node']] = subtype
        review.append({**row, 'tile': tile, 'subtype': subtype})
    if not any(r['subtype'] == 'varco' for r in review):
        raise ValueError(f'No visible openings in the {args.split} reference')
    args.out.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out / 'metrics.json'
    if metrics_path.exists():
        raise FileExistsError(metrics_path)
    write_json(metrics_path, {
        'split': args.split, 'n_plans': len(plans), 'manifest': packet['manifest'], 'annotation_graphs': str(args.graphs),
        'reference': str(args.reference), 'reference_counts': dict(Counter(r['subtype'] for r in review)),
        'review': review, 'node_confidence': OVERLAY_CONF, 'endpoint_iou': IOU, 'settings': SETTINGS,
        **compare(plans, reference, args),
    })


if __name__ == '__main__':
    main()
