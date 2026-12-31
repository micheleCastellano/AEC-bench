"""Calibrate geometric edges on annotated validation boxes and compare graph pipelines on test."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from aec2graph.constants import EDGE_CLASSES, ITEM_LABELS, NODE_LABELS, ROOM_LABELS
from aec2graph.evaluate import load_predictions
from aec2graph.graphset import GraphSet
from aec2graph.pipeline import to_original
from aec2graph.preprocess import load_rgb
from experiments.yolo_items import SIZE, read_json
from experiments.yolo_joint import ROOM_RUN, load_model
from experiments.yolo_rooms import IOU, OVERLAY_CONF, read_manifest, write_json
from experiments.yolo_rooms_ocr import relabel
from methods.modpipe.metrics import edge_counts, load_target, map_nodes, plan_data, summarize  # noqa: F401 - historical experiment imports
from methods.modular import (
    APERTURE_MARGIN,
    CONNECTED,
    DOOR,
    PASSAGE,
    ROOM_FRACTION,
    ROOMS,
    WINDOW,
    WINDOW_WALL_GAP,
    WINDOW_WALL_MARGIN,
    build_graph,
    detect,
    detector_nodes,
    save_graph,
)

RF_DATA = Path('data/aec_graphs_yolo_by_verification')
RF_RESULTS = Path('results/relationformer/aecbench-yolo-by-verification')
JOINT_RESULTS = Path('output/yolo-joint/by-verification/20261230-154242-013/test')
ITEM_WEIGHTS = Path('output/yolo-items/by-verification/20261230-114024-601/train-full-attempt-1/weights/best.pt')
FRACTIONS = (0.50, 0.75, 0.90)
MARGINS = (4, 8, 12, 16, 24)
WINDOW_GAPS = (0.0, 0.05, 0.10, 0.20)


def structure(graph):
    labels = graph['labels']
    degree = Counter()
    issues = Counter({'invalid_edges': 0, 'unassigned_items': 0, 'items_with_multiple_rooms': 0,
                      'unconnected_doors': 0, 'doors_with_more_than_two_rooms': 0,
                      'passages_without_two_rooms': 0})
    for a, b, kind in graph['edges']:
        room, item = sorted((labels[a], labels[b]))
        if (room > ROOMS or item <= ROOMS or (kind == CONNECTED) != (item in (DOOR, PASSAGE))):
            issues['invalid_edges'] += 1
            continue
        degree[b if labels[a] <= ROOMS else a] += 1
    for i, label in enumerate(labels):
        if label == DOOR:
            issues['unconnected_doors'] += int(degree[i] == 0)
            issues['doors_with_more_than_two_rooms'] += int(degree[i] > 2)
        elif label == PASSAGE:
            issues['passages_without_two_rooms'] += int(degree[i] != 2)
        elif label > ROOMS:
            issues['unassigned_items'] += int(degree[i] == 0)
            issues['items_with_multiple_rooms'] += int(degree[i] > 1)
    return issues


def calibrate(plans):
    def sweep(kind, values, field):
        rows = []
        for value in values:
            per_image = {n: edge_counts(build_graph(gt, size, **{field: value})[0], gt, identity=True)
                         for n, (_, size, gt) in plans.items()}
            score = summarize(per_image)[kind]
            rows.append({field: value, **score})
        return rows

    contains = sweep('contains', FRACTIONS, 'room_fraction')
    connected = sweep('connected_to', MARGINS, 'aperture_margin')
    fraction = max(contains, key=lambda x: (x['f1'], x['precision'], x['room_fraction']))['room_fraction']
    margin = max(connected, key=lambda x: (x['f1'], x['precision'], -x['aperture_margin']))['aperture_margin']
    return {'room_fraction': fraction, 'aperture_margin': margin}, {'contains': contains, 'connected_to': connected}


def calibrate_windows(plans):
    rows = []
    for margin in MARGINS:
        for gap in WINDOW_GAPS:
            settings = {'window_wall_margin': margin, 'window_wall_gap': gap}
            per_image = {n: edge_counts(build_graph(gt, size, **settings)[0], gt, identity=True, node_class=WINDOW)
                         for n, (_, size, gt) in plans.items()}
            rows.append({**settings, **summarize(per_image)['contains']})
    best = max(rows, key=lambda x: (x['f1'], x['precision'], -x['window_wall_margin'], x['window_wall_gap']))
    settings = {k: best[k] for k in ('window_wall_margin', 'window_wall_gap')}
    return settings, rows


def validate_windows(plans, models, args, settings):
    variants = {'baseline': {}, 'window_wall': {}}
    for mode in ('oracle', 'separate'):
        for variant in variants.values():
            variant[mode] = {}
    for name, (path, size, gt) in plans.items():
        image = load_rgb(path)
        rooms, items, scale = detect(*models, image, args.device)
        for mode, nodes in (('oracle', gt), ('separate', detector_nodes(rooms, items, size, scale))):
            for variant, options in (('baseline', {}), ('window_wall', settings)):
                graph, audit = build_graph(nodes, size, **options)
                variants[variant][mode][name] = {
                    'edges': edge_counts(graph, gt, identity=mode == 'oracle'),
                    'window_edges': edge_counts(graph, gt, identity=mode == 'oracle', node_class=WINDOW),
                    'window_decisions': Counter(entry['reason'] for entry in audit if entry['label'] == 'Window'),
                }
                if variant == 'window_wall':
                    save_graph(args.out / variant / mode, name, image, graph, {'edges': audit})
        print(f'val/{name}: compared window ownership with annotated and predicted nodes', flush=True)

    return {variant: {mode: {
        'edges': summarize({name: row['edges'] for name, row in per_image.items()}),
        'window_contains': summarize({name: row['window_edges'] for name, row in per_image.items()})['contains'],
        'window_decisions': dict(sum((row['window_decisions'] for row in per_image.values()), Counter())),
        'per_image': per_image,
    } for mode, per_image in modes.items()} for variant, modes in variants.items()}


def gt_group(gt, scale, rooms):
    mask = (gt['labels'] <= ROOMS) == rooms
    return {'boxes': gt['boxes'][mask] * scale, 'labels': gt['labels'][mask] - (0 if rooms else ROOMS),
            'scores': gt['scores'][mask]}


def rf_graphs(plans):
    dataset = GraphSet(RF_DATA, 'test')
    if dataset.meta['node_classes'] != NODE_LABELS or dataset.meta['edge_classes'] != EDGE_CLASSES:
        raise ValueError('Relationformer has a different class ordering')
    preds = load_predictions(RF_RESULTS / 'predictions.npz', dataset)
    if {dataset.samples[i]['image'] for i in preds} != {path.name for path, _, _ in plans.values()}:
        raise ValueError('Relationformer predictions do not match the test image IDs')
    graphs = {}
    for i, pred in preds.items():
        sample = dataset.samples[i]
        original = to_original(pred, sample)
        keep = (pred['scores'] >= OVERLAY_CONF) & np.all(original['boxes'][:, 2:] > original['boxes'][:, :2], axis=1)
        remap = np.cumsum(keep) - 1
        edges = pred['edges']
        edge_keep = keep[edges[:, 0]] & keep[edges[:, 1]]
        selected = edges[edge_keep].copy()
        selected[:, :2] = remap[selected[:, :2]]
        graphs[sample['image']] = {**{k: original[k][keep] for k in ('boxes', 'labels', 'scores')},
                                   'edges': selected, 'edge_scores': pred['edge_scores'][edge_keep]}
    return graphs


def run_split(plans, models, args, settings, split):
    modes = ('oracle', 'predicted_rooms', 'predicted_items', 'separate') if split == 'val' else (
        'separate', 'separate_ocr_b', 'joint', 'joint_ocr_b', 'relationformer')
    per_variant = {mode: {} for mode in modes}
    structures = {mode: {} for mode in modes}
    if split == 'test':
        ocr = read_json(ROOM_RUN / 'test-ocr-b/audit.json')
        joint = read_json(JOINT_RESULTS / 'predictions.json')['joint']
        relationformer = rf_graphs(plans)
        if set(ocr) != set(joint['rooms']) or set(ocr) != set(joint['items']) or set(ocr) != set(plans):
            raise ValueError('Archived OCR and joint predictions do not match the test split')
    for name, (path, size, gt) in plans.items():
        image = load_rgb(path)
        rooms, items, scale = detect(*models, image, args.device)
        if split == 'val':
            truth_rooms, truth_items = (gt_group(gt, scale, room) for room in (True, False))
            inputs = {'predicted_rooms': (rooms, truth_items), 'predicted_items': (truth_rooms, items),
                      'separate': (rooms, items)}
        else:
            if ocr[name]['original'] != path.name:
                raise ValueError(f'{name}: OCR audit refers to a different original')
            texts = [{k: entry[k] for k in ('text', 'confidence', 'rotation', 'box')} for entry in ocr[name]['texts']]
            jr, ji = ({k: np.asarray(v) for k, v in joint[group][name].items()} for group in ('rooms', 'items'))
            for entry in (jr, ji):
                entry['boxes'] = entry['boxes'].reshape(-1, 4)
                entry['labels'] = entry['labels'].astype(int)
            rooms_ocr, separate_audit = relabel(rooms, texts, tie_by_score=True)
            joint_ocr, joint_audit = relabel(jr, texts, tie_by_score=True)
            inputs = {'separate': (rooms, items), 'separate_ocr_b': (rooms_ocr, items),
                      'joint': (jr, ji), 'joint_ocr_b': (joint_ocr, ji)}

        for mode in modes:
            if mode == 'oracle':
                graph, audit = build_graph(gt, size, **settings)
            elif mode == 'relationformer':
                graph, audit = relationformer[path.name], []
            else:
                graph, audit = build_graph(detector_nodes(*inputs[mode], size, scale), size, **settings)
            per_variant[mode][name] = edge_counts(graph, gt, identity=mode == 'oracle')
            structures[mode][name] = structure(graph)
            if mode in ('oracle', 'separate', 'separate_ocr_b', 'joint', 'joint_ocr_b', 'relationformer'):
                decisions = {'edges': audit}
                if mode.endswith('_ocr_b'):
                    decisions['ocr'] = separate_audit if mode == 'separate_ocr_b' else joint_audit
                save_graph(args.out / split / mode, name, image, graph, decisions)
        print(f'{split}/{name}: ' + ', '.join(f'{mode} {sum(v["true_positive"] for v in per_variant[mode][name].values())}'
                                              for mode in modes), flush=True)
    return {mode: {'edges': summarize(per_variant[mode]),
                   'structure': {k: sum(row[k] for row in structures[mode].values())
                                 for k in next(iter(structures[mode].values()))},
                   'per_image': {n: {**per_variant[mode][n], 'structure': structures[mode][n]} for n in plans}}
            for mode in modes}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--images', type=Path, default=Path('data/all-images'))
    parser.add_argument('--graphs', type=Path, default=Path('data/graphml'))
    parser.add_argument('--device', default='0')
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--calibrate-only', action='store_true')
    options.add_argument('--window-validation', action='store_true', help='evaluate the window wall rule on val only')
    args = parser.parse_args(argv)
    manifest = read_manifest(ROOM_RUN / 'data')
    if manifest['mode'] != 'by-verification' or manifest['imgsz'] != SIZE:
        raise ValueError('Expected the 1024 px by-verification manifest')
    args.out.mkdir(parents=True)
    validation = plan_data(manifest['samples']['val'], args)
    if args.window_validation:
        settings, sweep = calibrate_windows(validation)
        print(f'Validation-selected window settings: {settings}', flush=True)
        if settings != {'window_wall_margin': WINDOW_WALL_MARGIN, 'window_wall_gap': WINDOW_WALL_GAP}:
            raise ValueError('Validation settings differ from CLI defaults; review the window calibration')
        models = (load_model(ROOM_RUN / 'train/weights/best.pt', ROOM_LABELS), load_model(ITEM_WEIGHTS, ITEM_LABELS))
        report = {'split': 'val', 'n_plans': len(validation), 'settings': settings, 'validation_sweep': sweep,
                  'manifest': str(ROOM_RUN / 'data/splits.json'), 'annotation_graphs': str(args.graphs),
                  'node_confidence': OVERLAY_CONF, 'endpoint_iou': IOU,
                  **validate_windows(validation, models, args, settings)}
        write_json(args.out / 'metrics.json', report)
        return
    settings, sweep = calibrate(validation)
    report = {'manifest': str(ROOM_RUN / 'data/splits.json'), 'annotation_graphs': str(args.graphs),
              'node_confidence': OVERLAY_CONF, 'endpoint_iou': IOU, 'settings': settings, 'validation_sweep': sweep}
    write_json(args.out / 'calibration.json', report)
    print(f'Validation-selected settings: {settings}', flush=True)
    if args.calibrate_only:
        return
    if settings != {'room_fraction': ROOM_FRACTION, 'aperture_margin': APERTURE_MARGIN}:
        raise ValueError('Validation settings differ from CLI defaults; review the calibration before evaluating test')
    models = (load_model(ROOM_RUN / 'train/weights/best.pt', ROOM_LABELS), load_model(ITEM_WEIGHTS, ITEM_LABELS))
    report['validation'] = run_split(validation, models, args, settings, 'val')
    write_json(args.out / 'validation-metrics.json', report)
    report['test'] = run_split(plan_data(manifest['samples']['test'], args), models, args, settings, 'test')
    write_json(args.out / 'metrics.json', report)


if __name__ == '__main__':
    main()
