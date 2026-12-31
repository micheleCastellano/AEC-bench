"""Train and evaluate a YOLO detector for the 11 AEC-bench room classes."""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from aec2graph.constants import ITEM_LABELS, NODE_LABELS, ROOM_LABELS
from aec2graph.graphml import read_graphml
from aec2graph.metrics import GraphEvaluator
from aec2graph.preprocess import SPLITS, find_pairs, letterbox, load_rgb, split_images
from aec2graph.visualize import draw_graph
from methods.modpipe.yolo import IOU, NMS_IOU, OVERLAY_CONF, PRED_CONF, train_detector, write_json

SEED = 42
HOLDOUT = 0.15
DEFAULT_STATUS = Path('doc/other/status.csv')
ROOM_IDS = {name: i for i, name in enumerate(ROOM_LABELS)}
ITEM_IDS = {name: i for i, name in enumerate(ITEM_LABELS)}


def read_verification(path):
    status = {}
    with path.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            name, checked = row['immagine'], row['controllato'].strip().lower()
            if name in status or checked not in ('true', 'false', ''):
                raise ValueError(f'{path}: duplicate image or invalid verification status: {row}')
            status[name] = checked == 'true'
    return status


def assign_splits(names, status, mode):
    if mode == 'current':
        return split_images(names, HOLDOUT, HOLDOUT, SEED)

    assignment = {}
    for checked in (True, False):
        group = sorted(name for name in names if status[name] == checked)
        holdout = round(HOLDOUT * len(group))
        if not holdout:
            raise ValueError(f'Not enough images for validation and test: verified={checked}, n={len(group)}')
        random.Random(SEED).shuffle(group)
        for i, name in enumerate(group):
            assignment[name] = 'test' if i < holdout else 'val' if i < 2 * holdout else 'train'
    return assignment


def export_labels(graph_path, image, scale, size, label_path):
    export_groups(graph_path, image.size, scale, size, [(ROOM_IDS, label_path)])


def export_groups(graph_path, image_size, scale, size, groups):
    boxes, names, _ = read_graphml(graph_path)
    unknown = set(names) - set(NODE_LABELS)
    if unknown:
        raise ValueError(f'{graph_path}: unknown labels: {sorted(unknown)}')
    for class_ids, path in groups:
        lines = []
        for box, name in zip(boxes, names):
            if name not in class_ids:
                continue
            x1, y1, x2, y2 = np.clip(box, 0, image_size * 2) * (scale / size)
            if not np.isfinite(box).all() or x2 <= x1 or y2 <= y1:
                raise ValueError(f'{graph_path}: invalid {name} bounding box: {box}')
            coords = ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
            lines.append(f'{class_ids[name]} ' + ' '.join(f'{v:.10f}' for v in coords) + '\n')
        path.write_text(''.join(lines), encoding='ascii')


def prepare(images, graphs, status_path, out, mode, size, *, items_out=None):
    pairs = find_pairs(images, graphs)
    names = [Path(path).name for path in pairs]
    status = read_verification(status_path)
    if missing := sorted(set(names) - status.keys()):
        raise ValueError(f'{status_path}: missing verification status for {missing}')
    assignment = assign_splits(names, status, mode)
    samples = {split: [] for split in SPLITS}
    groups = [(out, ROOM_LABELS, ROOM_IDS)]
    if items_out is not None:
        groups.append((items_out, ITEM_LABELS, ITEM_IDS))
        if set(assignment.values()) != set(SPLITS):
            raise ValueError('ModPipe requires nonempty train, validation and test splits')
    for root, _, _ in groups:
        root.mkdir(parents=True)
        for split in SPLITS:
            (root / 'images' / split).mkdir(parents=True)
            (root / 'labels' / split).mkdir(parents=True)
    for path, graph in pairs.items():
        original = Path(path).name
        stem = Path(original).stem
        split = assignment[original]
        samples[split].append({'image': f'{stem}.png', 'original': original, 'verified': status[original]})
        image = load_rgb(path)
        canvas, scale = letterbox(image, size)
        export_groups(graph, image.size, scale, size,
                      [(ids, root / 'labels' / split / f'{stem}.txt') for root, _, ids in groups])
        for root, _, _ in groups:
            canvas.save(root / 'images' / split / f'{stem}.png')

    data = {split: f'images/{split}' for split in SPLITS}
    manifest = {'mode': mode, 'seed': SEED, 'imgsz': size, 'samples': samples}
    for root, classes, _ in groups:
        (root / 'data.yaml').write_text(yaml.safe_dump({**data, 'names': classes}), encoding='utf-8')
        write_json(root / 'splits.json', manifest)
    for split, plans in samples.items():
        n_verified = sum(plan['verified'] for plan in plans)
        print(f'{split}: {len(plans)} images ({n_verified} verified, {len(plans) - n_verified} unverified)')
    return manifest


def read_manifest(dataset):
    return json.loads((dataset / 'splits.json').read_text(encoding='utf-8'))


def train(args):
    manifest = read_manifest(args.dataset)
    return train_detector(args.dataset / 'data.yaml', args.out, model=args.model, imgsz=manifest['imgsz'],
                          epochs=args.epochs, batch=args.batch, device=args.device, workers=args.workers,
                          seed=manifest['seed'])


def read_ground_truth(path, size):
    rows = np.array([line.split() for line in path.read_text(encoding='ascii').splitlines()],
                    dtype=float).reshape(-1, 5)
    centers, half_sizes = rows[:, 1:3] * size, rows[:, 3:5] * (size / 2)
    return {'boxes': np.column_stack((centers - half_sizes, centers + half_sizes)),
            'labels': rows[:, 0].astype(int) + 1, 'edges': []}


def save_overlay(image_path, gt, pred, out, title):
    image = load_rgb(image_path)
    keep = pred['scores'] >= OVERLAY_CONF
    visible = {key: pred[key][keep] for key in ('boxes', 'labels', 'scores')}
    left = draw_graph(image, gt, ROOM_LABELS, ROOM_LABELS, [], show_scores=False)
    right = draw_graph(image, {**visible, 'edges': []}, ROOM_LABELS, ROOM_LABELS, [])
    panel = Image.new('RGB', (2 * image.width, image.height + 24), 'white')
    panel.paste(left, (0, 24))
    panel.paste(right, (image.width, 24))
    draw = ImageDraw.Draw(panel)
    draw.text((6, 5), 'Ground truth', fill='black')
    draw.text((image.width + 6, 5), f'{title} (conf >= {OVERLAY_CONF})', fill='black')
    panel.save(out / image_path.name)


def evaluate_predictions(dataset, out, manifest, predictions, *, overlay_title='YOLO'):
    pending = {sample['image']: sample for sample in manifest['samples']['test']}
    groups = ['all', 'verified', 'unverified'] if manifest['mode'] == 'by-verification' else ['all']
    evaluators = {group: GraphEvaluator(ROOM_LABELS, ROOM_LABELS, [], IOU) for group in groups}
    overlays = out / 'overlays'
    overlays.mkdir(parents=True)
    for name, prediction in predictions:
        if name not in pending:
            raise ValueError(f'Unexpected or duplicate test prediction: {name}')
        sample = pending.pop(name)
        gt = read_ground_truth(dataset / 'labels' / 'test' / Path(name).with_suffix('.txt'), manifest['imgsz'])
        pred = {**prediction, 'edges': [], 'edge_scores': []}
        evaluators['all'].add(pred, gt)
        if manifest['mode'] == 'by-verification':
            evaluators['verified' if sample['verified'] else 'unverified'].add(pred, gt)
        save_overlay(dataset / 'images' / 'test' / name, gt, pred, overlays, overlay_title)
    if pending:
        raise ValueError(f'Missing test predictions: {sorted(pending)}')

    metrics = {}
    for group, evaluator in evaluators.items():
        summary = evaluator.summarize()
        ap = {name: summary[f'AP_node/{name}'] for name in ROOM_LABELS}
        metrics[group] = {'n_images': evaluator.n_graphs,
                          'room_AP': finite_or_none(summary['room_AP']),
                          'room_mAP': finite_or_none(summary['room_mAP']),
                          'AP_by_class': {name: finite_or_none(value) for name, value in ap.items()}}
    return metrics


def finite_or_none(value):
    return float(value) if np.isfinite(value) else None


def evaluate(args):
    from ultralytics import YOLO, __version__

    manifest = read_manifest(args.dataset)
    if args.out.exists():
        raise FileExistsError(args.out)
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    model = YOLO(str(args.weights), task='detect')
    if model.names != dict(enumerate(ROOM_LABELS)):
        raise ValueError('Checkpoint class names/order do not match the AEC-bench room classes')
    results = model.predict(source=str(args.dataset / 'images' / 'test'), imgsz=manifest['imgsz'],
                            device=args.device, conf=PRED_CONF, iou=NMS_IOU, stream=True, verbose=False)
    predictions = ((Path(result.path).name, {'boxes': result.boxes.xyxy.cpu().numpy(),
                    'labels': result.boxes.cls.cpu().numpy().astype(int) + 1,
                    'scores': result.boxes.conf.cpu().numpy()}) for result in results)
    metrics = evaluate_predictions(args.dataset, args.out, manifest, predictions)
    report = {'split': manifest['mode'], 'weights': str(args.weights), 'ultralytics': __version__,
              'iou': IOU, 'min_confidence': PRED_CONF, 'nms_iou': NMS_IOU, 'overlay_confidence': OVERLAY_CONF,
              'test': metrics}
    write_json(args.out / 'metrics.json', report)
    print(json.dumps(report, indent=2, allow_nan=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--images', type=Path, default=Path('data/all-images'))
    prep.add_argument('--graphs', type=Path, default=Path('data/graphml'))
    prep.add_argument('--status', type=Path, default=DEFAULT_STATUS)
    prep.add_argument('--split', choices=('current', 'by-verification'), required=True)
    prep.add_argument('--imgsz', type=int, default=1024)
    training = commands.add_parser('train')
    training.add_argument('--model', default='yolo11s.pt')
    training.add_argument('--epochs', type=int, default=100)
    training.add_argument('--batch', type=int, default=8)
    training.add_argument('--workers', type=int, default=4)
    evaluation = commands.add_parser('evaluate')
    evaluation.add_argument('--weights', type=Path, required=True)
    for command in (prep, training, evaluation):
        command.add_argument('--out', type=Path, required=True, help='new output directory')
    for command in (training, evaluation):
        command.add_argument('--dataset', type=Path, required=True, help='directory created by prepare')
        command.add_argument('--device', default='0')
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        if args.imgsz < 32 or args.imgsz % 32:
            prep.error('--imgsz must be a positive multiple of 32')
        prepare(args.images, args.graphs, args.status, args.out, args.split, args.imgsz)
    elif args.command == 'train':
        train(args)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
