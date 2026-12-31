"""Compare joint and separate YOLO11s detectors on the same whole floor plans."""

import argparse
import shutil
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import yaml

from aec2graph.constants import ITEM_LABELS, NODE_LABELS, ROOM_LABELS
from aec2graph.metrics import GraphEvaluator, match_detections
from aec2graph.preprocess import SPLITS, load_rgb
from experiments.yolo_items import MAX_DET, SIZE, SMALL_SIDE, graph, matched_targets, read_json
from experiments.yolo_rooms import (
    IOU,
    OVERLAY_CONF,
    finite_or_none,
    read_ground_truth,
    read_manifest,
    train,
    write_json,
)
from methods.modpipe.yolo import NMS_IOU, PRED_CONF, infer, load_model

ROOM_RUN = Path('output/yolo-rooms/by-verification/20261228-100044-403')
ITEM_RUN = Path('output/yolo-items/by-verification/20261230-114024-601')
GROUPS = {'rooms': ROOM_LABELS, 'items': ITEM_LABELS}
ROOM_COUNT = len(ROOM_LABELS)
OPENINGS = ('Doors', 'Window', 'OpenSpace')
WARMUP = 3
REPEATS = 3


def label_rows(path, n_classes, offset=0):
    rows = []
    for line in path.read_text(encoding='ascii').splitlines():
        label, *coords = line.split()
        if not 0 <= int(label) < n_classes or len(coords) != 4:
            raise ValueError(f'{path}: invalid YOLO label row {line!r}')
        rows.append(f'{int(label) + offset} {" ".join(coords)}\n')
    return rows


def prepare(args):
    manifest = read_manifest(args.rooms)
    items = read_json(args.items / 'items.json')
    if (manifest['mode'] != 'by-verification' or set(manifest['samples']) != set(SPLITS)
            or set(items['plans']) != set(SPLITS) or manifest['imgsz'] != SIZE
            or items['imgsz'] != SIZE or items['seed'] != manifest['seed']):
        raise ValueError('The baseline datasets must share the by-verification split, image size and seed')
    for root, classes in ((args.rooms, ROOM_LABELS), (args.items / 'full', ITEM_LABELS)):
        if yaml.safe_load((root / 'data.yaml').read_text(encoding='utf-8'))['names'] != classes:
            raise ValueError(f'{root}: unexpected class order')

    args.out.mkdir(parents=True)
    metadata = {}
    seen = set()
    for split in SPLITS:
        image_dir = args.out / 'images' / split
        label_dir = args.out / 'labels' / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        samples = manifest['samples'][split]
        if len(samples) != len(items['plans'][split]):
            raise ValueError(f'{split}: datasets have different sample counts')
        metadata[split] = {}
        n_rooms = n_items = 0
        for sample in samples:
            name, original = sample['image'], sample['original']
            if (name in seen or Path(name).name != name or Path(original).name != original
                    or Path(original).with_suffix('.png').name != name
                    or name not in items['plans'][split] or items['plans'][split][name]['original'] != original):
                raise ValueError(f'{split}: duplicate or mismatched plan {original!r} ({name!r})')
            seen.add(name)
            room_img = args.rooms / 'images' / split / name
            item_img = args.items / 'full/images' / split / name
            if room_img.read_bytes() != item_img.read_bytes():
                raise ValueError(f'{split}/{name}: the baseline input images differ')
            label = Path(name).with_suffix('.txt')
            rooms = label_rows(args.rooms / 'labels' / split / label, ROOM_COUNT)
            objects = label_rows(args.items / 'full/labels' / split / label, len(ITEM_LABELS), ROOM_COUNT)
            shutil.copyfile(room_img, image_dir / name)
            (label_dir / label).write_text(''.join(rooms + objects), encoding='ascii')
            item_plan = items['plans'][split][name]
            metadata[split][name] = [side * item_plan['scale'] for side in item_plan['size']]
            n_rooms += len(rooms)
            n_items += len(objects)
        print(f'{split}: {len(samples)} plans, {n_rooms} rooms, {n_items} items', flush=True)

    config = {split: f'images/{split}' for split in SPLITS}
    (args.out / 'data.yaml').write_text(yaml.safe_dump({**config, 'names': NODE_LABELS}), encoding='utf-8')
    write_json(args.out / 'splits.json', manifest)
    write_json(args.out / 'provenance.json', {'room_data': str(args.rooms), 'item_data': str(args.items),
                                            'content_sizes': metadata})


def select_nodes(nodes, mask, offset=0):
    return graph(nodes['boxes'][mask], nodes['labels'][mask] - offset,
                 nodes['scores'][mask] if len(nodes['scores']) else ())


def group_nodes(nodes, group):
    rooms = nodes['labels'] <= ROOM_COUNT
    return select_nodes(nodes, rooms if group == 'rooms' else ~rooms, 0 if group == 'rooms' else ROOM_COUNT)


def limit_predictions(nodes):
    keep = np.argsort(-nodes['scores'], kind='stable')[:MAX_DET]
    return select_nodes(nodes, keep)


def clip_predictions(nodes, size):
    boxes = np.clip(nodes['boxes'], 0, size * 2)
    return select_nodes({**nodes, 'boxes': boxes}, np.all(boxes[:, 2:] > boxes[:, :2], axis=1))


def detection_summary(targets, predictions, group):
    classes = GROUPS[group]
    evaluator = GraphEvaluator(classes, [], [], IOU)
    openings = {name: {'matched_with_type': 0, 'unmatched_predictions': 0} for name in OPENINGS} if group == 'items' else {}
    small_total = small_matched = 0
    for name, target in targets.items():
        gt = group_nodes(target, group)
        pred = predictions[name]
        evaluator.add(pred, gt)
        if group == 'items':
            small = np.min(gt['boxes'][:, 2:] - gt['boxes'][:, :2], axis=1) < SMALL_SIDE
            small_total += int(small.sum())
            small_matched += int((small & matched_targets(pred, gt)).sum())
            for label, counts in openings.items():
                i = classes.index(label) + 1
                keep = (pred['scores'] >= OVERLAY_CONF) & (pred['labels'] == i)
                matched = match_detections(pred['boxes'][keep], pred['scores'][keep],
                                           gt['boxes'][gt['labels'] == i], IOU)
                counts['matched_with_type'] += int(matched.sum())
                counts['unmatched_predictions'] += int(len(matched) - matched.sum())
    raw = evaluator.summarize()
    result = {'AP50_agnostic': finite_or_none(raw['item_AP']), 'mAP50': finite_or_none(raw['item_mAP']),
              'classes': {c: {'annotated': evaluator.det[i]['n_gt'], 'AP50': finite_or_none(raw[f'AP_node/{c}'])}
                          for i, c in enumerate(classes, 1)}}
    if group == 'items':
        result['openings_at_0.25'] = openings
        result['small_recall_at_0.25'] = {'min_side_below_px_at_1024': SMALL_SIDE, 'annotated': small_total,
                                         'matched': small_matched,
                                         'recall': small_matched / small_total if small_total else None}
    return result


def evaluate(args):
    import torch
    from ultralytics import __version__

    manifest = read_manifest(args.dataset)
    sizes = read_json(args.dataset / 'provenance.json')['content_sizes'][args.split]
    samples = manifest['samples'][args.split]
    image_dir = args.dataset / 'images' / args.split
    label_dir = args.dataset / 'labels' / args.split
    weights = {'joint': args.joint_weights, 'rooms': args.room_weights, 'items': args.item_weights}
    models = {k: load_model(p, NODE_LABELS if k == 'joint' else GROUPS[k]) for k, p in weights.items()}
    if args.device != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError(f'CUDA device {args.device!r} requested but CUDA is unavailable')

    paths = {s['image']: image_dir / s['image'] for s in samples}
    if not paths or len(paths) != len(samples) or paths.keys() != sizes.keys():
        raise ValueError(f'{args.split}: expected a nonempty split matching the dataset provenance')
    targets = {name: {**read_ground_truth(label_dir / Path(name).with_suffix('.txt'), SIZE), 'scores': np.empty(0)}
               for name in paths}
    args.out.mkdir(parents=True)
    warmup_image = load_rgb(next(iter(paths.values())))
    for _ in range(WARMUP):
        for k, model in models.items():
            infer(model, warmup_image, args.device, 2 * MAX_DET if k == 'joint' else MAX_DET)

    architectures = ('joint', 'separate')
    measured = {arch: [] for arch in architectures}
    predictions = {arch: {group: {} for group in GROUPS} for arch in architectures}
    cap_hits = {'joint_before_group_cap': 0, **{k: 0 for k in GROUPS}}
    for n, (name, path) in enumerate(paths.items()):
        image = load_rgb(path)
        for repeat in range(REPEATS):
            order = architectures if (repeat + n) % 2 == 0 else architectures[::-1]
            for arch in order:
                start = perf_counter()
                if arch == 'joint':
                    raw = infer(models['joint'], image, args.device, 2 * MAX_DET)
                    clipped = clip_predictions(raw, sizes[name])
                    groups = {k: limit_predictions(group_nodes(clipped, k)) for k in GROUPS}
                    if repeat == 0:
                        cap_hits['joint_before_group_cap'] += int(len(raw['labels']) == 2 * MAX_DET)
                else:
                    groups = {}
                    for k in GROUPS:
                        raw = infer(models[k], image, args.device, MAX_DET)
                        groups[k] = clip_predictions(raw, sizes[name])
                        if repeat == 0:
                            cap_hits[k] += int(len(raw['labels']) == MAX_DET)
                measured[arch].append((perf_counter() - start) * 1000)
                if repeat == 0:
                    for k, pred in groups.items():
                        predictions[arch][k][name] = pred

    latency = {arch: {'ms_p50': median(times), 'ms_p90': float(np.percentile(times, 90)), 'samples': len(times)}
               for arch, times in measured.items()}
    report = {'split': args.split, 'n_plans': len(paths), 'weights': {k: str(v) for k, v in weights.items()},
              'ultralytics': __version__, 'device': args.device, 'imgsz': SIZE, 'iou': IOU, 'nms_iou': NMS_IOU,
              'min_confidence': PRED_CONF, 'max_detections_per_group': MAX_DET, 'cap_hits': cap_hits,
              'latency': {'warmup_per_model': WARMUP, 'repeats_per_image': REPEATS, **latency},
              **{arch: {k: detection_summary(targets, predictions[arch][k], k) for k in GROUPS}
                 for arch in architectures}}
    write_json(args.out / 'metrics.json', report)
    write_json(args.out / 'predictions.json',
               {arch: {k: {name: {f: p[f].tolist() for f in ('boxes', 'labels', 'scores')} for name, p in maps.items()}
                       for k, maps in groups.items()} for arch, groups in predictions.items()})
    for arch in architectures:
        print(arch, {k: report[arch][k]['mAP50'] for k in GROUPS}, latency[arch])
    print(f'Metrics and predictions: {args.out}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--rooms', type=Path, default=ROOM_RUN / 'data')
    prep.add_argument('--items', type=Path, default=ITEM_RUN / 'data')
    training = commands.add_parser('train')
    training.add_argument('--model', type=Path, default=Path('yolo11s.pt'))
    training.add_argument('--epochs', type=int, default=100)
    training.add_argument('--batch', type=int, default=8)
    training.add_argument('--workers', type=int, default=4)
    testing = commands.add_parser('evaluate')
    testing.add_argument('--joint-weights', type=Path, required=True)
    testing.add_argument('--room-weights', type=Path, default=ROOM_RUN / 'train/weights/best.pt')
    testing.add_argument('--item-weights', type=Path, default=ITEM_RUN / 'train-full-attempt-1/weights/best.pt')
    testing.add_argument('--split', choices=('val', 'test'), default='test')
    for command in (prep, training, testing):
        command.add_argument('--out', type=Path, required=True, help='new output directory')
    for command in (training, testing):
        command.add_argument('--dataset', type=Path, required=True)
        command.add_argument('--device', default='0')
    args = parser.parse_args(argv)
    if args.command == 'train':
        if args.epochs < 1 or args.batch < 1 or args.workers < 0:
            training.error('epochs and batch must be positive; workers must be non-negative')
        if not args.model.is_file():
            training.error(f'local pretrained weights not found: {args.model}')
    {'prepare': prepare, 'train': train, 'evaluate': evaluate}[args.command](args)


if __name__ == '__main__':
    main()
