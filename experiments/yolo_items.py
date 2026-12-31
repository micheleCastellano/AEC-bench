"""Compare YOLO11s item detection on whole floor plans and on annotated room crops."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from aec2graph.constants import ITEM_LABELS, NODE_LABELS, ROOM_LABELS
from aec2graph.graphml import read_graphml
from aec2graph.metrics import GraphEvaluator, box_iou
from aec2graph.preprocess import SPLITS, letterbox, load_rgb
from aec2graph.visualize import draw_graph
from experiments.yolo_rooms import IOU, NMS_IOU, OVERLAY_CONF, PRED_CONF, finite_or_none, write_json
from methods.modpipe.yolo import MAX_DET, SIZE, graph, train_detector

SPLIT_MANIFEST = Path('output/yolo-rooms/by-verification/20261228-100044-403/data/splits.json')
MODES = ('full', 'crops')
MARGIN = 32
MIN_CROP_FRACTION = 0.5
SMALL_SIDE = 16
ITEM_IDS = {name: i + 1 for i, name in enumerate(ITEM_LABELS)}
OUTSIDE = 'NotFullyVisibleInCrops'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def crop_bounds(rooms, size):
    limit = np.array(size * 2)
    margin = MARGIN * max(size) / SIZE
    expanded = rooms + [-margin, -margin, margin, margin]
    expanded[:, :2] = np.floor(expanded[:, :2])
    expanded[:, 2:] = np.ceil(expanded[:, 2:])
    return np.unique(np.clip(expanded, 0, limit).astype(int), axis=0)


def crop_targets(boxes, bounds):
    offset = np.tile(bounds[:2], 2)
    clipped = np.clip(boxes - offset, 0, np.tile(bounds[2:] - bounds[:2], 2))
    fraction = np.prod(clipped[:, 2:] - clipped[:, :2], axis=1) / np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    fully_visible = ((boxes[:, :2] >= bounds[:2]) & (boxes[:, 2:] <= bounds[2:])).all(axis=1)
    return clipped, fraction >= MIN_CROP_FRACTION, fully_visible


def export_sample(root, split, name, image, boxes, labels):
    canvas, scale = letterbox(image, SIZE)
    canvas.save(root / 'images' / split / name)
    norm = boxes * (scale / SIZE)
    coords = np.column_stack(((norm[:, :2] + norm[:, 2:]) / 2, norm[:, 2:] - norm[:, :2]))
    rows = (f'{label - 1} ' + ' '.join(f'{v:.10f}' for v in box) + '\n' for label, box in zip(labels, coords))
    (root / 'labels' / split / Path(name).with_suffix('.txt')).write_text(''.join(rows), encoding='ascii')
    return scale


def read_plan(graph, image):
    boxes, names, _ = read_graphml(graph)
    if unknown := set(names) - set(NODE_LABELS):
        raise ValueError(f'{graph}: unknown classes {sorted(unknown)}')
    clipped = np.clip(boxes, 0, image.size * 2)
    if not np.isfinite(boxes).all() or np.any(clipped[:, 2:] <= clipped[:, :2]):
        raise ValueError(f'{graph}: non-finite or degenerate annotation box')
    room_mask = np.isin(names, ROOM_LABELS)
    return clipped[room_mask], clipped[~room_mask], np.array([ITEM_IDS[c] for c in names if c in ITEM_IDS], dtype=int)


def prepare(args):
    manifest = read_json(args.split_manifest)
    if manifest['mode'] != 'by-verification' or set(manifest['samples']) != set(SPLITS):
        raise ValueError(f'{args.split_manifest}: expected a by-verification manifest with train, val and test')
    all_samples = [s for split in SPLITS for s in manifest['samples'][split]]
    for field in ('original', 'image'):
        values = [s[field] for s in all_samples]
        if len(values) != len(set(values)) or any(Path(v).name != v for v in values):
            raise ValueError(f'{args.split_manifest}: duplicate identifier or invalid filename in {field}')
    if any(Path(s['original']).with_suffix('.png').name != s['image'] for s in all_samples):
        raise ValueError(f'{args.split_manifest}: names of originals and exports do not agree')

    args.out.mkdir(parents=True)
    for mode in MODES:
        root = args.out / mode
        for split in SPLITS:
            (root / 'images' / split).mkdir(parents=True)
            (root / 'labels' / split).mkdir(parents=True)
        config = {split: f'images/{split}' for split in SPLITS}
        (root / 'data.yaml').write_text(yaml.safe_dump({**config, 'names': ITEM_LABELS}), encoding='utf-8')

    plans = {}
    for split in SPLITS:
        plans[split] = {}
        counts = Counter()
        for sample in manifest['samples'][split]:
            name = sample['image']
            image = load_rgb(args.images / sample['original'])
            rooms, boxes, labels = read_plan(args.graphs / Path(name).with_suffix('.graphml'), image)
            scale = export_sample(args.out / 'full', split, name, image, boxes, labels)
            visible = np.zeros(len(labels), dtype=bool)
            crops = {}
            for i, bounds in enumerate(crop_bounds(rooms, image.size)):
                crop_name = f'{Path(name).stem}--room-{i:03d}.png'
                clipped, keep, fully_visible = crop_targets(boxes, bounds)
                visible |= fully_visible
                crop_scale = export_sample(args.out / 'crops', split, crop_name, image.crop(tuple(bounds)),
                                           clipped[keep], labels[keep])
                crops[crop_name] = {'bounds': bounds.tolist(), 'scale': crop_scale}
                counts['crop_instances'] += int(keep.sum())
            plans[split][name] = {'original': sample['original'], 'size': list(image.size), 'scale': scale,
                                  'boxes': boxes.tolist(), 'labels': labels.tolist(), 'visible': visible.tolist(),
                                  'crops': crops}
            counts['crops'] += len(crops)
            counts['items'] += len(labels)
            counts['visible'] += int(visible.sum())
        if not counts['crops']:
            raise ValueError(f'{split}: no room crops available')
        print(f'{split}: {len(plans[split])} plans, {counts["crops"]} crops, '
              f'{counts["visible"]}/{counts["items"]} items fully visible, {counts["crop_instances"]} crop labels')

    write_json(args.out / 'items.json', {'split_manifest': str(args.split_manifest), 'seed': manifest['seed'],
                                        'imgsz': SIZE, 'margin_at_1024': MARGIN,
                                        'min_crop_label_fraction': MIN_CROP_FRACTION, 'plans': plans})


def train(args):
    metadata = read_json(args.dataset / 'items.json')
    if not args.model.is_file():
        raise FileNotFoundError(args.model)
    train_detector(args.dataset / args.mode / 'data.yaml', args.out, model=args.model, imgsz=metadata['imgsz'],
                   epochs=args.epochs, batch=args.batch, device=args.device, workers=args.workers, seed=metadata['seed'])


def unletterbox(boxes, bounds, scale):
    bounds = np.asarray(bounds)
    offset = np.tile(bounds[:2], 2)
    return np.clip(np.asarray(boxes, dtype=float).reshape(-1, 4) / scale + offset, offset,
                   np.tile(bounds[2:], 2))


def merge_predictions(parts, mode):
    from torch import as_tensor
    from torchvision.ops import batched_nms

    if not parts:
        return graph()
    boxes, labels, scores = (np.concatenate([p[k] for p in parts]) for k in ('boxes', 'labels', 'scores'))
    keep = np.flatnonzero(np.all(boxes[:, 2:] > boxes[:, :2], axis=1))
    if mode == 'crops' and len(keep):
        idx = batched_nms(as_tensor(boxes[keep]), as_tensor(scores[keep]), as_tensor(labels[keep]), NMS_IOU)
        keep = keep[idx.numpy()[:MAX_DET]]
    return graph(boxes[keep], labels[keep], scores[keep])


def predict(dataset, plans, mode, weights, device, size):
    from ultralytics import YOLO

    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = YOLO(str(weights), task='detect')
    if model.names != dict(enumerate(ITEM_LABELS)):
        raise ValueError(f'{weights}: class names do not match AEC-bench items')
    expected = {}
    parts = {name: [] for name in plans}
    for name, plan in plans.items():
        if mode == 'full':
            expected[name] = (name, [0, 0, *plan['size']], plan['scale'])
        else:
            expected.update({crop: (name, info['bounds'], info['scale']) for crop, info in plan['crops'].items()})
    results = model.predict(source=str(dataset / mode / 'images/test'), imgsz=size, device=device,
                            conf=PRED_CONF, iou=NMS_IOU, max_det=MAX_DET, stream=True, verbose=False)
    for result in results:
        name = Path(result.path).name
        if name not in expected:
            raise ValueError(f'{mode}: unexpected or duplicate test prediction for {name}')
        plan, bounds, scale = expected.pop(name)
        parts[plan].append(graph(unletterbox(result.boxes.xyxy.cpu().numpy(), bounds, scale),
                                 result.boxes.cls.cpu().numpy().astype(int) + 1, result.boxes.conf.cpu().numpy()))
    if expected:
        raise ValueError(f'{mode}: missing test predictions for {sorted(expected)}')
    return {name: merge_predictions(parts[name], mode) for name in plans}


def matched_targets(pred, target):
    ious, _ = box_iou(pred['boxes'], target['boxes'])
    used = np.zeros(len(target['boxes']), dtype=bool)
    if len(used):
        for i in np.argsort(-pred['scores'], kind='stable'):
            if pred['scores'][i] < OVERLAY_CONF:
                break
            candidates = np.where(used, -1, ious[i])
            j = candidates.argmax()
            if candidates[j] >= IOU:
                used[j] = True
    return used


def metrics(plans, predictions):
    full = GraphEvaluator(ITEM_LABELS, [], [], IOU)
    visible = GraphEvaluator([*ITEM_LABELS, OUTSIDE], [], [], IOU, ignore_classes=(OUTSIDE,))
    n_small = matched_small = 0
    for name, plan in plans.items():
        target = graph(plan['boxes'], plan['labels'])
        pred = predictions[name]
        full.add(pred, target)
        visible.add(pred, {**target, 'labels': np.where(plan['visible'], target['labels'], len(ITEM_LABELS) + 1)})
        small = np.min(target['boxes'][:, 2:] - target['boxes'][:, :2], axis=1) * plan['scale'] < SMALL_SIDE
        n_small += int(small.sum())
        matched_small += int((small & matched_targets(pred, target)).sum())

    report = {}
    for subset, evaluator in [('all', full), ('fully_visible_in_crops', visible)]:
        summary = evaluator.summarize()
        report[subset] = {'AP50_agnostic': finite_or_none(summary['item_AP']),
                          'mAP50': finite_or_none(summary['item_mAP']),
                          'classes': {name: {'annotated': evaluator.det[i]['n_gt'],
                                             'AP50': finite_or_none(summary[f'AP_node/{name}'])}
                                      for name, i in ITEM_IDS.items()}}
    report['small_recall_at_0.25'] = {'min_side_below_px_at_1024': SMALL_SIDE, 'annotated': n_small,
                                     'matched': matched_small, 'recall': matched_small / n_small if n_small else None}
    return report


def save_overlay(image_path, target, predictions, scale, out):
    image = load_rgb(image_path)
    panel = Image.new('RGB', (3 * image.width, image.height + 24), 'white')
    draw = ImageDraw.Draw(panel)
    entries = [('Annotations', target), ('YOLO full plan', predictions['full']), ('YOLO room crops', predictions['crops'])]
    for i, (title, data) in enumerate(entries):
        annotated = i == 0
        keep = slice(None) if annotated else data['scores'] >= OVERLAY_CONF
        overlay = draw_graph(image, {**data, 'boxes': data['boxes'][keep] * scale, 'labels': data['labels'][keep],
                                     'scores': None if annotated else data['scores'][keep]},
                             ITEM_LABELS, [], [], show_scores=not annotated)
        panel.paste(overlay, (i * image.width, 24))
        draw.text((i * image.width + 6, 5), title if annotated else f'{title} (conf >= {OVERLAY_CONF})', fill='black')
    panel.save(out)


def evaluate(args):
    from ultralytics import __version__

    data = read_json(args.dataset / 'items.json')
    plans = data['plans']['test']
    args.out.mkdir(parents=True)
    weights = dict(zip(MODES, (args.full_weights, args.crops_weights)))
    predictions = {mode: predict(args.dataset, plans, mode, weights[mode], args.device, data['imgsz']) for mode in MODES}
    train_support = Counter(label for plan in data['plans']['train'].values() for label in plan['labels'])
    crop_train_support = Counter(label for plan in data['plans']['train'].values()
                                 for label, visible in zip(plan['labels'], plan['visible']) if visible)
    report = {'n_plans': len(plans), 'split_manifest': data['split_manifest'],
              'weights': {k: str(v) for k, v in weights.items()}, 'classes_by_id': ITEM_IDS,
              'ultralytics': __version__, 'iou': IOU, 'nms_iou': NMS_IOU, 'min_confidence': PRED_CONF,
              'max_predictions_per_plan': MAX_DET, 'margin_at_1024': data['margin_at_1024'],
              'support_train': {c: train_support[i] for c, i in ITEM_IDS.items()},
              'support_train_fully_visible_in_crops': {c: crop_train_support[i] for c, i in ITEM_IDS.items()},
              **{mode: metrics(plans, predictions[mode]) for mode in MODES}}
    for mode in MODES:
        for subset in ('all', 'fully_visible_in_crops'):
            values = report[mode][subset]
            print(f'{mode} ({subset}): AP50={values["AP50_agnostic"]}, mAP50={values["mAP50"]}')
    write_json(args.out / 'metrics.json', report)
    write_json(args.out / 'predictions.json',
               {mode: {name: {k: p[k].tolist() for k in ('boxes', 'labels', 'scores')} for name, p in entries.items()}
                for mode, entries in predictions.items()})
    overlays = args.out / 'overlays'
    overlays.mkdir()
    for name, plan in plans.items():
        save_overlay(args.dataset / 'full/images/test' / name, graph(plan['boxes'], plan['labels']),
                     {mode: predictions[mode][name] for mode in MODES}, plan['scale'], overlays / name)
    print(f'Metrics, predictions and overlays: {args.out}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--split-manifest', type=Path, default=SPLIT_MANIFEST)
    prep.add_argument('--images', type=Path, default=Path('data/all-images'))
    prep.add_argument('--graphs', type=Path, default=Path('data/graphml'))
    training = commands.add_parser('train')
    training.add_argument('--mode', choices=MODES, required=True)
    training.add_argument('--model', type=Path, default=Path('yolo11s.pt'))
    training.add_argument('--epochs', type=int, default=100)
    training.add_argument('--batch', type=int, default=8)
    training.add_argument('--workers', type=int, default=4)
    testing = commands.add_parser('evaluate')
    testing.add_argument('--full-weights', type=Path, required=True)
    testing.add_argument('--crops-weights', type=Path, required=True)
    for command in (prep, training, testing):
        command.add_argument('--out', type=Path, required=True, help='new output directory')
    for command in (training, testing):
        command.add_argument('--dataset', type=Path, required=True)
        command.add_argument('--device', default='0')
    args = parser.parse_args(argv)
    if args.command == 'train' and (args.epochs < 1 or args.batch < 1 or args.workers < 0):
        training.error('epochs and batch must be positive; workers must be non-negative')
    {'prepare': prepare, 'train': train, 'evaluate': evaluate}[args.command](args)


if __name__ == '__main__':
    main()
