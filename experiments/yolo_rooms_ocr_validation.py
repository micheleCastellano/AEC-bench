"""Compare YOLO + OCR box-association rules on the validation split only."""

import argparse
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np

from aec2graph.constants import ROOM_LABELS
from aec2graph.metrics import GraphEvaluator
from experiments.yolo_rooms import (
    IOU,
    NMS_IOU,
    OVERLAY_CONF,
    PRED_CONF,
    finite_or_none,
    read_ground_truth,
    read_manifest,
    write_json,
)
from experiments.yolo_rooms_ocr import (
    DEFAULT_TESSDATA,
    LABELS,
    LANGUAGES,
    MIN_OCR_CONFIDENCE,
    ROTATIONS,
    diagnostic_matches,
    recognize,
    relabel,
)

RULES = {'A': {}, 'B': {'tie_by_score': True}, 'C': {'min_yolo_confidence': OVERLAY_CONF}}


def summarize(evaluator, audit, variant):
    metrics = evaluator.summarize()
    matches = [match for image in audit.values() for match in image['matches'][variant]]
    outcomes = Counter(match['outcome'] for match in matches)
    return {
        'room_AP50': metrics['room_AP'],
        'room_mAP50': metrics['room_mAP'],
        'AP50_by_class': {name: finite_or_none(metrics[f'AP_node/{name}']) for name in ROOM_LABELS},
        'matched': len(matches),
        'correct': sum(m['after'] == m['ground_truth'] for m in matches),
        'corrections': outcomes['correction'],
        'regressions': outcomes['regression'],
        'wrong_to_wrong': outcomes['wrong_to_wrong'],
        'overrides': sum(image['overrides'][variant]['all'] for image in audit.values()),
        'overrides_below_operating_confidence': sum(
            image['overrides'][variant]['below_operating_confidence'] for image in audit.values()
        ),
    }


def assignment_changes(audit, variant):
    totals = {'eligible_lines': 0, 'changed_box_or_unassigned': 0, 'hidden_to_visible': 0,
              'visible_to_hidden': 0, 'became_unassigned': 0}
    for image in audit.values():
        for line in image['texts']:
            totals['eligible_lines'] += 1
            before, after = (line['decisions'][rule] for rule in ('A', variant))
            totals['changed_box_or_unassigned'] += before['prediction_index'] != after['prediction_index']
            if before['yolo_confidence'] is None:
                continue
            if after['yolo_confidence'] is None:
                totals['became_unassigned'] += 1
            elif before['yolo_confidence'] < OVERLAY_CONF <= after['yolo_confidence']:
                totals['hidden_to_visible'] += 1
            elif after['yolo_confidence'] < OVERLAY_CONF <= before['yolo_confidence']:
                totals['visible_to_hidden'] += 1
    return totals


def evaluate(args):
    from tesserocr import OEM, PSM, PyTessBaseAPI, tesseract_version
    from ultralytics import YOLO, __version__

    manifest = read_manifest(args.dataset)
    size = manifest['imgsz']
    pending = {sample['image']: sample for sample in manifest['samples']['val']}
    if not pending:
        raise ValueError('The manifest has no validation images')
    model = YOLO(str(args.weights), task='detect')
    if model.names != dict(enumerate(ROOM_LABELS)):
        raise ValueError('Checkpoint class names/order do not match the AEC-bench room classes')
    results = model.predict(source=str(args.dataset / 'images' / 'val'), imgsz=size, device=args.device,
                            conf=PRED_CONF, iou=NMS_IOU, stream=True, verbose=False, save=False)
    evaluators = {variant: GraphEvaluator(ROOM_LABELS, ROOM_LABELS, [], IOU) for variant in ('yolo', *RULES)}
    audit, support = {}, Counter()
    with PyTessBaseAPI(path=str(args.tessdata), lang=LANGUAGES, oem=OEM.LSTM_ONLY, psm=PSM.SPARSE_TEXT) as api:
        for result in results:
            name = Path(result.path).name
            if name not in pending:
                raise ValueError(f'Unexpected or duplicate validation image: {name}')
            sample = pending.pop(name)
            gt = read_ground_truth(args.dataset / 'labels' / 'val' / Path(name).with_suffix('.txt'), size)
            support.update(LABELS[i] for i in gt['labels'])
            pred = {'boxes': result.boxes.xyxy.cpu().numpy(),
                    'labels': result.boxes.cls.cpu().numpy().astype(int) + 1,
                    'scores': result.boxes.conf.cpu().numpy(), 'edges': [], 'edge_scores': []}
            texts = list(recognize(api, args.images / sample['original'], size))
            predictions, decisions = {'yolo': pred}, {}
            for rule, options in RULES.items():
                predictions[rule], decisions[rule] = relabel(pred, texts, **options)

            matches, overrides, lines = {}, {}, []
            visible = pred['scores'] >= OVERLAY_CONF
            for variant, revised in predictions.items():
                evaluators[variant].add(revised, gt)
                matches[variant] = diagnostic_matches(pred, revised, gt)
                changed = pred['labels'] != revised['labels']
                overrides[variant] = {'all': int(np.count_nonzero(changed)),
                                      'below_operating_confidence': int(np.count_nonzero(changed & ~visible))}
            for entries in zip(*decisions.values(), strict=True):
                first = entries[0]
                if first['ocr_class'] is None or first['confidence'] < MIN_OCR_CONFIDENCE:
                    continue
                line = {key: first[key] for key in ('text', 'confidence', 'rotation', 'box', 'alias', 'ocr_class')}
                line['decisions'] = {}
                for rule, entry in zip(RULES, entries, strict=True):
                    index = entry['prediction_index']
                    decision = {key: entry[key] for key in ('prediction_index', 'reason', 'before', 'after')}
                    decision['yolo_confidence'] = None if index is None else float(pred['scores'][index])
                    line['decisions'][rule] = decision
                lines.append(line)
            audit[name] = {'original': sample['original'], 'verified': sample['verified'],
                           'n_predictions': len(pred['labels']), 'texts': lines,
                           'matches': matches, 'overrides': overrides}
            print(f'{name}: {len(lines)} mapped OCR lines above threshold', flush=True)
    if pending:
        raise ValueError(f'Missing validation predictions: {sorted(pending)}')

    variants = {name: summarize(evaluator, audit, name) for name, evaluator in evaluators.items()}
    if any(v['room_AP50'] != variants['yolo']['room_AP50'] for v in variants.values()):
        raise ValueError('Class-agnostic AP changed after relabeling')
    report = {'split': 'val', 'mode': manifest['mode'], 'dataset': str(args.dataset), 'weights': str(args.weights),
              'ultralytics': __version__, 'imgsz': size, 'device': args.device, 'n_images': len(audit),
              'support_by_class': {name: support[name] for name in ROOM_LABELS},
              'iou': IOU, 'min_confidence': PRED_CONF, 'nms_iou': NMS_IOU, 'operating_confidence': OVERLAY_CONF,
              'ocr': {'engine': tesseract_version(), 'binding': version('tesserocr'), 'languages': LANGUAGES,
                      'tessdata': str(args.tessdata), 'psm': int(PSM.SPARSE_TEXT), 'rotations': ROTATIONS,
                      'min_confidence': MIN_OCR_CONFIDENCE},
              'rules': RULES, 'variants': variants,
              'assignment_changes_vs_A': {rule: assignment_changes(audit, rule) for rule in ('B', 'C')}}
    args.out.mkdir(parents=True)
    write_json(args.out / 'metrics.json', report)
    write_json(args.out / 'audit.json', audit)
    print(f'Validation metrics and OCR audit: {args.out}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--images', type=Path, default=Path('data/all-images'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='0')
    parser.add_argument('--tessdata', type=Path, default=DEFAULT_TESSDATA)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f'output directory already exists: {args.out}')
    if not args.weights.is_file():
        parser.error(f'weights not found: {args.weights}')
    for language in LANGUAGES.split('+'):
        if not (args.tessdata / f'{language}.traineddata').is_file():
            parser.error(f'missing OCR model {language}.traineddata in {args.tessdata}')
    evaluate(args)


if __name__ == '__main__':
    main()
