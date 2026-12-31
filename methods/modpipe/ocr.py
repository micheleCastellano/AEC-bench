"""Compare YOLO with and without local OCR relabeling on the same room detections."""

import argparse
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np

from aec2graph.constants import ROOM_LABELS
from aec2graph.metrics import box_iou
from aec2graph.preprocess import load_rgb
from methods.modpipe.ocr_dictionary import ROOM_OCR_ALIASES
from methods.modpipe.rooms import ROOM_IDS, evaluate_predictions, read_ground_truth, read_manifest
from methods.modpipe.yolo import IOU, NMS_IOU, OVERLAY_CONF, PRED_CONF, write_json

LANGUAGES = 'eng+fra+fin'
ROTATIONS = (0, 90, 180, 270)
MIN_OCR_CONFIDENCE = 75.0
LABELS = [None, *ROOM_LABELS]
DEFAULT_TESSDATA = Path('.venv/share/aec-yolo-ocr/tessdata')


def open_ocr(tessdata):
    from tesserocr import OEM, PSM, PyTessBaseAPI

    for language in LANGUAGES.split('+'):
        model = tessdata / f'{language}.traineddata'
        if not model.is_file():
            raise FileNotFoundError(f'Missing OCR language model: {model}')
    return PyTessBaseAPI(path=str(tessdata), lang=LANGUAGES, oem=OEM.LSTM_ONLY, psm=PSM.SPARSE_TEXT)


@dataclass(frozen=True)
class TextLine:
    text: str
    confidence: float
    box: tuple[int, int, int, int]


def alias_for(text):
    folded = unicodedata.normalize('NFKD', text.casefold())
    ascii_text = ''.join(c for c in folded if not unicodedata.combining(c))
    normalized = ' '.join(re.findall(r'[a-z0-9]+', ascii_text))
    numbered_room = re.fullmatch(r'((?:main |rear )?bedroom|chambre) [0-9]+', normalized)
    if numbered_room:
        normalized = numbered_room[1]
    return normalized if normalized in ROOM_OCR_ALIASES else None


def merge_lines(lines):
    """Combine adjacent lines only when the whole combined text is an alias."""
    used = set()
    for i, top in enumerate(lines):
        if i in used:
            continue
        x1, y1, x2, y2 = top.box
        candidates = []
        for j, bottom in enumerate(lines):
            if i == j or j in used:
                continue
            a1, b1, a2, b2 = bottom.box
            gap = b1 - y2
            overlap = min(x2, a2) - max(x1, a1)
            if not (0 <= gap <= min(y2 - y1, b2 - b1) and overlap >= 0.5 * min(x2 - x1, a2 - a1)):
                continue
            text = f'{top.text} {bottom.text}'
            if alias_for(text):
                candidates.append((gap, j, TextLine(text, min(top.confidence, bottom.confidence),
                                                   (min(x1, a1), y1, max(x2, a2), b2))))
        if candidates:
            _, j, combined = min(candidates, key=lambda item: item[:2])
            used.update((i, j))
            yield combined
        else:
            used.add(i)
            yield top


def to_yolo_box(box, rotation, original_size, imgsz):
    x1, y1, x2, y2 = box
    w, h = original_size
    if rotation == 90:
        box = (w - y2, x1, w - y1, x2)
    elif rotation == 180:
        box = (w - x2, h - y2, w - x1, h - y1)
    elif rotation == 270:
        box = (y1, h - x2, y2, h - x1)
    scale = imgsz / max(original_size)
    return tuple(value * scale for value in box)


def recognize(api, image_path, imgsz):
    from tesserocr import RIL, iterate_level

    image = load_rgb(image_path)
    for rotation in ROTATIONS:
        api.SetImage(image.rotate(rotation, expand=True) if rotation else image)
        if not api.Recognize():
            raise RuntimeError(f'OCR failed for {image_path} at rotation {rotation}')
        iterator = api.GetIterator()
        lines = []
        if iterator is not None:
            for line in iterate_level(iterator, RIL.TEXTLINE):
                if line.Empty(RIL.TEXTLINE):
                    continue
                text = line.GetUTF8Text(RIL.TEXTLINE).strip()
                box = line.BoundingBox(RIL.TEXTLINE)
                if text and box is not None:
                    lines.append(TextLine(text, line.Confidence(RIL.TEXTLINE), box))
        for line in merge_lines(lines):
            yield {'text': line.text, 'confidence': line.confidence, 'rotation': rotation,
                   'box': to_yolo_box(line.box, rotation, image.size, imgsz)}


def candidate_box(text_box, boxes, *, tie_scores=None, allowed=None):
    a, b = np.array(text_box, dtype=float).reshape(2, 2)
    center = (a + b) / 2
    inside = np.all((boxes[:, :2] <= center) & (center < boxes[:, 2:]), axis=1)
    indices = np.flatnonzero(inside if allowed is None else inside & allowed)
    if not len(indices):
        return None
    clipped = np.minimum(boxes[indices, 2:], b) - np.maximum(boxes[indices, :2], a)
    overlap = np.maximum(clipped, 0).prod(axis=1)
    areas = (boxes[indices, 2:] - boxes[indices, :2]).prod(axis=1)
    tie_breaks = (indices, areas) if tie_scores is None else (indices, areas, -tie_scores[indices])
    return int(indices[np.lexsort((*tie_breaks, -overlap))[0]])


def relabel(prediction, texts, *, tie_by_score=False, min_yolo_confidence=None):
    boxes, labels = prediction['boxes'], prediction['labels']
    tie_scores = prediction['scores'] if tie_by_score else None
    allowed = None if min_yolo_confidence is None else prediction['scores'] >= min_yolo_confidence
    updated = labels.copy()
    audit, eligible = [], defaultdict(list)
    for text in texts:
        alias = alias_for(text['text'])
        label = ROOM_OCR_ALIASES[alias] if alias is not None else None
        index = candidate_box(text['box'], boxes, tie_scores=tie_scores, allowed=allowed)
        entry = {**text, 'alias': alias, 'ocr_class': label, 'prediction_index': index,
                 'candidate_box': None if index is None else boxes[index].tolist(),
                 'before': None if index is None else LABELS[labels[index]]}
        audit.append(entry)
        if label is None:
            entry['reason'] = 'unmapped'
        elif text['confidence'] < MIN_OCR_CONFIDENCE:
            entry['reason'] = 'low_confidence'
        elif index is None:
            entry['reason'] = 'no_box'
        else:
            eligible[index].append(entry)
    for index, entries in eligible.items():
        classes = {entry['ocr_class'] for entry in entries}
        if len(classes) == 1:
            updated[index] = ROOM_IDS[next(iter(classes))] + 1
            reason = 'override' if updated[index] != labels[index] else 'agreement'
        else:
            reason = 'conflict'
        for entry in entries:
            entry['reason'] = reason
    for entry in audit:
        index = entry['prediction_index']
        entry['after'] = None if index is None else LABELS[updated[index]]
    return {**prediction, 'labels': updated}, audit


def diagnostic_matches(pred, revised, gt):
    if not len(gt['boxes']):
        return []
    ious, _ = box_iou(pred['boxes'], gt['boxes'])
    used = np.zeros(len(gt['boxes']), dtype=bool)
    matches = []
    for i in np.argsort(-pred['scores'], kind='stable'):
        if pred['scores'][i] < OVERLAY_CONF:
            break
        candidates = np.where(used, -1, ious[i])
        j = int(candidates.argmax())
        if candidates[j] < IOU:
            continue
        used[j] = True
        target, before, after = (LABELS[k] for k in (gt['labels'][j], pred['labels'][i], revised['labels'][i]))
        outcome = ('unchanged' if before == after else 'correction' if after == target
                   else 'regression' if before == target else 'wrong_to_wrong')
        matches.append({'prediction_index': int(i), 'ground_truth': target, 'before': before, 'after': after,
                        'iou': float(candidates[j]), 'yolo_confidence': float(pred['scores'][i]), 'outcome': outcome})
    return matches


def diagnostic_summary(audit, supports):
    matches = [match for entry in audit.values() for match in entry['matches']]
    predictions = audit.values()
    outcomes = Counter(match['outcome'] for match in matches)
    eligible = {'agreement', 'override', 'conflict'}
    covered = {name: {line['prediction_index'] for line in entry['texts'] if line['reason'] in eligible}
               for name, entry in audit.items()}
    classes = {}
    for name in ROOM_LABELS:
        subset = [m for m in matches if m['ground_truth'] == name]
        classes[name] = {'train': supports['train'][name], 'test': supports['test'][name], 'matched': len(subset),
                         'correct_before': sum(m['before'] == name for m in subset),
                         'correct_after': sum(m['after'] == name for m in subset)}
    return {
        'confidence': OVERLAY_CONF, 'iou': IOU, 'n_predictions': sum(e['n_predictions'] for e in predictions),
        'ocr_covered_predictions': sum(map(len, covered.values())),
        'ocr_covered_matches': sum(m['prediction_index'] in covered[name]
                                   for name, entry in audit.items() for m in entry['matches']),
        'images_with_ocr_coverage': sum(bool(indices) for indices in covered.values()),
        'overrides_all_predictions': sum(e['overrides'] for e in predictions),
        'matched': len(matches), 'correct_before': sum(c['correct_before'] for c in classes.values()),
        'correct_after': sum(c['correct_after'] for c in classes.values()),
        'corrections': outcomes['correction'], 'regressions': outcomes['regression'],
        'wrong_to_wrong': outcomes['wrong_to_wrong'], 'classes': classes,
    }


def evaluate(args):
    from tesserocr import OEM, PSM, PyTessBaseAPI, tesseract_version
    from ultralytics import YOLO, __version__

    manifest = read_manifest(args.dataset)
    size = manifest['imgsz']
    samples = {sample['image']: sample for sample in manifest['samples']['test']}
    model = YOLO(str(args.weights), task='detect')
    if model.names != dict(enumerate(ROOM_LABELS)):
        raise ValueError('Checkpoint class names/order do not match the AEC-bench room classes')
    results = model.predict(source=str(args.dataset / 'images' / 'test'), imgsz=size, device=args.device,
                            conf=PRED_CONF, iou=NMS_IOU, stream=True, verbose=False)
    baseline, with_ocr, audit = [], [], {}
    supports = {split: Counter() for split in ('train', 'test')}
    for sample in manifest['samples']['train']:
        gt = read_ground_truth(args.dataset / 'labels' / 'train' / Path(sample['image']).with_suffix('.txt'), size)
        supports['train'].update(LABELS[i] for i in gt['labels'])
    with PyTessBaseAPI(path=str(args.tessdata), lang=LANGUAGES, oem=OEM.LSTM_ONLY, psm=PSM.SPARSE_TEXT) as api:
        for result in results:
            name = Path(result.path).name
            sample = samples[name]
            original = args.images / sample['original']
            pred = {'boxes': result.boxes.xyxy.cpu().numpy(),
                    'labels': result.boxes.cls.cpu().numpy().astype(int) + 1,
                    'scores': result.boxes.conf.cpu().numpy()}
            revised, texts = relabel(pred, recognize(api, original, size), tie_by_score=args.association == 'B')
            gt = read_ground_truth(args.dataset / 'labels' / 'test' / Path(name).with_suffix('.txt'), size)
            supports['test'].update(LABELS[i] for i in gt['labels'])
            baseline.append((name, pred))
            with_ocr.append((name, revised))
            overrides = int(np.count_nonzero(pred['labels'] != revised['labels']))
            audit[name] = {'original': sample['original'], 'verified': sample['verified'],
                           'n_predictions': len(pred['labels']), 'overrides': overrides, 'texts': texts,
                           'matches': diagnostic_matches(pred, revised, gt)}
            print(f'{name}: {len(texts)} OCR lines, {overrides} overrides', flush=True)

    args.out.mkdir(parents=True)
    before = evaluate_predictions(args.dataset, args.out / 'yolo', manifest, baseline)
    title = 'YOLO + OCR (B)' if args.association == 'B' else 'YOLO + OCR'
    after = evaluate_predictions(args.dataset, args.out / 'yolo_ocr', manifest, with_ocr, overlay_title=title)
    if any(before[name]['room_AP'] != after[name]['room_AP'] for name in before):
        raise ValueError('Class-agnostic AP changed after relabeling')
    report = {'split': manifest['mode'], 'weights': str(args.weights), 'ultralytics': __version__,
              'association': args.association,
              'iou': IOU, 'min_confidence': PRED_CONF, 'nms_iou': NMS_IOU,
              'ocr': {'engine': tesseract_version(), 'binding': version('tesserocr'), 'languages': LANGUAGES,
                      'tessdata': str(args.tessdata), 'psm': int(PSM.SPARSE_TEXT), 'rotations': ROTATIONS,
                      'min_confidence': MIN_OCR_CONFIDENCE},
              'yolo': before, 'yolo_ocr': after, 'diagnostics': diagnostic_summary(audit, supports)}
    write_json(args.out / 'metrics.json', report)
    write_json(args.out / 'audit.json', audit)
    print(f'Metrics and OCR audit: {args.out}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--images', type=Path, default=Path('data/all-images'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='0')
    parser.add_argument('--tessdata', type=Path, default=DEFAULT_TESSDATA)
    parser.add_argument('--association', choices=('A', 'B'), default='A',
                        help='On equal text overlap: A prefers smaller boxes; B prefers higher YOLO confidence')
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
