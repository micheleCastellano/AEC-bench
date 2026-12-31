"""Census OpenSpace training labels and prepare a stratified visual review."""

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from aec2graph.constants import ITEM_LABELS, NODE_LABELS
from aec2graph.preprocess import image_source, load_rgb
from experiments.modular_graph_eval import load_target
from experiments.yolo_items import SIZE, read_json
from experiments.yolo_joint import ITEM_RUN, ROOM_RUN
from experiments.yolo_rooms import read_ground_truth, read_manifest, write_json
from methods.modular import CONNECTED, DOOR, PASSAGE, ROOMS

SIZE_BINS = ('<8', '8-<16', '>=16')
REVIEW_SEED = 42


def size_bin(short_side):
    return SIZE_BINS[0 if short_side < 8 else 1 if short_side < 16 else 2]


def review_sample(rows):
    rng = random.Random(REVIEW_SEED)
    counts = Counter()
    strata = defaultdict(list)
    for row in sorted(rows, key=lambda x: (x['plan'], x['node'])):
        strata[row['source'], row['short_side_bin']].append(row)
    selected = []
    for key in sorted(strata, key=lambda k: (k[0], SIZE_BINS.index(k[1]))):
        pool = strata[key]
        rng.shuffle(pool)
        for _ in range(min(2, len(pool))):
            index = min(range(len(pool)), key=lambda i: counts[pool[i]['plan']])
            row = pool.pop(index)
            counts[row['plan']] += 1
            selected.append(row)
    return selected


def audit_plan(plan, image, gt, export):
    scale = SIZE / max(image.size)
    labels = gt['labels']
    expected = gt['boxes'][labels == PASSAGE] * scale
    actual = export['boxes'][export['labels'] == PASSAGE - ROOMS]
    if expected.shape != actual.shape or not np.allclose(expected, actual, rtol=0, atol=1e-6):
        raise ValueError(f'{plan}: OpenSpace labels in GraphML and the YOLO training export differ')
    adjacent = defaultdict(list)
    for a, b, relation in gt['edges']:
        if labels[a] == PASSAGE or labels[b] == PASSAGE:
            opening, room = (a, b) if labels[a] == PASSAGE else (b, a)
            if relation != CONNECTED or labels[room] > ROOMS:
                raise ValueError(f'{plan}: invalid edge for OpenSpace node {opening}')
            adjacent[opening].append(int(room))
    result = []
    for i, box in zip(np.flatnonzero(labels == PASSAGE), expected):
        rooms = adjacent[i]
        if len(rooms) != 2:
            raise ValueError(f'{plan}: OpenSpace node {i} does not have exactly two rooms')
        width, height = box[2:] - box[:2]
        short = min(width, height)
        result.append({'plan': plan, 'source': image_source(plan), 'node': int(i),
                       'box': gt['boxes'][i].tolist(), 'short_side_at_1024': float(short),
                       'long_side_at_1024': float(max(width, height)), 'short_side_bin': size_bin(short),
                       'room_nodes': rooms, 'rooms': [NODE_LABELS[labels[r] - 1] for r in rooms]})
    return result


def summarize(plans, rows):
    result = {}
    for source in sorted({p['source'] for p in plans.values()}):
        source_plans = [p for p in plans.values() if p['source'] == source]
        source_rows = [r for r in rows if r['source'] == source]
        result[source] = {'plans': len(source_plans), 'positive_plans': sum(p['openspaces'] > 0 for p in source_plans),
                          'openspaces': len(source_rows), 'doors': sum(p['doors'] for p in source_plans),
                          'short_side_counts': dict(Counter(r['short_side_bin'] for r in source_rows))}
    return result


def opening_tile(image, row, size, *, context=1):
    box = np.array(row['box'])
    long_side = max(box[2:] - box[:2])
    padding = context * max(0.35 * long_side, 36 * max(image.size) / SIZE)
    x0, y0, x1, y1 = np.clip(np.r_[np.floor(box[:2] - padding), np.ceil(box[2:] + padding)],
                            0, image.size * 2).astype(int)
    crop = image.crop((x0, y0, x1, y1))
    zoom = min(size[0] / crop.width, size[1] / crop.height)
    crop = crop.resize((round(crop.width * zoom), round(crop.height * zoom)), Image.Resampling.LANCZOS)
    tile = Image.new('RGB', size, 'white')
    dx, dy = (size[0] - crop.width) // 2, (size[1] - crop.height) // 2
    tile.paste(crop, (dx, dy))
    left, top, right, bottom = (box - [x0, y0, x0, y0]) * zoom + [dx, dy, dx, dy]
    draw = ImageDraw.Draw(tile)
    corner = min(12, max(2, (right - left) / 3), max(2, (bottom - top) / 3))
    for x, x_sign in ((left, 1), (right, -1)):
        for y, y_sign in ((top, 1), (bottom, -1)):
            draw.line([(x + corner * x_sign, y), (x, y), (x, y + corner * y_sign)], fill='#d94200', width=3)
    return tile


def save_sheets(out, selected, plans, images):
    width, height = 480, 330
    font = ImageFont.load_default(size=17)
    for source in sorted({r['source'] for r in selected}):
        group = [r for r in selected if r['source'] == source]
        sheet = Image.new('RGB', (2 * width, ((len(group) + 1) // 2) * height), '#ddd')
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(group):
            x, y = (i % 2) * width, (i // 2) * height
            with load_rgb(images / plans[row['plan']]['original']) as image:
                tile = opening_tile(image, row, (width - 4, height - 31))
            sheet.paste(tile, (x + 2, y + 29))
            title = f"{row['plan']} #{row['node']}   " + ' / '.join(row['rooms'])
            draw.text((x + 6, y + 5), title, font=font, fill='black')
        sheet.save(out / f'source-{source}.png')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--dataset', type=Path, default=ITEM_RUN / 'data/full')
    parser.add_argument('--split-dataset', type=Path, default=ROOM_RUN / 'data')
    parser.add_argument('--images', type=Path, default=Path('data/all-images'))
    parser.add_argument('--graphs', type=Path, default=Path('data/graphml'))
    args = parser.parse_args(argv)
    manifest = read_manifest(args.split_dataset)
    manifest_path = args.split_dataset / 'splits.json'
    if manifest['mode'] != 'by-verification' or manifest['imgsz'] != SIZE:
        raise ValueError('Expected the 1024 px by-verification manifest')
    metadata = read_json(args.dataset.parent / 'items.json')
    if Path(metadata['split_manifest']).resolve() != manifest_path.resolve() or metadata['imgsz'] != SIZE:
        raise ValueError('Item export provenance does not match the requested training manifest')
    config = yaml.safe_load((args.dataset / 'data.yaml').read_text(encoding='utf-8'))
    if config['names'] != ITEM_LABELS or config['train'] != 'images/train':
        raise ValueError('Unexpected class order or training path in the full-plan YOLO export')
    samples = manifest['samples']['train']
    ids = {s['image'] for s in samples}
    label_dir = args.dataset / 'labels/train'
    if len(ids) != len(samples) or ids != set(metadata['plans']['train']) or (
        {p.stem for p in label_dir.glob('*.txt')} != {Path(n).stem for n in ids}
    ):
        raise ValueError('Training manifest and exported training label IDs differ')
    plans, rows = {}, []
    for sample in samples:
        name, original = sample['image'], sample['original']
        stem = Path(name).stem
        with load_rgb(args.images / original) as image:
            gt = load_target(args.graphs / f'{stem}.graphml', image.size)
            export = read_ground_truth(label_dir / f'{stem}.txt', SIZE)
            openings = audit_plan(name, image, gt, export)
        rows.extend(openings)
        plans[name] = {'original': original, 'source': image_source(name), 'openspaces': len(openings),
                       'doors': int(np.count_nonzero(gt['labels'] == DOOR))}
    selected = review_sample(rows)
    args.out.mkdir(parents=True)
    save_sheets(args.out, selected, plans, args.images)
    write_json(args.out / 'census.json', {
        'split': 'train', 'manifest': str(manifest_path), 'dataset': str(args.dataset),
        'n_plans': len(plans), 'n_openspaces': len(rows), 'sources': summarize(plans, rows),
        'plans': plans, 'openings': rows, 'review_seed': REVIEW_SEED, 'visual_sample': selected,
    })


if __name__ == '__main__':
    main()
