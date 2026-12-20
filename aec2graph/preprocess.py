"""Preprocessing of the AEC-bench floor plans (data/all-images + data/graphml) into the model dataset.

Every image is letterboxed: resized (LANCZOS) so that its longest side is ``--size`` px and pasted in the
top-left corner of a white ``--size`` x ``--size`` canvas. The boxes are scaled by the same factor, so the
predictions are brought back to the original image with ``boxes / scale``. There are no patches: the whole
plan is one sample (rooms are large boxes that patches would cut).

The split is random per image, stratified by source (file name prefix before ``-``/``_``, e.g. ``2000`` for
``2000-0001.png``): in every source ``--test-frac`` and ``--val-frac`` of the images (rounded) go to test
and validation, the rest to training.

Output layout (``--out``)::

    images/<image name>.png
    train.json / val.json / test.json   {"meta", "samples": [...]}

Example::

    aec2graph-preprocess --out ./data/aec_graphs                       # one class per label
    aec2graph-preprocess --out ./data/aec_graphs_grouped --class-map configs/classes/grouped.yaml
"""
import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from .classes import build_classes
from .constants import EDGE_CLASSES
from .graphml import read_graphml

Image.MAX_IMAGE_PIXELS = None
SPLITS = ('train', 'val', 'test')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--images', default='./data/all-images', help='directory of the plan images')
    p.add_argument('--graphs', default='./data/graphml', help='directory of the GraphML annotations')
    p.add_argument('--out', default='./data/aec_graphs', help='output directory')
    p.add_argument('--class-map', default=None,
                   help='YAML grouping the labels into classes (default: one class per label)')
    p.add_argument('--size', type=int, default=1024, help='side of the square network input (letterbox)')
    p.add_argument('--test-frac', type=float, default=0.15, help='fraction of the images of every source for test')
    p.add_argument('--val-frac', type=float, default=0.15, help='fraction of the images of every source for val')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    return p.parse_args(argv)


def image_source(name):
    """Source of a plan: file name prefix before the first ``-`` or ``_`` (``5000_0001.png`` -> ``5000``)."""
    return re.split(r'[-_]', os.path.splitext(os.path.basename(name))[0], maxsplit=1)[0]


def load_rgb(path):
    """Image as RGB; transparent pixels become white."""
    with Image.open(path) as image:
        image.load()
        if image.mode in ('RGBA', 'LA') or (image.mode == 'P' and 'transparency' in image.info):
            rgba = image.convert('RGBA')
            canvas = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
            return Image.alpha_composite(canvas, rgba).convert('RGB')
        return image.convert('RGB')


def letterbox(image, size):
    """Resize ``image`` so that its longest side is ``size`` and paste it top-left on a white square canvas.

    Returns ``(canvas, scale)``: a point (x, y) of the original image is at (x * scale, y * scale).
    """
    scale = size / max(image.size)
    w, h = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    canvas = Image.new('RGB', (size, size), (255, 255, 255))
    canvas.paste(image.resize((w, h), Image.Resampling.LANCZOS), (0, 0))
    return canvas, scale


def split_images(names, test_frac, val_frac, seed):
    """Image name -> split, stratified by source (sources in sorted order share one RNG)."""
    by_source = defaultdict(list)
    for name in sorted(names):
        by_source[image_source(name)].append(name)
    rng = random.Random(seed)
    assignment = {}
    for source in sorted(by_source):
        images = by_source[source][:]
        rng.shuffle(images)
        n_test = int(round(test_frac * len(images)))
        n_val = int(round(val_frac * len(images)))
        for k, name in enumerate(images):
            assignment[name] = 'test' if k < n_test else ('val' if k < n_test + n_val else 'train')
    return assignment


def process_image(image_path, graph_path, out, size, label_to_id):
    name = os.path.basename(image_path)
    boxes, labels, edges = read_graphml(graph_path)
    unknown = sorted(set(labels) - set(label_to_id))
    if unknown:
        raise ValueError(f'{graph_path}: labels not in the class map: {unknown}')
    image = load_rgb(image_path)
    w, h = image.size
    boxes = np.clip(boxes, 0, [w, h, w, h])
    canvas, scale = letterbox(image, size)
    stem = os.path.splitext(name)[0]
    file = f'images/{stem}.png'
    canvas.save(os.path.join(out, file))
    return {'file': file, 'image': name, 'source': image_source(name), 'size': [w, h], 'scale': scale,
            'boxes': np.round(boxes * scale, 2).tolist(), 'labels': [label_to_id[label] for label in labels],
            'edges': edges.tolist()}


def find_pairs(images_dir, graphs_dir):
    """``{image file: graphml file}`` of the images with an annotation (images without one are reported)."""
    graphs = {os.path.splitext(f)[0]: f for f in os.listdir(graphs_dir) if f.endswith('.graphml')}
    pairs = {}
    for f in sorted(os.listdir(images_dir)):
        stem, ext = os.path.splitext(f)
        if ext.lower() not in ('.png', '.jpg', '.jpeg'):
            continue
        if stem in graphs:
            pairs[os.path.join(images_dir, f)] = os.path.join(graphs_dir, graphs.pop(stem))
        else:
            print(f'warning: {f} has no GraphML annotation, skipped')
    if graphs:
        raise SystemExit(f'GraphML files without an image: {sorted(graphs.values())}')
    return pairs


def main(argv=None):
    args = parse_args(argv)
    node_classes, room_classes, label_to_id = build_classes(args.class_map)
    pairs = find_pairs(args.images, args.graphs)
    assignment = split_images([os.path.basename(p) for p in pairs], args.test_frac, args.val_frac, args.seed)
    os.makedirs(os.path.join(args.out, 'images'), exist_ok=True)

    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(process_image, img, g, args.out, args.size, label_to_id) for img, g in pairs.items()]
        samples = [f.result() for f in futures]

    meta = {'node_classes': node_classes, 'room_classes': room_classes, 'edge_classes': EDGE_CLASSES,
            'image_size': args.size, 'class_map': args.class_map, 'seed': args.seed, 'test_frac': args.test_frac,
            'val_frac': args.val_frac, 'images': os.path.abspath(args.images), 'graphs': os.path.abspath(args.graphs)}
    for split in SPLITS:
        data = sorted((s for s in samples if assignment[s['image']] == split), key=lambda s: s['image'])
        with open(os.path.join(args.out, f'{split}.json'), 'w') as f:
            json.dump({'meta': {**meta, 'split': split}, 'samples': data}, f)

        n_nodes = [len(s['labels']) for s in data]
        labels = Counter(node_classes[c - 1] for s in data for c in s['labels'])
        edge_lab = Counter(EDGE_CLASSES[e[2] - 1] for s in data for e in s['edges'])
        print(f'\n[{split}] images: {len(data)} {dict(sorted(Counter(s["source"] for s in data).items()))}')
        if n_nodes:
            print(f'  nodes/image: mean {np.mean(n_nodes):.1f}, max {max(n_nodes)} | '
                  f'edges/image: mean {np.mean([len(s["edges"]) for s in data]):.1f}')
            print(f'  node classes: {dict(labels.most_common())}')
            print(f'  edge classes: {dict(edge_lab)}')


if __name__ == '__main__':
    main()
