"""Verify and filter only functional OpenSpace boxes from a copy of the full-plan YOLO train."""

import argparse
import csv
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

from aec2graph.constants import ITEM_LABELS
from aec2graph.preprocess import SPLITS
from experiments.openspace_train_review import (
    AUDIT,
    BLIND_CAPACITY,
    BLIND_SEED,
    build_packet,
    match_metadata,
    read_decisions,
    render_packet,
    sheet_outcomes,
)
from experiments.yolo_items import ITEM_IDS, SIZE, read_json
from experiments.yolo_joint import ITEM_RUN
from experiments.yolo_rooms import read_ground_truth, read_manifest, write_json

FUNCTIONAL_ROOMS = {'Kitchen', 'LivingRoom', 'DiningRoom'}
RECONCILED = Path('results/modular/openspace-train-blind-v1/metadata.json')


def functional_packet(packet):
    candidates = [r for sheet in packet['sheets'].values() for r in sheet
                  if len(set(r['rooms'])) == 2 and set(r['rooms']) <= FUNCTIONAL_ROOMS]
    random.Random(BLIND_SEED).shuffle(candidates)
    return {'split': packet['split'], 'manifest': packet['manifest'], 'seed': BLIND_SEED,
            'sheets': {f'{i // BLIND_CAPACITY + 1:02}': candidates[i:i + BLIND_CAPACITY]
                       for i in range(0, len(candidates), BLIND_CAPACITY)}}


def compare_functional_reviews(packet, decisions, prior):
    results = []
    for row, tile, outcome in sheet_outcomes(packet, decisions):
        baseline = prior[row['plan'], row['graphml_id']]
        exclude = baseline['subtype'] == outcome == 'confine' and not baseline['needs_adjudication']
        results.append({**row, 'tile': tile, 'prior_subtype': baseline['subtype'],
                        'prior_state': baseline['review_state'], 'verification': outcome, 'exclude': exclude})
    return results


def filter_labels(path, plan, openings, excluded_ids):
    original = path.read_bytes().splitlines(keepends=True)
    parsed = read_ground_truth(path, SIZE)
    expected_labels = np.asarray(plan['labels'])
    scale = plan['scale']
    if not np.array_equal(parsed['labels'], expected_labels) or not np.allclose(
        parsed['boxes'], np.asarray(plan['boxes']).reshape(-1, 4) * scale, rtol=0, atol=1e-6
    ):
        raise ValueError(f'{path}: labels differ from the frozen full-plan export metadata')
    open_rows = np.flatnonzero(parsed['labels'] == ITEM_IDS['OpenSpace'])
    ordered = sorted(openings, key=lambda row: row['node'])
    expected = np.asarray([r['box'] for r in ordered]).reshape(-1, 4) * scale
    if len(open_rows) != len(ordered) or not np.allclose(parsed['boxes'][open_rows], expected, rtol=0, atol=1e-6):
        raise ValueError(f'{path}: OpenSpace rows cannot be matched to the reviewed GraphML nodes')
    indices = {r['graphml_id']: int(i) for i, r in zip(open_rows, ordered)}
    if not excluded_ids <= indices.keys():
        raise ValueError(f'{path}: exclusion requested for an unknown OpenSpace ID')
    removed = {indices[i] for i in excluded_ids}
    keep = [i for i in range(len(original)) if i not in removed]
    return b''.join(original[i] for i in keep), keep, indices


def export_filtered_dataset(out, source, packet, review, reviewer):
    full = source / 'full'
    config = yaml.safe_load((full / 'data.yaml').read_text(encoding='utf-8'))
    if config['names'] != ITEM_LABELS or config.get('path') or any(config[s] != f'images/{s}' for s in SPLITS):
        raise ValueError('Unexpected class order or splits in the source YOLO dataset')
    meta = read_json(source / 'items.json')
    if meta['split_manifest'] != packet['manifest'] or meta['imgsz'] != SIZE:
        raise ValueError('Source item metadata does not match the reviewed training manifest')
    manifest = read_manifest(Path(packet['manifest']).parent)
    images = {}
    for split in SPLITS:
        names = {row['image'] for row in manifest['samples'][split]}
        labels = {Path(n).with_suffix('.txt').name for n in names}
        if (names != set(meta['plans'][split]) or names != {p.name for p in (full / 'images' / split).glob('*.png')}
                or labels != {p.name for p in (full / 'labels' / split).glob('*.txt')}):
            raise ValueError(f'{split}: manifest, images and labels do not have the same plan IDs')
        images[split] = sorted(names)

    openings, excluded = defaultdict(list), defaultdict(dict)
    for sheet in packet['sheets'].values():
        for row in sheet:
            openings[row['plan']].append(row)
    for row in review:
        if row['exclude']:
            excluded[row['plan']][row['graphml_id']] = row
    if not excluded:
        raise ValueError('No verified functional boundaries to exclude')

    edits, removed = {}, []
    for split, names in images.items():
        for name in names:
            plan = meta['plans'][split][name]
            plan.pop('crops', None)
            if split != 'train':
                continue
            label = Path(name).with_suffix('.txt').name
            payload, keep, indices = filter_labels(full / 'labels/train' / label, plan, openings[name],
                                                    set(excluded.get(name, {})))
            if name in excluded:
                edits[label] = payload
                removed.extend({**row, 'label_file': f'full/labels/train/{label}', 'line': indices[node] + 1}
                               for node, row in excluded[name].items())
                for field in ('boxes', 'labels', 'visible'):
                    plan[field] = [plan[field][i] for i in keep]

    out.mkdir(parents=True)
    (out / 'full').mkdir()
    shutil.copyfile(full / 'data.yaml', out / 'full/data.yaml')
    for split, names in images.items():
        for kind in ('images', 'labels'):
            (out / 'full' / kind / split).mkdir(parents=True)
        for name in names:
            image = Path('images') / split / name
            label = Path('labels') / split / Path(name).with_suffix('.txt')
            shutil.copyfile(full / image, out / 'full' / image)
            if split == 'train' and label.name in edits:
                (out / 'full' / label).write_bytes(edits[label.name])
            else:
                shutil.copyfile(full / label, out / 'full' / label)

    meta.update(available_modes=['full'], source_dataset=str(source), training_exclusions='exclusions.tsv')
    write_json(out / 'items.json', meta)
    fields = ['plan', 'graphml_id', 'node', 'label_file', 'line', 'tile', 'prior_subtype', 'verification']
    with (out / 'exclusions.tsv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t', extrasaction='ignore')
        writer.writeheader()
        writer.writerows(removed)
    write_json(out / 'filter-audit.json', {
        'split': 'train', 'manifest': packet['manifest'], 'source_dataset': str(source), 'reviewer': reviewer,
        'room_classes': sorted(FUNCTIONAL_ROOMS), 'reviewed': len(review), 'excluded': len(removed),
        'excluded_plans': len(excluded), 'verified_outcomes': dict(Counter(r['verification'] for r in review)),
        'candidates': review,
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--census', type=Path, default=AUDIT / 'census.json')
    parser.add_argument('--graphs', type=Path, default=Path('data/graphml'))
    parser.add_argument('--images', type=Path, default=Path('data/all-images'))
    parser.add_argument('--dataset', type=Path, default=ITEM_RUN / 'data')
    parser.add_argument('--metadata', type=Path, default=RECONCILED)
    parser.add_argument('--decisions', type=Path, help='export a filtered dataset from this blinded review')
    parser.add_argument('--reviewer', help='required when exporting decisions')
    args = parser.parse_args(argv)
    frozen = build_packet(read_json(args.census), args.graphs)
    packet = functional_packet(frozen)
    if args.decisions is not None:
        if not (args.reviewer and args.reviewer.strip()):
            parser.error('--decisions requires --reviewer')
        if read_json(args.decisions.parent / 'packet.json') != packet:
            raise ValueError('Saved review packet differs from the current training records')
        _, prior = match_metadata(frozen, read_json(args.metadata))
        review = compare_functional_reviews(packet, read_decisions(args.decisions), prior)
        export_filtered_dataset(args.out, args.dataset, frozen, review, args.reviewer.strip())
        return
    args.out.mkdir(parents=True)
    render_packet(args.out, packet, args.images, blind=True)
    write_json(args.out / 'packet.json', packet)


if __name__ == '__main__':
    main()
