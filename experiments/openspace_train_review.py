"""Prepare and publish reversible, train-only OpenSpace review metadata."""

import argparse
import csv
import random
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from aec2graph.graphml import NS, read_graphml
from aec2graph.preprocess import load_rgb
from experiments.openspace_train_audit import opening_tile
from experiments.yolo_items import read_json
from experiments.yolo_rooms import read_manifest, write_json
from methods.modular import CONNECTED

AUDIT = Path('results/modular/openspace-train-audit-v1')
FIRST_PASS = Path('results/modular/openspace-train-review-v1/metadata.json')
CODES = {'V': 'varco', 'C': 'confine', 'I': 'incerto'}
SHEET_CAPACITY = 20
BLIND_CAPACITY = 16
BLIND_SEED = 42


def build_packet(census, graphs):
    manifest_path = Path(census['manifest'])
    manifest = read_manifest(manifest_path.parent)
    train = {r['image']: r['original'] for r in manifest['samples']['train']}
    if census['split'] != 'train' or train != {p: d['original'] for p, d in census['plans'].items()}:
        raise ValueError('The census must match the training split, without validation or test plans')
    per_plan = defaultdict(dict)
    for row in census['openings']:
        if row['plan'] not in train or row['node'] in per_plan[row['plan']]:
            raise ValueError(f'Outside-train or duplicate census row: {row["plan"]} #{row["node"]}')
        per_plan[row['plan']][row['node']] = row
    records = []
    for plan, original in sorted(train.items()):
        graph_path = graphs / Path(plan).with_suffix('.graphml')
        boxes, labels, edges = read_graphml(graph_path)
        node_ids = [n.get('id') for n in ET.parse(graph_path).getroot().findall(f'{NS}graph/{NS}node')]
        opening_indices = {i for i, label in enumerate(labels) if label == 'OpenSpace'}
        indexed = per_plan.get(plan, {})
        if len(node_ids) != len(labels) or not all(node_ids) or len(set(node_ids)) != len(node_ids):
            raise ValueError(f'{plan}: unexpected GraphML node IDs')
        if set(indexed) != opening_indices:
            raise ValueError(f'{plan}: OpenSpace node set differs from census')
        for i in sorted(indexed):
            row = indexed[i]
            if not np.allclose(row['box'], boxes[i], rtol=0, atol=1e-6):
                raise ValueError(f'{plan} #{i}: OpenSpace box differs from census')
            linked = sorted(int(b if a == i else a) for a, b, k in edges if k == CONNECTED and i in (a, b))
            if linked != sorted(row['room_nodes']) or any(
                label != labels[room] for room, label in zip(row['room_nodes'], row['rooms'])
            ):
                raise ValueError(f'{plan} #{i}: linked rooms differ from census')
            records.append({**row, 'original': original, 'graphml_id': node_ids[i]})
    if not records or len(records) != census['n_openspaces']:
        raise ValueError('Census has an unexpected number of OpenSpace records')
    sheets = {f'{i // SHEET_CAPACITY + 1:02}': records[i:i + SHEET_CAPACITY]
              for i in range(0, len(records), SHEET_CAPACITY)}
    return {'split': 'train', 'manifest': str(manifest_path), 'sheets': sheets,
            'no_openspace_plans': [{'plan': p, 'original': train[p]} for p in sorted(set(train) - set(per_plan))]}


def match_metadata(packet, metadata):
    def key(row):
        return row['plan'], row['graphml_id']

    records = {key(r): r for sheet in packet['sheets'].values() for r in sheet}
    reviewed = {key(r): r for r in metadata['openings']}
    if (metadata['split'] != 'train' or metadata['manifest'] != packet['manifest']
            or len(reviewed) != len(metadata['openings']) or reviewed.keys() != records.keys()):
        raise ValueError('First-pass metadata does not match the current training records')

    for k, row in reviewed.items():
        record = records[k]
        if any(row[field] != record[field] for field in ('node', 'box', 'room_nodes', 'rooms')):
            raise ValueError(f'{k}: first-pass metadata differs from the training records')
        if row['subtype'] not in CODES.values():
            raise ValueError(f'{k}: unexpected provisional subtype {row["subtype"]!r}')
    return records, reviewed


def blind_packet(packet, metadata):
    records, reviewed = match_metadata(packet, metadata)
    rng = random.Random(BLIND_SEED)
    selected, controls = [], defaultdict(list)
    for k, row in sorted(reviewed.items()):
        record = records[k]
        if row['needs_second_review']:
            selected.append(record)
        else:
            controls[record['source'], row['subtype']].append(record)
    selected.extend(rng.choice(pool) for _, pool in sorted(controls.items()))
    rng.shuffle(selected)
    return {'split': 'train', 'manifest': packet['manifest'], 'seed': BLIND_SEED,
            'sheets': {f'{i // BLIND_CAPACITY + 1:02}': selected[i:i + BLIND_CAPACITY]
                       for i in range(0, len(selected), BLIND_CAPACITY)}}


def render_packet(out, packet, images, *, blind=False):
    font = ImageFont.load_default(size=17)
    width, height = 370, 249
    for sheet_id, group in packet['sheets'].items():
        sheet = Image.new('RGB', (4 * width, ((len(group) + 3) // 4) * height), '#ddd')
        draw = ImageDraw.Draw(sheet)
        image = None
        original = None
        try:
            for i, row in enumerate(group):
                x, y = (i % 4) * width, (i // 4) * height
                if original != row['original']:
                    if image is not None:
                        image.close()
                    original = row['original']
                    image = load_rgb(images / original)
                tile = opening_tile(image, row, (width - 4, height - 31), context=1.5 if blind else 1)
                sheet.paste(tile, (x + 2, y + 29))
                title = f'{sheet_id}.{i+1:02}'
                if not blind:
                    title += f"  {row['plan']} #{row['node']}"
                draw.text((x + 6, y + 5), title, font=font, fill='black')
        finally:
            if image is not None:
                image.close()
        sheet.save(out / f'sheet-{sheet_id}.png')


def sheet_outcomes(packet, decisions):
    sheets = packet['sheets']
    if set(decisions) != set(sheets):
        raise ValueError('Decisions must cover every sheet exactly once')
    for sheet_id, rows in sheets.items():
        codes = decisions[sheet_id]
        if len(codes) != len(rows) or set(codes) - CODES.keys():
            raise ValueError(f'Sheet {sheet_id}: expected {len(rows)} V/C/I decisions')
        for i, (row, code) in enumerate(zip(rows, codes), 1):
            yield row, f'{sheet_id}.{i:02}', CODES[code]


def assign_reviews(packet, decisions, previous):
    all_rows = {(r['plan'], r['node']) for sheet in packet['sheets'].values() for r in sheet}
    if set(previous) - all_rows or any(r['outcome'] not in CODES.values() for r in previous.values()):
        raise ValueError('Prior decisions include invalid outcomes or unknown openings')
    results = []
    for row, tile, outcome in sheet_outcomes(packet, decisions):
        prior = previous.get((row['plan'], row['node']))
        disagreement = prior is not None and prior['outcome'] != outcome
        results.append({**row, 'review_tile': tile, 'visual_outcome': outcome,
                        'previous_review': prior, 'subtype': 'incerto' if disagreement else outcome,
                        'needs_second_review': disagreement or outcome == 'incerto'})
    return results


def merge_blind_reviews(metadata, packet, decisions, reviewer):
    outcomes = {(r['plan'], r['graphml_id']): {'tile': tile, 'outcome': outcome}
                for r, tile, outcome in sheet_outcomes(packet, decisions)}
    rows = []
    transitions = {'pending': Counter(), 'control': Counter()}
    for entry in metadata['openings']:
        row = dict(entry)
        first = row.pop('subtype')
        was_pending = row.pop('needs_second_review')
        second = outcomes.pop((row['plan'], row['graphml_id']), None)
        subtype, state = first, 'not_selected'
        if second is not None:
            outcome = second['outcome']
            transitions['pending' if was_pending else 'control'][f'{first}->{outcome}'] += 1
            if first == outcome:
                state = 'unresolved' if first == 'incerto' else 'agreed'
            elif first == 'incerto':
                state = 'proposed'
            else:
                state = 'contested'
                subtype = 'incerto'
        elif was_pending:
            raise ValueError(f'{row["plan"]} #{row["node"]}: a pending opening was not reviewed')
        rows.append({**row, 'first_subtype': first, 'first_needs_second_review': was_pending, 'second_review': second,
                     'subtype': subtype, 'review_state': state,
                     'needs_adjudication': state in ('unresolved', 'proposed', 'contested')})
    if outcomes:
        raise ValueError('Blind review contains openings missing from first-pass metadata')
    return {'schema_version': 2, 'split': 'train', 'status': 'partially_reviewed', 'manifest': metadata['manifest'],
            'second_reviewer': reviewer, 'transitions': transitions, 'states': Counter(r['review_state'] for r in rows),
            'counts': Counter(r['subtype'] for r in rows), 'openings': rows}


def tsv_rows(path, key):
    rows = {}
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            index = key(row)
            if index in rows:
                raise ValueError(f'{path}: duplicate row {index}')
            rows[index] = row
    return rows


def read_decisions(path):
    return {k: ''.join(v['codes'].split()) for k, v in tsv_rows(path, lambda r: r['sheet']).items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--census', type=Path, default=AUDIT / 'census.json')
    parser.add_argument('--graphs', type=Path, default=Path('data/graphml'))
    parser.add_argument('--images', type=Path, default=Path('data/all-images'))
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--decisions', type=Path, help='publish instead of rendering; requires a previously saved packet')
    options.add_argument('--blind-from', type=Path, help='render a blind second-pass packet from provisional metadata')
    options.add_argument('--blind-decisions', type=Path, help='merge second-pass decisions without overwriting the first pass')
    parser.add_argument('--first-pass', type=Path, default=FIRST_PASS, help='provisional metadata for merging a blind pass')
    parser.add_argument('--reviewer', help='reviewer identity or role; required when merging a blind pass')
    parser.add_argument('--previous', type=Path, default=AUDIT / 'visual-review.tsv')
    args = parser.parse_args(argv)
    if args.blind_decisions is not None and not (args.reviewer and args.reviewer.strip()):
        parser.error('--blind-decisions requires --reviewer')
    packet = build_packet(read_json(args.census), args.graphs)
    if args.blind_from is not None:
        blind = blind_packet(packet, read_json(args.blind_from))
        args.out.mkdir(parents=True)
        render_packet(args.out, blind, args.images, blind=True)
        write_json(args.out / 'packet.json', blind)
        return
    if args.blind_decisions is not None:
        metadata = read_json(args.first_pass)
        blind = blind_packet(packet, metadata)
        if read_json(args.out / 'packet.json') != blind:
            raise ValueError('Saved blind packet differs from the current training records and first pass')
        revised = merge_blind_reviews(metadata, blind, read_decisions(args.blind_decisions), args.reviewer.strip())
        fields = ['plan', 'graphml_id', 'node', 'review_tile', 'blind_tile', 'first_subtype', 'second_outcome',
                  'review_state', 'adjudicated_subtype', 'adjudicator', 'evidence']
        with (args.out / 'adjudication.tsv').open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t', extrasaction='ignore')
            writer.writeheader()
            writer.writerows({**r, 'blind_tile': r['second_review']['tile'],
                              'second_outcome': r['second_review']['outcome']}
                             for r in revised['openings'] if r['needs_adjudication'])
        write_json(args.out / 'metadata.json', revised)
        return
    if args.decisions is None:
        args.out.mkdir(parents=True)
        render_packet(args.out, packet, args.images)
        write_json(args.out / 'packet.json', packet)
        return
    if read_json(args.out / 'packet.json') != packet:
        raise ValueError('Saved review packet differs from the current training annotations')
    decisions = read_decisions(args.decisions)
    previous = tsv_rows(args.previous, lambda r: (r['plan'], int(r['node'])))
    rows = assign_reviews(packet, decisions, previous)
    queue = [r for r in rows if r['needs_second_review']]
    fields = ['plan', 'graphml_id', 'node', 'review_tile', 'second_outcome', 'reviewer', 'evidence']
    with (args.out / 'second-review.tsv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t', extrasaction='ignore')
        writer.writeheader()
        writer.writerows(queue)
    write_json(args.out / 'metadata.json', {'schema_version': 1, 'split': 'train', 'status': 'provisional',
                                           'manifest': packet['manifest'], 'counts': dict(Counter(r['subtype'] for r in rows)),
                                           'n_needs_second_review': len(queue), 'openings': rows})


if __name__ == '__main__':
    main()
