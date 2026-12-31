import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aec2graph.constants import NODE_LABELS
from aec2graph.graphml import write_graphml
from experiments.openspace_train_audit import audit_plan
from experiments.openspace_train_review import assign_reviews, blind_packet, merge_blind_reviews
from experiments.openspace_yolo_filter import compare_functional_reviews, filter_labels, functional_packet
from experiments.yolo_items import ITEM_IDS, graph, main, merge_predictions, metrics, unletterbox
from experiments.yolo_rooms import read_ground_truth
from methods.modular import CONNECTED, PASSAGE


def test_preparation_keeps_plan_split_and_exports_cropped_labels(tmp_path):
    images, graphs, out = (tmp_path / name for name in ('images', 'graphs', 'dataset'))
    images.mkdir()
    graphs.mkdir()
    manifest = {}
    names = ['Kitchen', 'Doors', 'Window', 'OpenSpace']
    for split in ('train', 'val', 'test'):
        Image.new('RGB', (128, 64), 'white').save(images / f'{split}.jpg')
        write_graphml(graphs / f'{split}.graphml', [[20, 10, 80, 50], [14, 20, 22, 32], [16, 12, 20, 20],
                                                  [105, 10, 120, 16]],
                      [NODE_LABELS.index(label) + 1 for label in names], [], NODE_LABELS)
        manifest[split] = [{'image': f'{split}.png', 'original': f'{split}.jpg'}]
    splits = tmp_path / 'splits.json'
    splits.write_text(json.dumps({'mode': 'by-verification', 'seed': 42, 'samples': manifest}), encoding='utf-8')

    main(['prepare', '--split-manifest', str(splits), '--images', str(images), '--graphs', str(graphs),
          '--out', str(out)])
    plans = json.loads((out / 'items.json').read_text())['plans']
    for split in manifest:
        assert set(plans[split]) == {f'{split}.png'}
        plan = plans[split][f'{split}.png']
        assert plan['visible'] == [False, True, False]
        assert set(plan['crops']) == {f'{split}--room-000.png'}
        crop = plan['crops'][f'{split}--room-000.png']
        assert crop['bounds'] == [16, 6, 84, 54]
        crop_path = out / 'crops/labels' / split / f'{split}--room-000.txt'
        labels = read_ground_truth(crop_path, 1024)
        assert labels['labels'].tolist() == [ITEM_IDS['Doors'], ITEM_IDS['Window']]
        np.testing.assert_allclose(unletterbox(labels['boxes'], crop['bounds'], crop['scale']),
                                   [[16, 20, 22, 32], [16, 12, 20, 20]], atol=1e-6)
        full = read_ground_truth(out / 'full/labels' / split / f'{split}.txt', 1024)
        assert full['labels'].tolist() == [ITEM_IDS[c] for c in names[1:]]


def test_openspace_audit_checks_the_actual_training_box_and_linked_rooms():
    gt = {'labels': np.array([NODE_LABELS.index('Kitchen') + 1, NODE_LABELS.index('DiningRoom') + 1, PASSAGE]),
          'boxes': np.array([[20, 20, 250, 150], [250, 20, 480, 150], [240, 50, 260, 53]]),
          'edges': np.array([[0, 2, CONNECTED], [1, 2, CONNECTED]])}
    export = {'labels': np.array([ITEM_IDS['OpenSpace']]), 'boxes': np.array([[480, 100, 520, 106]])}
    with Image.new('RGB', (512, 200)) as image:
        rows = audit_plan('1000-0010.png', image, gt, export)
        assert [(r['short_side_bin'], r['rooms']) for r in rows] == [('<8', ['Kitchen', 'DiningRoom'])]
        export['boxes'][0, 2] += 1
        with pytest.raises(ValueError, match='YOLO training export differ'):
            audit_plan('1000-0010.png', image, gt, export)
        export['boxes'][0, 2] -= 1
        gt['edges'] = gt['edges'][:1]
        with pytest.raises(ValueError, match='does not have exactly two rooms'):
            audit_plan('1000-0010.png', image, gt, export)


def test_openspace_review_keeps_uncertainty_and_prior_disagreement_in_the_queue():
    plan = '1000-0010.png'
    packet = {'sheets': {'01': [{'plan': plan, 'node': n, 'graphml_id': f'opening-{n}'} for n in range(3)]}}
    previous = {(plan, 0): {'outcome': 'confine'}}
    rows = assign_reviews(packet, {'01': 'VIC'}, previous)
    assert [(r['graphml_id'], r['subtype'], r['needs_second_review']) for r in rows] == [
        ('opening-0', 'incerto', True), ('opening-1', 'incerto', True), ('opening-2', 'confine', False),
    ]
    assert rows[0]['previous_review'] == {'outcome': 'confine'}
    assert rows[0]['visual_outcome'] == 'varco'
    with pytest.raises(ValueError, match='expected 3 V/C/I decisions'):
        assign_reviews(packet, {'01': 'VI'}, previous)


def test_blind_openspace_packet_includes_all_pending_and_balanced_controls_without_labels():
    fields = {'plan': '1000-0010.png', 'source': '1000', 'box': [0, 0, 1, 1], 'room_nodes': [0, 1],
              'rooms': ['Kitchen', 'DiningRoom']}
    records = [{**fields, 'node': n, 'graphml_id': f'opening-{n}'} for n in range(5)]
    header = {'split': 'train', 'manifest': 'splits.json'}
    packet = {**header, 'sheets': {'01': records}}
    subtypes = ['incerto', 'varco', 'varco', 'confine', 'confine']
    first = {**header, 'openings': [{**r, 'subtype': outcome, 'needs_second_review': outcome == 'incerto'}
                                  for r, outcome in zip(records, subtypes)]}
    blind = blind_packet(packet, first)
    sample = blind['sheets']['01']
    assert all(r in records for r in sample)
    assert sorted(subtypes[r['node']] for r in sample) == ['confine', 'incerto', 'varco']
    assert blind_packet(packet, {**first, 'openings': list(reversed(first['openings']))}) == blind


def test_blind_openspace_merge_does_not_promote_a_single_conclusive_vote():
    records = [{'plan': '1000-0010.png', 'node': n, 'graphml_id': f'opening-{n}'} for n in range(5)]
    first = {'manifest': 'splits.json', 'openings': [
        {**r, 'subtype': outcome, 'needs_second_review': outcome == 'incerto'}
        for r, outcome in zip(records, ['incerto', 'incerto', 'confine', 'varco', 'confine'])
    ]}
    blind = {'sheets': {'01': records[:4]}}
    result = merge_blind_reviews(first, blind, {'01': 'VICV'}, 'blind reader')
    assert [(r['subtype'], r['review_state'], r['needs_adjudication']) for r in result['openings']] == [
        ('incerto', 'proposed', True), ('incerto', 'unresolved', True), ('confine', 'agreed', False),
        ('varco', 'agreed', False), ('confine', 'not_selected', False),
    ]
    assert result['openings'][0]['second_review'] == {'tile': '01.01', 'outcome': 'varco'}
    contested = merge_blind_reviews(first, blind, {'01': 'VIVC'}, 'blind reader')
    assert [r['review_state'] for r in contested['openings'][2:4]] == ['contested', 'contested']
    assert all(r['subtype'] == 'incerto' for r in contested['openings'][2:4])


def test_openspace_filter_requires_two_boundary_votes_and_the_requested_room_pair():
    plan = '1000-0010.png'
    pairs = [['Kitchen', 'DiningRoom'], ['Kitchen', 'LivingRoom'], ['LivingRoom', 'DiningRoom'],
             ['HallWay', 'HallWay'], ['Kitchen', 'Kitchen'], ['Kitchen', 'HallWay']]
    records = [{'plan': plan, 'graphml_id': f'opening-{i}', 'rooms': pair} for i, pair in enumerate(pairs)]
    packet = functional_packet({'split': 'train', 'manifest': 'splits.json', 'sheets': {'01': records}})
    prior = {(plan, r['graphml_id']): {'subtype': outcome, 'review_state': 'not_selected',
                                       'needs_adjudication': outcome == 'incerto'}
             for r, outcome in zip(records, ['confine', 'incerto', 'confine'] + ['confine'] * 3)}
    votes = {'opening-0': 'C', 'opening-1': 'C', 'opening-2': 'I'}
    codes = ''.join(votes[r['graphml_id']] for r in packet['sheets']['01'])
    results = compare_functional_reviews(packet, {'01': codes}, prior)
    assert {r['graphml_id'] for r in results} == votes.keys()
    assert [r['graphml_id'] for r in results if r['exclude']] == ['opening-0']


def test_openspace_filter_preserves_the_other_label_rows_byte_for_byte(tmp_path):
    label = tmp_path / 'plan.txt'
    rows = [b'1 0.125 0.125 0.125 0.125\n', b'0 0.25 0.25 0.125 0.125\n', b'1 0.5 0.5 0.125 0.125\n']
    label.write_bytes(b''.join(rows))
    boxes = [[64, 64, 192, 192], [192, 192, 320, 320], [448, 448, 576, 576]]
    plan = {'labels': [ITEM_IDS['OpenSpace'], ITEM_IDS['Doors'], ITEM_IDS['OpenSpace']],
            'boxes': boxes, 'scale': 1}
    openings = [{'graphml_id': 'left', 'node': 4, 'box': boxes[0]},
                {'graphml_id': 'right', 'node': 9, 'box': boxes[2]}]
    payload, keep, indices = filter_labels(label, plan, openings[::-1], {'right'})
    assert payload == b''.join(rows[:2])
    assert keep == [0, 1] and indices == {'left': 0, 'right': 2}
    assert label.read_bytes() == b''.join(rows)
    with pytest.raises(ValueError, match='unknown OpenSpace ID'):
        filter_labels(label, plan, openings, {'unknown'})


def test_crop_merge_deduplicates_same_class_in_original_coordinates():
    pytest.importorskip('torchvision')
    window, door = ITEM_IDS['Window'], ITEM_IDS['Doors']
    a = graph(unletterbox([[0, 0, 20, 20]], [15, 10, 50, 45], 2), [window], [0.5])
    b = graph(unletterbox([[5, 5, 15, 15], [5, 5, 15, 15]], [10, 5, 50, 45], 1),
              [window, door], [0.8, 0.7])
    merged = merge_predictions([a, b], 'crops')
    assert merged['labels'].tolist() == [window, door]
    np.testing.assert_array_equal(merged['boxes'], [[15, 10, 25, 20], [15, 10, 25, 20]])
    np.testing.assert_array_equal(merged['scores'], [0.8, 0.7])


def test_visible_subset_ignores_uncovered_objects_instead_of_penalizing_them():
    door = ITEM_IDS['Doors']
    boxes = [[0, 0, 10, 10], [20, 0, 40, 20]]
    plans = {'plan': {'boxes': boxes, 'labels': [door, door], 'visible': [False, True], 'scale': 1}}
    full, crops = (metrics(plans, {'plan': p}) for p in [graph(boxes, [door, door], [0.9, 0.8]),
                                                        graph(boxes[1:], [door], [0.8])])
    assert full['all']['mAP50'] == pytest.approx(1)
    assert crops['all']['mAP50'] < full['all']['mAP50']
    for report in (full, crops):
        subset = report['fully_visible_in_crops']
        assert subset['mAP50'] == subset['AP50_agnostic'] == pytest.approx(1)
        assert subset['classes']['Doors']['annotated'] == 1
        assert subset['classes']['Window'] == {'annotated': 0, 'AP50': None}
    assert full['small_recall_at_0.25']['recall'] == 1
    assert crops['small_recall_at_0.25']['recall'] == 0


@pytest.mark.parametrize('failures', [2, 3])
def test_training_launcher_limits_retries_and_runs_in_series(tmp_path, failures):
    launcher = tmp_path / 'experiments/train_yolo_items.sh'
    launcher.parent.mkdir()
    shutil.copyfile(Path(__file__).resolve().parents[1] / 'experiments' / launcher.name, launcher)
    fake_python = tmp_path / '.venv/bin/python'
    fake_python.parent.mkdir(parents=True)
    fake_python.write_text(f'''#!{sys.executable}
import sys
from pathlib import Path

action, *args = sys.argv[4:]
mode = args[args.index('--mode') + 1] if '--mode' in args else ''
with open('calls.txt', 'a') as f:
    print(action, mode, file=f)
if mode == 'full':
    out = Path(args[args.index('--out') + 1])
    if int(out.name.rsplit('-', 1)[1]) <= {failures}:
        sys.exit(17)
''')
    fake_python.chmod(0o755)
    fake_sleep = fake_python.with_name('sleep')
    fake_sleep.write_text('#!/usr/bin/env bash\nexit 0\n')
    fake_sleep.chmod(0o755)
    run = subprocess.run(['bash', str(launcher), str(tmp_path / 'run')], check=False, capture_output=True, text=True,
                         env={**os.environ, 'PATH': f'{fake_sleep.parent}:{os.environ["PATH"]}'})
    calls = (tmp_path / 'calls.txt').read_text().splitlines()
    assert calls[:4] == ['prepare ', 'train full', 'train full', 'train full']
    if failures == 3:
        assert run.returncode == 17
        assert len(calls) == 4
        assert 'no successful training after 3 attempts' in run.stderr
    else:
        assert run.returncode == 0, run.stderr
        assert calls[4:] == ['train crops', 'evaluate ']
        assert (tmp_path / 'run' / 'full-best.txt').read_text().strip().endswith('train-full-attempt-3/weights/best.pt')
