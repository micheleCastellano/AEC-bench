import json

import numpy as np
import pytest
import yaml
from PIL import Image

from aec2graph.constants import EDGE_CLASSES, ITEM_LABELS, NODE_LABELS, ROOM_LABELS
from aec2graph.graphml import write_graphml
from experiments import openspace_visible_validation
from experiments.modular_aperture_audit import diagnose, summarize
from experiments.modular_graph_eval import edge_counts, structure
from experiments.openspace_visible_validation import audit_localized_edges, visible_metrics, visible_predictions
from methods.modpipe import __main__ as modpipe
from methods.modular import CONNECTED, CONTAINS, WINDOW, WINDOW_WALL_MARGIN, build_graph


def nodes(boxes, names):
    return {'boxes': np.asarray(boxes, dtype=float), 'labels': np.array([NODE_LABELS.index(n) + 1 for n in names]),
            'scores': np.ones(len(names))}


def test_modpipe_trains_both_groups_on_one_split_then_exports_only_test(tmp_path, monkeypatch):
    images, graphs, out = (tmp_path / folder for folder in ('images', 'graphs', 'run'))
    images.mkdir()
    graphs.mkdir()
    data = nodes([[20, 20, 100, 140], [100, 20, 200, 140], [94, 40, 106, 60]], ['Kitchen', 'Bedroom', 'OpenSpace'])
    expected, audit = build_graph(data, (1024, 500))
    rows = ['immagine,controllato']
    for i in range(8):
        name = f'1000-{i:02}'
        rows.append(f'{name}.png,true')
        Image.new('RGB', (1024, 500), 'white').save(images / f'{name}.png')
        write_graphml(graphs / f'{name}.graphml', expected['boxes'], expected['labels'], expected['edges'],
                      NODE_LABELS, EDGE_CLASSES)
    status, model = tmp_path / 'status.csv', tmp_path / 'yolo11s.pt'
    status.write_text('\n'.join(rows), encoding='ascii')
    model.touch()

    events = []

    def train(config, target, **options):
        group = target.name
        events.append(group)
        assert options['model'] == model
        assert yaml.safe_load(config.read_text())['names'] == (ROOM_LABELS if group == 'rooms' else ITEM_LABELS)
        assert len(list((config.parent / 'labels/train').glob('*.txt'))) == 6
        label = next((config.parent / 'labels/train').glob('*.txt')).read_text().splitlines()
        classes = ROOM_LABELS if group == 'rooms' else ITEM_LABELS
        assert [int(line.split()[0]) for line in label] == [
            classes.index(name) for name in (('Kitchen', 'Bedroom') if group == 'rooms' else ('OpenSpace',))
        ]
        best = target / 'weights/best.pt'
        best.parent.mkdir(parents=True)
        best.touch()
        return best

    def predict(models, path, image, device, **options):
        assert models == ('rooms', 'items')
        assert events[:2] == ['rooms', 'items']
        events.append(path.name)
        return expected, {'edges': audit, 'ocr': []}

    monkeypatch.setattr(modpipe, 'train_detector', train)
    monkeypatch.setattr(modpipe, 'load_model', lambda weights, _: weights.parents[1].name)
    monkeypatch.setattr(modpipe, 'predict_graph', predict)
    modpipe.main(['--images', str(images), '--graphs', str(graphs), '--status', str(status),
                  '--model', str(model), '--out', str(out), '--split', 'current', '--epochs', '1'])

    room_manifest = (out / 'data/rooms/splits.json').read_text()
    assert room_manifest == (out / 'data/items/splits.json').read_text()
    test_names = {sample['image'] for sample in json.loads(room_manifest)['samples']['test']}
    report = json.loads((out / 'test/metrics.json').read_text())
    assert len(events[2:]) == len(test_names) == 1
    assert set(events[2:]) == set(report['per_image']) == test_names
    assert report['edges']['connected_to']['true_positive'] == 2
    assert {p.stem for p in (out / 'test/graphs').glob('*.graphml')} == {name[:-4] for name in test_names}


def test_contains_prefers_most_covered_smallest_room_and_does_not_assign_outside_items():
    data = nodes([[0, 0, 180, 180], [30, 30, 90, 90], [35, 40, 45, 50], [190, 80, 200, 90]],
                 ['Room', 'Kitchen', 'Sink', 'UnknownItem'])
    graph, audit = build_graph(data, (220, 200))
    assert graph['edges'].tolist() == [[1, 2, CONTAINS]]
    assert audit[0]['rooms'] == [1]
    assert audit[1]['reason'] == 'insufficient_overlap'
    assert structure(graph)['unassigned_items'] == 1


def test_apertures_need_opposite_walls_except_for_one_sided_doors():
    data = nodes([[20, 20, 100, 100], [100, 20, 200, 100], [94, 40, 106, 60], [94, 70, 106, 90],
                  [15, 55, 24, 70], [194, 55, 205, 70]],
                 ['LivingRoom', 'Kitchen', 'Doors', 'OpenSpace', 'Doors', 'OpenSpace'])
    graph, audit = build_graph(data, (220, 200))
    assert sorted(graph['edges'].tolist(), key=lambda edge: (edge[1], edge[0])) == [
        [0, 2, CONNECTED], [1, 2, CONNECTED], [0, 3, CONNECTED], [1, 3, CONNECTED], [0, 4, CONNECTED],
    ]
    assert [x['reason'] for x in audit] == ['paired', 'paired', 'one_known_side', 'no_opposite_rooms']
    assert structure(graph)['passages_without_two_rooms'] == 1


def test_edges_receive_credit_only_for_the_correct_relation_and_two_typed_endpoints():
    boxes = [[0, 0, 80, 80], [10, 10, 20, 20], [50, 50, 75, 75]]
    gt = {**nodes(boxes, ['Kitchen', 'Sink', 'Table']), 'edges': np.array([[0, 1, CONTAINS], [0, 2, CONTAINS]])}
    pred = {**nodes(boxes[::-1], ['Table', 'Sink', 'Kitchen']),
            'edges': np.array([[0, 2, CONNECTED], [1, 2, CONTAINS]])}
    counts = edge_counts(pred, gt)
    assert counts['contains']['true_positive'] == 1
    assert counts['connected_to']['true_positive'] == 0
    pred['labels'][2] = NODE_LABELS.index('Room') + 1
    counts = edge_counts(pred, gt)
    assert counts['contains']['true_positive'] == 0
    assert counts['contains']['missing_endpoints'] == 2


def test_aperture_audit_distinguishes_a_missing_typed_room_from_a_missing_wall():
    gt = {**nodes([[20, 20, 100, 100], [100, 20, 200, 100], [94, 40, 106, 60]],
                  ['Kitchen', 'Bedroom', 'Doors']), 'edges': np.array([[0, 2, CONNECTED], [1, 2, CONNECTED]])}
    pred = nodes([[20, 20, 100, 100], [125, 20, 200, 100], [94, 40, 106, 60]],
                 ['LivingRoom', 'Bedroom', 'Doors'])
    graph, audit = build_graph(pred, (1024, 500))
    result = summarize({'test': diagnose(graph, gt, audit)})['Doors']
    assert result['false_negative_causes'] == {'room_unmatched': 1, 'room_not_candidate': 1}
    assert result['unmatched_room_evidence'] == {'other_class_only': 1}
    assert result['false_positive_causes'] == {'unmatched_endpoint': 1}


def test_aperture_audit_flags_two_unmatched_door_fragments_once_per_opening():
    gt = {**nodes([[20, 20, 100, 100], [100, 20, 200, 100], [90, 40, 110, 60]],
                  ['Kitchen', 'Bedroom', 'Doors']), 'edges': np.array([[0, 2, CONNECTED], [1, 2, CONNECTED]])}
    pred = nodes([[20, 20, 100, 100], [100, 20, 200, 100], [90, 40, 99, 60], [101, 40, 110, 60]],
                 ['Kitchen', 'Bedroom', 'Doors', 'Doors'])
    graph, audit = build_graph(pred, (1024, 500))
    rows = diagnose(graph, gt, audit)
    stats = summarize({'test': rows})['Doors']
    assert stats['false_negative_causes'] == {'opening_unmatched': 2}
    assert stats['fragment_candidate_edges'] == 2
    assert stats['fragment_candidate_openings'] == 1
    assert rows['annotated_edges'][0]['door_fragments']['nodes'] == [2, 3]


def test_visible_passage_metrics_ignore_only_matches_to_uncertain_openings():
    boxes = [[0, 0, 50, 80], [50, 0, 100, 80], [100, 0, 150, 80],
             [46, 10, 54, 25], [46, 30, 54, 45], [96, 10, 104, 25]]
    labels = ['Kitchen', 'Bedroom', 'HallWay', 'OpenSpace', 'OpenSpace', 'OpenSpace']
    gt = {**nodes(boxes, labels), 'edges': np.array([[0, 3, CONNECTED], [1, 3, CONNECTED],
                                                    [0, 4, CONNECTED], [1, 4, CONNECTED],
                                                    [1, 5, CONNECTED], [2, 5, CONNECTED]])}
    pred = {**nodes([*boxes, [63, 53, 71, 65]], [*labels, 'OpenSpace']),
            'edges': np.array([[0, 3, CONNECTED], [2, 3, CONNECTED], [0, 4, CONNECTED], [2, 5, CONNECTED],
                               [1, 6, CONNECTED]])}
    rows = {'image': visible_predictions(pred, gt, {3: 'varco', 4: 'confine', 5: 'incerto'})}
    boxes_result = visible_metrics(rows, 'visible_boxes')
    edges_result = visible_metrics(rows, 'visible_edges')
    assert boxes_result['outcomes'] == {'hit': 1, 'functional': 1, 'ignored': 1, 'unmatched': 1}
    assert boxes_result['predicted'] == 3
    assert edges_result['outcomes'] == {'hit': 1, 'wrong_room': 1, 'functional': 1, 'ignored': 1, 'unmatched': 1}
    assert edges_result['precision'] == 0.25
    assert edges_result['recall'] == 0.5
    assert rows['image']['visible_edges']['missed'] == [(1, 3)]


def test_visible_room_audit_excludes_unlocalized_openings_and_tracks_recovered_edges():
    boxes = [[20, 20, 100, 140], [100, 20, 200, 140], [94, 40, 106, 60], [94, 90, 106, 110]]
    gt = {**nodes(boxes, ['Kitchen', 'Bedroom', 'OpenSpace', 'OpenSpace']),
          'edges': np.array([[0, 2, CONNECTED], [1, 2, CONNECTED], [0, 3, CONNECTED], [1, 3, CONNECTED]])}
    size = (1024, 500)
    pred, pred_audit = build_graph(nodes(boxes[:3], ['LivingRoom', 'Bedroom', 'OpenSpace']), size)
    mixed, mixed_audit = build_graph(nodes(boxes[:3], ['Kitchen', 'Bedroom', 'OpenSpace']), size)
    rows = audit_localized_edges(pred, pred_audit, mixed, mixed_audit, gt, {2: 'varco', 3: 'varco'})
    assert [(r['annotated'], r['predicted_rooms']['cause'], r['annotated_rooms']['cause']) for r in rows] == [
        ([0, 2], 'room_unmatched', 'hit'), ([1, 2], 'hit', 'hit'),
    ]


def test_visible_passage_test_split_uses_its_own_reference_packet(tmp_path, monkeypatch):
    module = openspace_visible_validation
    manifest = {'mode': 'by-verification', 'imgsz': module.SIZE, 'samples': {'val': ['val.png'], 'test': ['test.png']}}
    monkeypatch.setattr(module, 'read_manifest', lambda _: manifest)
    monkeypatch.setattr(module, 'plan_data', lambda samples, args: {
        name: (args.images / name, (1024, 500), nodes([[20, 20, 36, 100]], ['OpenSpace'])) for name in samples
    })
    monkeypatch.setattr(module, 'render_packet', lambda *args, **kwargs: None)
    val, test = tmp_path / 'val', tmp_path / 'test'
    module.main(['--out', str(val)])
    module.main(['--out', str(test), '--split', 'test'])
    packet = json.loads((test / 'packet.json').read_text())
    assert packet['split'] == 'test'
    assert [row['plan'] for row in packet['sheets']['01']] == ['test.png']
    with pytest.raises(ValueError, match='does not match the test annotations'):
        module.main(['--out', str(test), '--split', 'test', '--reference', str(val / 'visible-reference.tsv')])


def test_window_wall_fallback_adds_only_missing_window_edges():
    data = nodes([[20, 100, 250, 300], [40, 89, 85, 98], [90, 110, 125, 118], [130, 89, 145, 98]],
                 ['Kitchen', 'Window', 'Window', 'Cabinet'])
    baseline, _ = build_graph(data, (1024, 500))
    revised, audit = build_graph(data, (1024, 500), window_wall_margin=WINDOW_WALL_MARGIN)
    assert baseline['edges'].tolist() == [[0, 2, CONTAINS]]
    assert revised['edges'].tolist() == [[0, 1, CONTAINS], [0, 2, CONTAINS]]
    assert [entry['reason'] for entry in audit] == ['window_wall', 'contained', 'insufficient_overlap']
    assert audit[0]['candidates'][0]['wall'] == 'top'
    assert edge_counts(revised, baseline, identity=True, node_class=WINDOW)['contains']['predicted'] == 2
    assert edge_counts(revised, baseline, identity=True, node_class=WINDOW)['contains']['true_positive'] == 1


def test_window_wall_fallback_abstains_on_ambiguity_and_perpendicular_walls():
    data = nodes([[20, 100, 120, 270], [20, 20, 120, 90], [40, 93, 85, 97], [120, 170, 144, 174]],
                 ['Kitchen', 'LivingRoom', 'Window', 'Window'])
    graph, audit = build_graph(data, (1024, 500), window_wall_margin=WINDOW_WALL_MARGIN)
    assert not len(graph['edges'])
    assert audit[0]['reason'] == 'window_ambiguous_wall'
    assert [row['room'] for row in audit[0]['candidates']] == [0, 1]
    assert audit[1]['reason'] == 'window_no_nearby_wall'


def test_out_of_bounds_boxes_fail_instead_of_emitting_invalid_graphml():
    data = nodes([[0, 0, 201, 100]], ['Kitchen'])
    with pytest.raises(ValueError, match='in-bounds'):
        build_graph(data, (200, 100))
