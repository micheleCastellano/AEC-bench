import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from aec2graph.classes import build_classes
from aec2graph.constants import ITEM_LABELS, NODE_LABELS, ROOM_LABELS
from aec2graph.metrics import GraphEvaluator, coco_ap, ranked_ap

ROOT = Path(__file__).resolve().parents[1]
NODE_CLASSES, ROOM_CLASSES, LABEL_TO_ID = build_classes()
EDGE_CLASSES = ['connected_to', 'contains']
BEDROOM, DOOR, BED = (LABEL_TO_ID[k] for k in ('Bedroom', 'Doors', 'Bed'))
BOXES = np.array([[0, 0, 100, 100], [95, 40, 105, 60], [10, 10, 40, 30]], dtype=float)
LABELS = np.array([BEDROOM, DOOR, BED])
GT = {'boxes': BOXES, 'labels': LABELS, 'edges': np.array([[0, 1, 1], [0, 2, 2]])}


def evaluator(**kw):
    return GraphEvaluator(NODE_CLASSES, ROOM_CLASSES, EDGE_CLASSES, **kw)


def pred(edges, edge_scores, order=(0, 1, 2), labels=LABELS):
    order = list(order)
    return {'boxes': BOXES[order], 'labels': np.asarray(labels)[order], 'scores': np.full(3, 0.9),
            'edges': np.asarray(edges).reshape(-1, 3), 'edge_scores': np.asarray(edge_scores, dtype=float)}


def test_constants_match_label_studio_config():
    xml = (ROOT / 'doc' / 'label-studio-config.xml').read_text(encoding='utf-8')
    blocks = dict(re.findall(r'<RectangleLabels name="(\w+)".*?>(.*?)</RectangleLabels>', xml, re.S))
    labels = {k: re.findall(r'<label value="(\w+)"', v, re.I) for k, v in blocks.items()}
    assert labels == {'room': ROOM_LABELS, 'item': ITEM_LABELS}


def test_grouped_class_map_covers_every_label():
    classes, rooms, label_to_id = build_classes(str(ROOT / 'configs' / 'classes' / 'grouped.yaml'))
    assert classes == ['room', 'door', 'window', 'openspace', 'item'] and rooms == ['room']
    assert set(label_to_id) == set(NODE_LABELS)


@pytest.mark.parametrize('class_map, error', [
    ({'a': ['Bedroom', 'Doors']}, 'mixes room and item'),
    ({'a': ['Bedroom'], 'b': ['Bedroom']}, 'more than one class'),
    ({'a': ['Bedroom']}, 'not mapped'),
])
def test_invalid_class_maps_are_rejected(class_map, error, tmp_path):
    path = tmp_path / 'map.yaml'
    path.write_text(yaml.safe_dump(class_map))
    with pytest.raises(ValueError, match=error):
        build_classes(str(path))


def test_perfect_prediction_scores_one():
    ev = evaluator()
    ev.add(pred([[0, 1, 1], [0, 2, 2]], [0.9, 0.8]), GT)
    res = ev.summarize()
    for k in ('room_mAP', 'item_mAP', 'node_mAP', 'room_AP', 'item_AP', 'node_AP', 'edge_mAP'):
        assert res[k] == pytest.approx(1.0), k
    assert np.isnan(res['AP_node/Kitchen'])  # no ground truth: left out of the means


def test_room_and_item_metrics_are_separate():
    # the bed is predicted as a kitchen (a room class): items lose their AP, rooms get a false positive
    ev = evaluator()
    ev.add(pred([[0, 1, 1], [0, 2, 2]], [0.9, 0.8], labels=[BEDROOM, DOOR, LABEL_TO_ID['Kitchen']]), GT)
    res = ev.summarize()
    assert res['AP_node/Bed'] == 0.0
    assert res['item_AP'] == pytest.approx(coco_ap([0.9], [True], 2))
    assert res['room_AP'] == pytest.approx(1.0)  # the true room has the same score and is ranked first
    assert ev.det['room']['tp'] == [True, False]
    assert res['node_AP'] == pytest.approx(1.0)  # class agnostic over all the nodes
    assert res['edge_mAP'] == pytest.approx(1.0)  # edges only depend on the matched boxes


def test_edge_map_follows_algorithm_a1():
    # permuted predicted nodes: the Hungarian matching on the boxes has to undo the permutation
    ev = evaluator()
    p = pred([[1, 0, 1], [2, 1, 1]], [0.9, 0.8], order=(2, 1, 0))  # (door, bed) is wrong, (room, door) is right
    ev.add(p, GT)
    res = ev.summarize()
    assert res['AP_edge/connected_to'] == pytest.approx(ranked_ap([0.9, 0.8], [False, True], 1)) == 0.5
    assert res['AP_edge/contains'] == 0.0  # (room, bed) missed


def test_ignored_class_is_left_out():
    ev = evaluator(ignore_classes=['Bed'])
    ev.add(pred([[0, 1, 1]], [0.9], labels=[BEDROOM, DOOR, LABEL_TO_ID['Chair']]), GT)
    res = ev.summarize()
    assert 'AP_node/Bed' not in res
    assert np.isnan(res['AP_node/Chair'])  # the chair on the ignored bed is dropped, not a FP
    assert res['item_AP'] == pytest.approx(1.0) and res['edge_mAP'] == pytest.approx(1.0)


def test_evaluator_state_round_trip():
    ev = evaluator(ignore_classes=['Bed'])
    ev.add(pred([[0, 1, 1]], [0.9]), GT)
    restored = GraphEvaluator.from_state(ev.state())
    assert restored.ignore_classes == ('Bed',) and restored.summarize() == pytest.approx(ev.summarize(), nan_ok=True)
