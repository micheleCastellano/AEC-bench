import numpy as np
import pytest

from aec2graph.constants import ROOM_LABELS
from experiments.yolo_rooms_ocr import (TextLine, alias_for, diagnostic_matches, merge_lines, relabel,
                                        to_yolo_box)


@pytest.mark.parametrize(('text', 'expected'), [
    (' Séjour ', 'sejour'), ('K EITTIÖ', None), ('KEITTIÖ', 'keittio'),
    ('BEDROOM #2', 'bedroom'), ('Chambre 5', 'chambre'), ('BED 2', 'bed 2'), ('BED', None),
    ('WC.', 'wc'), ('2H+KT', None), ('LIVING/KITCHEN/DINING', None), ('Hallway marker', None),
])
def test_alias_requires_a_whole_room_label(text, expected):
    assert alias_for(text) == expected


@pytest.mark.parametrize(('rotation', 'rotated_box'), [
    (0, (15, 10, 35, 25)), (90, (10, 165, 25, 185)),
    (180, (165, 75, 185, 90)), (270, (75, 15, 90, 35)),
])
def test_ocr_rotation_is_inverted_before_top_left_letterbox(rotation, rotated_box):
    assert to_yolo_box(rotated_box, rotation, (200, 100), 100) == (7.5, 5, 17.5, 12.5)


def test_multiline_labels_merge_only_when_close_and_aligned():
    lines = [TextLine('LIVING', 93, (10, 10, 40, 20)), TextLine('AREA', 90, (13, 22, 38, 32)),
             TextLine('OPTIONAL', 90, (9, 50, 44, 60)), TextLine('BALCONY', 94, (9, 80, 44, 90))]
    assert list(merge_lines(lines)) == [TextLine('LIVING AREA', 90, (10, 10, 40, 32)), *lines[2:]]


def test_relabel_overrides_one_box_and_preserves_others_on_conflict_or_missing_text():
    bedroom = ROOM_LABELS.index('Bedroom') + 1
    kitchen = ROOM_LABELS.index('Kitchen') + 1
    boxes = np.array([[0, 0, 30, 30], [5, 5, 20, 20], [40, 0, 70, 30], [80, 0, 110, 30]])
    pred = {'boxes': boxes, 'scores': np.array([.9, .7, .8, .6]), 'labels': np.array([bedroom] * 4)}
    texts = [
        {'text': 'Cuisine', 'confidence': 95, 'box': (6, 8, 16, 12)},
        {'text': 'Bath', 'confidence': 97, 'box': (41, 8, 48, 12)},
        {'text': 'Kitchen', 'confidence': 99, 'box': (49, 8, 57, 13)},
        {'text': 'Kitchen', 'confidence': 50, 'box': (81, 8, 88, 12)},
        {'text': 'Kitchen', 'confidence': 99, 'box': (111, 8, 118, 13)},
    ]
    revised, audit = relabel(pred, texts)
    assert revised['labels'].tolist() == [bedroom, kitchen, bedroom, bedroom]
    assert pred['labels'].tolist() == [bedroom] * 4
    assert revised['boxes'] is pred['boxes'] and revised['scores'] is pred['scores']
    assert [entry['reason'] for entry in audit] == ['override', 'conflict', 'conflict', 'low_confidence', 'no_box']
    assert audit[0]['prediction_index'] == 1
    gt = {'boxes': boxes[[0, 1]], 'labels': np.array([bedroom, kitchen])}
    assert [m['outcome'] for m in diagnostic_matches(pred, revised, gt)] == ['unchanged', 'correction']


@pytest.mark.parametrize(('options', 'indices'), [
    ({}, [1, 3, 4]),
    ({'tie_by_score': True}, [0, 3, 4]),
    ({'min_yolo_confidence': 0.25}, [0, 3, None]),
])
def test_validation_rules_only_change_which_box_receives_ocr(options, indices):
    bedroom = ROOM_LABELS.index('Bedroom') + 1
    garage = ROOM_LABELS.index('Garage') + 1
    boxes = np.array([[0, 0, 30, 30], [5, 5, 20, 20], [40, 0, 52, 30], [40, 0, 70, 30], [80, 0, 110, 30]])
    pred = {'boxes': boxes, 'scores': np.array([.25, .01, .95, .4, .24]), 'labels': np.full(len(boxes), bedroom)}
    texts = [{'text': 'Garage', 'confidence': 95, 'box': box} for box in
             [(6, 8, 16, 12), (44, 8, 56, 12), (81, 8, 88, 12)]]

    revised, audit = relabel(pred, texts, **options)

    assert [entry['prediction_index'] for entry in audit] == indices
    assert np.flatnonzero(revised['labels'] == garage).tolist() == [i for i in indices if i is not None]
    assert revised['boxes'] is pred['boxes'] and revised['scores'] is pred['scores']
