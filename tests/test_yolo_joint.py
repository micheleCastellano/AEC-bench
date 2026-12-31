import json

import numpy as np
import pytest
import yaml
from PIL import Image

from aec2graph.constants import ITEM_LABELS, NODE_LABELS, ROOM_LABELS
from experiments.yolo_items import graph
from experiments.yolo_joint import detection_summary, group_nodes, main
from experiments.yolo_rooms import read_ground_truth


def test_joint_dataset_merges_labels_and_rejects_mismatched_images(tmp_path):
    rooms, items, out = (tmp_path / d for d in ('rooms', 'items', 'joint'))
    samples, item_plans = {}, {}
    for split in ('train', 'val', 'test'):
        filename = f'{split}.png'
        samples[split] = [{'image': filename, 'original': f'{split}.jpg'}]
        item_plans[split] = {filename: {'original': f'{split}.jpg', 'scale': 1.0, 'size': [1024, 800]}}
        for root, classes, name in [(rooms, ROOM_LABELS, 'Kitchen'), (items / 'full', ITEM_LABELS, 'Doors')]:
            (root / 'images' / split).mkdir(parents=True)
            (root / 'labels' / split).mkdir(parents=True)
            Image.new('RGB', (32, 32), 'white').save(root / 'images' / split / filename)
            (root / 'labels' / split / f'{split}.txt').write_text(f'{classes.index(name)} 0.25 0.25 0.25 0.25\n')
    for root, classes in ((rooms, ROOM_LABELS), (items / 'full', ITEM_LABELS)):
        (root / 'data.yaml').write_text(yaml.safe_dump({'names': classes}))
    (rooms / 'splits.json').write_text(json.dumps({'mode': 'by-verification', 'seed': 42, 'imgsz': 1024,
                                                  'samples': samples}))
    (items / 'items.json').write_text(json.dumps({'imgsz': 1024, 'seed': 42, 'plans': item_plans}))

    args = ['prepare', '--rooms', str(rooms), '--items', str(items), '--out']
    main([*args, str(out)])
    for split in samples:
        gt = read_ground_truth(out / 'labels' / split / f'{split}.txt', 1024)
        assert gt['labels'].tolist() == [NODE_LABELS.index(name) + 1 for name in ('Kitchen', 'Doors')]
        np.testing.assert_array_equal(gt['boxes'], [[128, 128, 384, 384]] * 2)
    Image.new('RGB', (32, 32), 'black').save(items / 'full/images/test/test.png')
    with pytest.raises(ValueError, match='input images differ'):
        main([*args, str(tmp_path / 'mismatch')])


def test_joint_metrics_separate_room_and_item_labels_and_count_opening_duplicates():
    kitchen, door = (NODE_LABELS.index(c) + 1 for c in ('Kitchen', 'Doors'))
    target = graph([[0, 0, 120, 120], [100, 100, 110, 110]], [kitchen, door])
    prediction = graph([[0, 0, 120, 120], [100, 100, 110, 110], [101, 100, 111, 110]],
                       [kitchen, door, door], [0.98, 0.89, 0.70])
    rooms, items = (detection_summary({'sample': target}, {'sample': group_nodes(prediction, group)}, group)
                    for group in ('rooms', 'items'))
    assert rooms['classes']['Kitchen'] == {'annotated': 1, 'AP50': pytest.approx(1)}
    assert 'Doors' not in rooms['classes']
    assert items['openings_at_0.25']['Doors'] == {'matched_with_type': 1, 'unmatched_predictions': 1}
    assert items['small_recall_at_0.25']['matched'] == 1
