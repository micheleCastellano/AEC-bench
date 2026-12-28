import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aec2graph.constants import NODE_LABELS, ROOM_LABELS
from aec2graph.graphml import write_graphml
from aec2graph.preprocess import split_images
from experiments.yolo_rooms import evaluate_predictions, main, read_ground_truth


@pytest.mark.parametrize('mode', ['current', 'by-verification'])
def test_room_experiment_exports_and_evaluates_the_selected_split(tmp_path, mode):
    images, graphs, out = (tmp_path / name for name in ('images', 'graphs', 'dataset'))
    images.mkdir()
    graphs.mkdir()
    rows = ['immagine,controllato']
    for i in range(14):
        name = f'{1000 if i < 7 else 2000}-{i:02}.png'
        verified = i % 2 == 0
        rows.append(f'{name},{"true" if verified else ""}')
        Image.new('RGB', (128, 64), 'white').save(images / name)
        labels = ['Kitchen' if verified else 'Bedroom', 'Doors']
        write_graphml(graphs / Path(name).with_suffix('.graphml'), [[16, 8, 80, 48], [10, 8, 20, 28]],
                      [NODE_LABELS.index(label) + 1 for label in labels], [[0, 1, 1]], NODE_LABELS)
    status = tmp_path / 'status.csv'
    status.write_text('\n'.join(rows), encoding='ascii')

    main(['prepare', '--images', str(images), '--graphs', str(graphs), '--status', str(status),
          '--split', mode, '--out', str(out), '--imgsz', '64'])
    manifest = json.loads((out / 'splits.json').read_text(encoding='utf-8'))
    samples = manifest['samples']
    assignment = {plan['original']: split for split, plans in samples.items() for plan in plans}
    assert len(assignment) == sum(map(len, samples.values())) == 14
    if mode == 'current':
        assert assignment == split_images([p.name for p in images.iterdir()], 0.15, 0.15, 42)
    else:
        assert all(Counter(s['verified'] for s in samples[split]) == {True: n, False: n}
                   for split, n in [('train', 5), ('val', 1), ('test', 1)])

    predictions = []
    for sample in samples['test']:
        name = sample['image']
        gt = read_ground_truth(out / 'labels' / 'test' / Path(name).with_suffix('.txt'), 64)
        np.testing.assert_allclose(gt['boxes'], [[8, 4, 40, 24]])
        assert gt['labels'].tolist() == [ROOM_LABELS.index('Kitchen' if sample['verified'] else 'Bedroom') + 1]
        predictions.append((name, {'boxes': gt['boxes'], 'labels': np.array([ROOM_LABELS.index('Bedroom') + 1]),
                                   'scores': np.array([0.6 if sample['verified'] else 0.9])}))

    report_dir = tmp_path / 'eval'
    report = evaluate_predictions(out, report_dir, manifest, predictions)
    assert report['all']['room_AP'] == pytest.approx(1.0)
    assert report['all']['n_images'] == len(samples['test'])
    assert {p.name for p in (report_dir / 'overlays').glob('*.png')} == {n for n, _ in predictions}
    if mode == 'current':
        assert set(report) == {'all'}
    else:
        assert report['all']['room_mAP'] == pytest.approx(0.5)
        assert report['verified']['room_AP'] == pytest.approx(1.0)
        assert report['verified']['AP_by_class']['Kitchen'] == 0.0
        assert report['verified']['AP_by_class']['Bedroom'] is None
        assert report['unverified']['AP_by_class']['Bedroom'] == pytest.approx(1.0)
