import json
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from aec2graph.classes import build_classes
from aec2graph.evaluate import run_evaluation
from aec2graph.graphml import read_graphml, write_graphml
from aec2graph.graphset import GraphSet
from aec2graph.preprocess import image_source, letterbox, main, split_images

NODE_CLASSES, _, LABEL_TO_ID = build_classes()


def test_split_is_stratified_by_source():
    names = [f'2000-{k:04d}.png' for k in range(20)] + [f'5000_{k:04d}.png' for k in range(5)]
    split = split_images(names, 0.15, 0.15, seed=0)
    counts = Counter((image_source(n), s) for n, s in split.items())
    assert counts == {('2000', 'test'): 3, ('2000', 'val'): 3, ('2000', 'train'): 14,
                      ('5000', 'test'): 1, ('5000', 'val'): 1, ('5000', 'train'): 3}
    assert split == split_images(list(reversed(names)), 0.15, 0.15, seed=0)


def test_letterbox_keeps_the_aspect_ratio_top_left():
    canvas, scale = letterbox(Image.new('RGB', (400, 100), 'black'), 200)
    arr = np.asarray(canvas)
    assert canvas.size == (200, 200) and scale == 0.5
    assert (arr[:50] == 0).all() and (arr[50:] == 255).all()


def write_plan(folder, name, size):
    Image.new('RGB', size, 'white').save(folder / 'images' / f'{name}.png')
    boxes = np.array([[10, 20, 310, 220], [300, 100, 320, 140], [50, 50, 90, 80]], dtype=float)
    labels = np.array([LABEL_TO_ID['Kitchen'], LABEL_TO_ID['Doors'], LABEL_TO_ID['Stove']])
    write_graphml(folder / 'graphml' / f'{name}.graphml', boxes, labels, np.array([[0, 1, 1], [0, 2, 2]]),
                  NODE_CLASSES)
    return boxes


def test_preprocess_and_graphml_round_trip(tmp_path):
    for d in ('images', 'graphml'):
        (tmp_path / d).mkdir()
    boxes = {f'1000-{k}': write_plan(tmp_path, f'1000-{k}', (800, 400)) for k in range(4)}
    out = tmp_path / 'out'
    main(['--images', str(tmp_path / 'images'), '--graphs', str(tmp_path / 'graphml'), '--out', str(out),
          '--size', '200', '--test-frac', '0.25', '--val-frac', '0.25', '--workers', '1'])

    test = GraphSet(str(out), 'test')
    assert len(test) == 1 and test.meta['room_classes'][0] == 'Bedroom'
    sample = test.samples[0]
    assert sample['scale'] == 0.25 and sample['size'] == [800, 400]
    np.testing.assert_allclose(sample['boxes'], boxes[sample['image'][:-4]] * 0.25)
    with open(out / 'train.json') as f:
        assert len(json.load(f)['samples']) == 2
    assert Image.open(out / sample['file']).size == (200, 200)

    # a perfect prediction is written back in pixels of the original image
    gt = {k: np.asarray(sample[k]) for k in ('boxes', 'labels', 'edges')}
    pred = {**gt, 'scores': np.ones(3), 'edge_scores': np.ones(2)}
    res = run_evaluation({0: pred}, test, 0.5, out=str(tmp_path / 'res'), save_graphs=True, save_overlays=True)
    assert res['plans']['all']['edge_mAP'] == pytest.approx(1.0) and set(res['plans']) == {'all', '1000'}
    b, labels, edges = read_graphml(tmp_path / 'res' / 'graphs' / (sample['image'][:-4] + '.graphml'))
    np.testing.assert_allclose(b, boxes[sample['image'][:-4]], atol=0.01)
    assert labels == ['Kitchen', 'Doors', 'Stove'] and edges.tolist() == [[0, 1, 1], [0, 2, 2]]
    overlay = Image.open(tmp_path / 'res' / 'overlays' / (sample['image'][:-4] + '.png'))
    assert overlay.size == (800, 400) and len(set(overlay.getdata())) > 1  # drawn on the original image


def test_unknown_labels_are_rejected(tmp_path):
    for d in ('images', 'graphml'):
        (tmp_path / d).mkdir()
    write_plan(tmp_path, 'a-1', (100, 100))
    path = tmp_path / 'graphml' / 'a-1.graphml'
    path.write_text(path.read_text().replace('Stove', 'Spaceship'))
    with pytest.raises(ValueError, match='Spaceship'):
        main(['--images', str(tmp_path / 'images'), '--graphs', str(tmp_path / 'graphml'),
              '--out', str(tmp_path / 'out'), '--workers', '1'])
