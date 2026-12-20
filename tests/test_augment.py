from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip('torch')  # the shared venv without PyTorch skips these tests

from aec2graph.dataset import AECAugment  # noqa: E402


def make_cfg(**kw):
    cfg = dict(FLIP_PROB=0.5, ROT90=True, MAX_ANGLE=0.0, SCALE=[1.0, 1.0], BRIGHTNESS=0.0, CONTRAST=0.0,
               BLUR_PROB=0.0, BLUR_RADIUS=[0.5, 1.0])
    cfg.update(kw)
    return SimpleNamespace(**cfg)


def dark_bbox(image):
    ys, xs = np.nonzero(np.asarray(image)[..., 0] < 128)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=float)


@pytest.mark.parametrize('seed', range(8))
def test_flips_and_rot90_move_boxes_with_the_image(seed):
    arr = np.full((64, 64, 3), 255, dtype=np.uint8)
    arr[10:20, 5:30] = 0
    image, boxes = AECAugment(make_cfg(), seed=seed)(Image.fromarray(arr), np.array([[5, 10, 30, 20]], dtype=float))
    np.testing.assert_allclose(boxes[0], dark_bbox(image))


@pytest.mark.parametrize('seed', range(4))
def test_scale_keeps_objects_inside_their_box(seed):
    arr = np.full((128, 128, 3), 255, dtype=np.uint8)
    arr[30:50, 40:90] = 0
    aug = AECAugment(make_cfg(FLIP_PROB=0.0, ROT90=False, MAX_ANGLE=2.0, SCALE=[0.8, 0.9]), seed=seed)
    image, boxes = aug(Image.fromarray(arr), np.array([[40, 30, 90, 50]], dtype=float))
    dark = dark_bbox(image)
    assert (dark[:2] >= boxes[0, :2] - 1.5).all() and (dark[2:] <= boxes[0, 2:] + 1.5).all()
    assert np.asarray(image)[0, 0].tolist() == [255, 255, 255]  # the uncovered border is white like the letterbox
