"""Shared detector inference and training settings for ModPipe."""

import json

import numpy as np

SIZE = 1024
IOU = 0.50
PRED_CONF = 0.001
OVERLAY_CONF = 0.25
NMS_IOU = 0.70
MAX_DET = 300


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def graph(boxes=(), labels=(), scores=()):
    return {'boxes': np.asarray(boxes, dtype=float).reshape(-1, 4), 'labels': np.asarray(labels, dtype=int),
            'scores': np.asarray(scores, dtype=float), 'edges': [], 'edge_scores': []}


def load_model(weights, labels):
    from ultralytics import YOLO

    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = YOLO(str(weights), task='detect')
    if model.names != dict(enumerate(labels)):
        raise ValueError(f'{weights}: class names do not match {len(labels)} expected labels')
    return model


def infer(model, image, device, cap=MAX_DET):
    result, = model.predict(image, imgsz=SIZE, device=device, conf=PRED_CONF, iou=NMS_IOU, max_det=cap, verbose=False)
    return graph(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy().astype(int) + 1,
                 result.boxes.conf.cpu().numpy())


def train_detector(config, out, *, model, imgsz, epochs, batch, device, workers, seed):
    from ultralytics import YOLO

    out = out.resolve()
    if out.exists():
        raise FileExistsError(out)
    detector = YOLO(str(model), task='detect')
    detector.train(data=str(config.resolve()), imgsz=imgsz, epochs=epochs, batch=batch,
                   device=device, workers=workers, seed=seed, deterministic=True, mosaic=0.0,
                   project=str(out.parent), name=out.name)
    best = out / 'weights' / 'best.pt'
    if not best.is_file() or best.stat().st_size == 0:
        raise RuntimeError(f'Training did not produce {best}')
    print(f'Best validation checkpoint: {best}', flush=True)
    return best
