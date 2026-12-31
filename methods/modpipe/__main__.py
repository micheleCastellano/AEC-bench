"""Train both ModPipe detectors, then evaluate the modular graph on the held-out test split."""

import argparse
from contextlib import nullcontext
from pathlib import Path

from aec2graph.constants import ITEM_LABELS, NODE_LABELS, ROOM_LABELS
from aec2graph.metrics import GraphEvaluator
from aec2graph.preprocess import load_rgb
from methods.modpipe.metrics import edge_counts, plan_data, summarize
from methods.modpipe.ocr import DEFAULT_TESSDATA, open_ocr
from methods.modpipe.predict import (
    APERTURE_MARGIN,
    ROOM_FRACTION,
    WINDOW_WALL_GAP,
    WINDOW_WALL_MARGIN,
    predict_graph,
    save_graph,
)
from methods.modpipe.rooms import DEFAULT_STATUS, finite_or_none, prepare
from methods.modpipe.yolo import (
    IOU,
    MAX_DET,
    NMS_IOU,
    OVERLAY_CONF,
    PRED_CONF,
    SIZE,
    load_model,
    train_detector,
    write_json,
)

GROUPS = {'rooms': ROOM_LABELS, 'items': ITEM_LABELS}


def evaluate_test(args, manifest, weights, ocr_api):
    from ultralytics import __version__

    datasets = plan_data(manifest['samples']['test'], args)
    models = tuple(load_model(weights[group], classes) for group, classes in GROUPS.items())
    nodes = GraphEvaluator(NODE_LABELS, ROOM_LABELS, [], IOU)
    per_image = {}
    out = args.out / 'test'
    for name, (path, _, target) in datasets.items():
        with load_rgb(path) as image:
            graph, audit = predict_graph(models, path, image, args.device, ocr_api=ocr_api, window_wall=args.window_wall)
            save_graph(out, name, image, graph, audit)
        per_image[name] = edge_counts(graph, target)
        nodes.add({**graph, 'edges': [], 'edge_scores': []}, {**target, 'edges': []})
        print(f'test/{name}: {len(graph["labels"])} nodes, {len(graph["edges"])} edges', flush=True)

    edges = summarize(per_image)
    write_json(out / 'metrics.json', {
        'split': 'test', 'split_mode': manifest['mode'], 'n_plans': len(datasets),
        'manifest': '../data/rooms/splits.json', 'ultralytics': __version__,
        'weights': {group: str(path) for group, path in weights.items()},
        'iou': IOU, 'node_confidence': OVERLAY_CONF, 'inference_confidence': PRED_CONF, 'nms_iou': NMS_IOU,
        'max_detections_per_model': MAX_DET, 'ocr_b': args.ocr_b,
        'room_fraction': ROOM_FRACTION, 'aperture_margin': APERTURE_MARGIN,
        'window_wall_margin': WINDOW_WALL_MARGIN if args.window_wall else None, 'window_wall_gap': WINDOW_WALL_GAP,
        'nodes_at_operating_point': {k: finite_or_none(v) for k, v in nodes.summarize().items()
                                     if k != 'edge_mAP' and (k.endswith(('_AP', '_mAP')) or k.startswith('AP_node/'))},
        'edges': edges, 'per_image': per_image,
    })
    for relation, metrics in edges.items():
        print(f'{relation}: precision={metrics["precision"]:.2%}, recall={metrics["recall"]:.2%}, F1={metrics["f1"]:.2%}')
    print(f'Test metrics: {out / "metrics.json"}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='new directory for datasets, checkpoints and test results')
    parser.add_argument('--images', type=Path, default=Path('data/all-images'))
    parser.add_argument('--graphs', type=Path, default=Path('data/graphml'))
    parser.add_argument('--status', type=Path, default=DEFAULT_STATUS)
    parser.add_argument('--split', choices=('by-verification', 'current'), default='by-verification')
    parser.add_argument('--model', type=Path, default=Path('yolo11s.pt'), help='local pretrained YOLO11s weights')
    parser.add_argument('--epochs', type=int, default=100, help='epochs per detector')
    parser.add_argument('--room-batch', type=int, default=2)
    parser.add_argument('--item-batch', type=int, default=8)
    parser.add_argument('--room-workers', type=int, default=0)
    parser.add_argument('--item-workers', type=int, default=4)
    parser.add_argument('--device', default='0')
    parser.add_argument('--ocr-b', action='store_true')
    parser.add_argument('--tessdata', type=Path, default=DEFAULT_TESSDATA)
    parser.add_argument('--window-wall', action='store_true')
    args = parser.parse_args(argv)
    if min(args.epochs, args.room_batch, args.item_batch) < 1 or min(args.room_workers, args.item_workers) < 0:
        parser.error('epochs and batch sizes must be positive; worker counts cannot be negative')
    if not args.model.is_file():
        parser.error(f'pretrained weights not found: {args.model}')
    if args.out.exists():
        parser.error(f'output directory already exists: {args.out}')

    with open_ocr(args.tessdata) if args.ocr_b else nullcontext() as api:
        data = args.out / 'data'
        manifest = prepare(args.images, args.graphs, args.status, data / 'rooms', args.split, SIZE,
                           items_out=data / 'items')
        weights = {}
        for group, batch, workers in (('rooms', args.room_batch, args.room_workers),
                                      ('items', args.item_batch, args.item_workers)):
            print(f'Training {group}', flush=True)
            weights[group] = train_detector(
                data / group / 'data.yaml', args.out / 'train' / group, model=args.model,
                imgsz=manifest['imgsz'], seed=manifest['seed'], epochs=args.epochs,
                batch=batch, device=args.device, workers=workers,
            )
        evaluate_test(args, manifest, weights, api)


if __name__ == '__main__':
    main()
