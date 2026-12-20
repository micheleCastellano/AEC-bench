"""Image -> GraphML: predicts the graph of one or more floor plans with a trained checkpoint.

Run from the repository root::

    python -m methods.relationformer.predict --checkpoint trained_weights/relationformer/runs/run1/best.pt \
        --out results/relationformer/run1/predict data/all-images/2000-0001.png [more images or directories]

Every image is letterboxed like in ``aec2graph-preprocess`` (``DATA.IMAGE_SIZE`` of the checkpoint) and the
graph is written to ``<out>/<image name>.graphml`` in pixels of the original image, with the AEC-bench layout
(``label``, ``xmin``, ``ymin``, ``xmax``, ``ymax`` on the nodes, ``edge_label`` on the edges) plus the
confidences ``score`` and ``edge_score``.
"""
import argparse
import os

import numpy as np
import torch

from aec2graph.dataset import IMAGENET_MEAN, IMAGENET_STD
from aec2graph.graphml import write_graphml
from aec2graph.preprocess import letterbox, load_rgb

from .engine import autocast_context, load_trained_model
from .inference import graph_infer

IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('inputs', nargs='+', help='images or directories of images')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--config', default=None, help='override the configuration stored in the checkpoint')
    p.add_argument('--out', required=True, help='output directory of the GraphML files')
    p.add_argument('--node-thresh', type=float, default=None, help='overrides EVAL.NODE_THRESH')
    p.add_argument('--edge-thresh', type=float, default=None, help='overrides EVAL.EDGE_THRESH')
    p.add_argument('--device', default='cuda')
    return p.parse_args()


def list_images(inputs):
    images = []
    for path in inputs:
        if os.path.isdir(path):
            images += sorted(os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(IMAGE_EXTENSIONS))
        else:
            images.append(path)
    return images


@torch.no_grad()
def predict_image(model, config, path, device, node_thresh, edge_thresh):
    """Graph of the image ``path`` in pixels of the original image (numpy arrays, see ``graph_infer``)."""
    image = load_rgb(path)
    canvas, scale = letterbox(image, int(config.DATA.IMAGE_SIZE))
    x = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).permute(2, 0, 1)
    x = ((x - IMAGENET_MEAN) / IMAGENET_STD).to(device)
    with autocast_context(config, device):
        h, out = model([x])
        graph = graph_infer(h, out, model.relation_embed, node_thresh=node_thresh, edge_thresh=edge_thresh,
                            max_edges=config.EVAL.MAX_EDGES)[0]
    w, hgt = image.size
    graph['boxes'] = np.clip(graph['boxes'] * canvas.width / scale, 0, [w, hgt, w, hgt])
    return graph


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model, config = load_trained_model(args.checkpoint, device, args.config)
    node_thresh = config.EVAL.NODE_THRESH if args.node_thresh is None else args.node_thresh
    edge_thresh = config.EVAL.EDGE_THRESH if args.edge_thresh is None else args.edge_thresh
    os.makedirs(args.out, exist_ok=True)
    for path in list_images(args.inputs):
        g = predict_image(model, config, path, device, node_thresh, edge_thresh)
        dest = os.path.join(args.out, os.path.splitext(os.path.basename(path))[0] + '.graphml')
        write_graphml(dest, g['boxes'], g['labels'], g['edges'], config.DATA.NODE_CLASSES, config.DATA.EDGE_CLASSES,
                      node_scores=g['scores'], edge_scores=g['edge_scores'])
        print(f'{path}: {len(g["labels"])} nodes, {len(g["edges"])} edges -> {dest}')


if __name__ == '__main__':
    main()
