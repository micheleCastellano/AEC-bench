"""Samples of a split written by ``aec2graph.preprocess`` (no PyTorch dependency)."""
import json
import os


class GraphSet:
    """``samples`` (one per plan) and ``meta`` of ``<root>/<split>.json``; ``sources`` keeps only these sources."""

    def __init__(self, root, split, sources=None):
        with open(os.path.join(root, f'{split}.json')) as f:
            data = json.load(f)
        self.root = root
        self.meta = data['meta']
        self.samples = data['samples']
        if sources:
            self.samples = [s for s in self.samples if s['source'] in sources]

    def __len__(self):
        return len(self.samples)
