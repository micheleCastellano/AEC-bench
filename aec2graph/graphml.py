"""Reading and writing of AEC-bench GraphML graphs (layout of experiments/label_studio_to_graphml.py)."""
import xml.etree.ElementTree as ET

import numpy as np

from .constants import EDGE_CLASSES

NS = '{http://graphml.graphdrawing.org/xmlns}'
COORDS = ('xmin', 'ymin', 'xmax', 'ymax')


def read_graphml(path):
    """Return (boxes [N,4] xyxy float in image pixels, labels: list of N label names, edges [E,3] int (i, j, cls)).

    ``cls`` is the 1-based index in ``EDGE_CLASSES``. Edges are undirected: duplicates and self loops are
    removed and every edge is stored once with i < j. ``meta.text`` (surfaces) is ignored.
    """
    root = ET.parse(path).getroot()
    keys = {k.get('id'): k.get('attr.name') for k in root.iter(NS + 'key')}
    graph = root.find(NS + 'graph')

    index, boxes, labels = {}, [], []
    for node in graph.iter(NS + 'node'):
        data = {keys[d.get('key')]: d.text for d in node.findall(NS + 'data')}
        index[node.get('id')] = len(boxes)
        boxes.append([float(data[k]) for k in COORDS])
        labels.append(data['label'])

    edges = {}
    for edge in graph.iter(NS + 'edge'):
        s, t = edge.get('source'), edge.get('target')
        if s == t:
            continue
        data = {keys[d.get('key')]: d.text for d in edge.findall(NS + 'data')}
        label = data.get('edge_label')
        if label not in EDGE_CLASSES:
            raise ValueError(f'{path}: unknown edge label {label!r}')
        i, j = sorted((index[s], index[t]))
        edges[(i, j)] = EDGE_CLASSES.index(label) + 1

    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    edges = np.asarray([[i, j, c] for (i, j), c in edges.items()], dtype=np.int64).reshape(-1, 3)
    return boxes, labels, edges


def write_graphml(path, boxes, labels, edges, node_classes, edge_classes=EDGE_CLASSES, node_scores=None,
                  edge_scores=None):
    """Write a predicted graph: ``labels`` and ``edges[:, 2]`` are 1-based ids of ``node_classes``/``edge_classes``."""
    root = ET.Element('graphml', xmlns='http://graphml.graphdrawing.org/xmlns')
    key_defs = [('label', 'node', 'string')] + [(c, 'node', 'double') for c in COORDS] + [
        ('score', 'node', 'double'), ('edge_label', 'edge', 'string'), ('edge_score', 'edge', 'double')]
    for name, kfor, typ in key_defs:
        ET.SubElement(root, 'key', id=name, attrib={'for': kfor, 'attr.name': name, 'attr.type': typ})
    graph = ET.SubElement(root, 'graph', edgedefault='undirected')
    for n, (box, lab) in enumerate(zip(boxes, labels)):
        node = ET.SubElement(graph, 'node', id=f'n{n}')
        ET.SubElement(node, 'data', key='label').text = node_classes[int(lab) - 1]
        for name, value in zip(COORDS, box):
            ET.SubElement(node, 'data', key=name).text = f'{float(value):.2f}'
        if node_scores is not None:
            ET.SubElement(node, 'data', key='score').text = f'{float(node_scores[n]):.4f}'
    for e, (i, j, c) in enumerate(edges):
        edge = ET.SubElement(graph, 'edge', source=f'n{int(i)}', target=f'n{int(j)}')
        ET.SubElement(edge, 'data', key='edge_label').text = edge_classes[int(c) - 1]
        if edge_scores is not None:
            ET.SubElement(edge, 'data', key='edge_score').text = f'{float(edge_scores[e]):.4f}'
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding='utf-8', xml_declaration=True)
