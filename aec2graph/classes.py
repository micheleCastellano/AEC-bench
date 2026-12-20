"""Node classes of a dataset: all the annotated labels or a grouping read from a YAML class map.

A class map lists, for every class of the model, the annotated labels it contains (order = class ids)::

    room: [Bedroom, Garage, ...]
    door: [Doors]

Every label of ``constants.NODE_LABELS`` must appear exactly once, and a class cannot mix room and item
labels: the room/item distinction is used by the metrics.
"""
import yaml

from .constants import NODE_LABELS, ROOM_LABELS


def build_classes(class_map=None):
    """Return ``(node_classes, room_classes, label_to_id)``; ``class_map`` is a dict, a YAML path or None
    (one class per annotated label)."""
    if class_map is None:
        class_map = {label: [label] for label in NODE_LABELS}
    elif isinstance(class_map, str):
        with open(class_map) as f:
            class_map = yaml.safe_load(f)
    label_to_id, room_classes = {}, []
    for k, (name, labels) in enumerate(class_map.items(), 1):
        if not labels:
            raise ValueError(f'class {name!r} has no labels')
        for label in labels:
            if label not in NODE_LABELS:
                raise ValueError(f'class {name!r}: unknown label {label!r}')
            if label in label_to_id:
                raise ValueError(f'label {label!r} is mapped to more than one class')
            label_to_id[label] = k
        rooms = {label in ROOM_LABELS for label in labels}
        if len(rooms) > 1:
            raise ValueError(f'class {name!r} mixes room and item labels')
        if rooms == {True}:
            room_classes.append(name)
    missing = [label for label in NODE_LABELS if label not in label_to_id]
    if missing:
        raise ValueError(f'labels not mapped to any class: {missing}')
    return list(class_map), room_classes, label_to_id
