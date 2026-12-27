import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit


GRAPHML = "http://graphml.graphdrawing.org/xmlns"
XSI = "http://www.w3.org/2001/XMLSchema-instance"
CONFIG = Path(__file__).resolve().parents[1] / "doc" / "label-studio-config.xml"
PASSAGES = {"Doors", "OpenSpace"}
COORDINATES = ("xmin", "ymin", "xmax", "ymax")


@dataclass
class Node:
    position: int
    kind: str
    label: str
    bounds: tuple[float, float, float, float]
    surface: list[str] | None

    def __str__(self):
        return f"{self.position} ({self.label})"


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected a finite number")
    return value


def parse_node(row, position, classes):
    kind = row["from_name"]
    value = row["value"]
    labels = value["rectanglelabels"]
    if not isinstance(labels, list) or len(labels) != 1 or not isinstance(labels[0], str):
        raise ValueError("a node must have exactly one label")
    label = labels[0]
    if label not in classes.get(kind, set()):
        raise ValueError(f"class {label!r} is not allowed for {kind!r}")
    if row["to_name"] != "image" or row.get("image_rotation", 0) or value.get("rotation", 0):
        raise ValueError("expected an unrotated rectangle on 'image'")
    image_width = number(row["original_width"])
    image_height = number(row["original_height"])
    x, y, width, height = (number(value[k]) for k in ("x", "y", "width", "height"))
    if (min(image_width, image_height, width, height) <= 0 or min(x, y) < 0
            or x + width > 100 or y + height > 100):
        raise ValueError("bounding box must have positive size and be inside the image")
    surface = row.get("meta", {}).get("text") if kind == "room" else None
    if surface is not None and (
        not isinstance(surface, list) or not all(isinstance(s, str) for s in surface)
    ):
        raise ValueError("meta.text must be a list of strings")
    return Node(position, kind, label, (
        x * image_width / 100, y * image_height / 100,
        (x + width) * image_width / 100, (y + height) * image_height / 100,
    ), surface)


def validate(rows, classes):
    nodes = {}
    known_ids = set()
    errors = []
    position = 0
    for row in rows:
        if row.get("type") == "relation":
            continue
        position += 1
        node_id = row.get("id")
        try:
            if row.get("type") != "rectanglelabels":
                raise ValueError(f"unsupported result type {row.get('type')!r}")
            if not isinstance(node_id, str) or not node_id:
                raise ValueError("missing or invalid node ID")
            if node_id in known_ids:
                raise ValueError("duplicate node ID")
            known_ids.add(node_id)
            nodes[node_id] = parse_node(row, position, classes)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            errors.append(f"node {position} (ID {node_id!r}): {exc}")
    if not position:
        errors.append("annotation contains no nodes")

    adjacency = defaultdict(set)
    edges = []
    seen = set()
    duplicates = 0
    for position, row in enumerate(rows, 1):
        if row.get("type") != "relation":
            continue
        source, target = row.get("from_id"), row.get("to_id")
        if not all(isinstance(i, str) and i in known_ids for i in (source, target)):
            errors.append(f"result {position}: unknown endpoint ({source!r}, {target!r})")
            continue
        if source not in nodes or target not in nodes:
            continue
        edge = frozenset((source, target))
        if edge in seen:
            duplicates += 1
            continue
        seen.add(edge)
        a, b = nodes[source], nodes[target]
        if {a.kind, b.kind} != {"room", "item"}:
            errors.append(f"result {position}: {a} -> {b}: an edge must join a room and an item")
            continue
        item = a if a.kind == "item" else b
        edges.append((source, target, "connected_to" if item.label in PASSAGES else "contains"))
        adjacency[source].add(target)
        adjacency[target].add(source)

    for node_id, node in nodes.items():
        degree = len(adjacency[node_id])
        if not degree:
            errors.append(f"{node} -> 0: isolated node")
        elif node.label == "Doors" and degree not in (1, 2):
            errors.append(f"{node} -> {degree}: a door must connect to 1 or 2 rooms")
        elif node.label == "OpenSpace" and degree != 2:
            errors.append(f"{node} -> {degree}: OpenSpace must connect to exactly 2 rooms")
        elif node.kind == "item" and node.label not in PASSAGES and degree != 1:
            errors.append(f"{node} -> {degree}: an item must connect to exactly 1 room")
    return nodes, edges, duplicates, errors


def write_graphml(path, nodes, edges, overwrite=False):
    root = ET.Element("graphml", {
        "xmlns": GRAPHML,
        "xmlns:xsi": XSI,
        "xsi:schemaLocation": f"{GRAPHML} {GRAPHML}/1.0/graphml.xsd",
    })
    def key(name, scope, datatype):
        ET.SubElement(root, "key", {
            "id": name, "for": scope, "attr.name": name, "attr.type": datatype,
        })

    key("label", "node", "string")
    for name in COORDINATES:
        key(name, "node", "double")
    key("meta.text", "node", "string")
    key("edge_label", "edge", "string")
    graph = ET.SubElement(root, "graph", edgedefault="undirected")
    for node_id, node in nodes.items():
        element = ET.SubElement(graph, "node", id=node_id)
        ET.SubElement(element, "data", key="label").text = node.label
        for name, value in zip(COORDINATES, node.bounds):
            ET.SubElement(element, "data", key=name).text = str(value)
        if node.surface is not None:
            ET.SubElement(element, "data", key="meta.text").text = json.dumps(
                node.surface, ensure_ascii=False,
            )
    for source, target, label in edges:
        element = ET.SubElement(graph, "edge", source=source, target=target)
        ET.SubElement(element, "data", key="edge_label").text = label
    ET.indent(root)
    with path.open("wb" if overwrite else "xb") as stream:
        ET.ElementTree(root).write(stream, encoding="utf-8", xml_declaration=True)


def image_name(image_url):
    parts = urlsplit(image_url)
    path = parse_qs(parts.query).get("d", [unquote(parts.path)])[0]
    name = path.replace("\\", "/").rsplit("/", 1)[-1]
    if not name or name in {".", ".."}:
        raise ValueError("missing image filename")
    return name


def main():
    parser = argparse.ArgumentParser(description="Validate Label Studio JSON and export GraphML.")
    parser.add_argument("input", type=Path, help="Label Studio JSON export")
    parser.add_argument("output", type=Path, help="directory for GraphML files")
    parser.add_argument("--overwrite", action="store_true", help="overwrite existing GraphML files")
    args = parser.parse_args()
    try:
        classes = {
            control.attrib["name"]: {
                label.attrib["value"] for label in control if label.tag.lower() == "label"
            }
            for control in ET.parse(CONFIG).getroot().findall("RectangleLabels")
        }
        tasks = json.loads(args.input.read_text(encoding="utf-8"))
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("expected a nonempty list of Label Studio tasks")
    except (OSError, ValueError, ET.ParseError, KeyError) as exc:
        parser.exit(1, f"Error reading input or class configuration: {exc}\n")

    validated = []
    errors = []
    stems = set()
    duplicates = 0
    for index, task in enumerate(tasks, 1):
        context = f"task at position {index}"
        try:
            context = f"task {task['id']}"
            name = image_name(task["data"]["image"])
            context = f"{name} ({context})"
            stem = Path(name).stem
            if stem in stems:
                errors.append(f"{context}: repeated image stem {stem!r}")
            stems.add(stem)
            annotations = task["annotations"]
            if not isinstance(annotations, list) or len(annotations) != 1:
                raise ValueError("expected exactly one annotation per image")
            context = f"{context}, annotation {annotations[0]['id']}"
            rows = annotations[0]["result"]
            if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
                raise ValueError("result must be a list of objects")
            nodes, edges, repeated, issues = validate(rows, classes)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            errors.append(f"{context}: {exc}")
            continue
        errors.extend(f"{context}: {issue}" for issue in issues)
        validated.append((args.output / f"{stem}.graphml", nodes, edges))
        duplicates += repeated
    if errors:
        parser.exit(1, "\n".join(errors + [f"{len(errors)} blocking error(s). No GraphML written."]) + "\n")

    try:
        if not args.overwrite:
            for path, _, _ in validated:
                if path.exists() or path.is_symlink():
                    raise FileExistsError(f"refusing to overwrite {path}")
        args.output.mkdir(parents=True, exist_ok=True)
        for path, nodes, edges in validated:
            write_graphml(path, nodes, edges, overwrite=args.overwrite)
    except OSError as exc:
        parser.exit(1, f"Error exporting GraphML: {exc}\n")
    print(f"{len(validated)} GraphML files from {len(tasks)} images; {duplicates} duplicate edge(s) ignored.")


if __name__ == "__main__":
    main()
