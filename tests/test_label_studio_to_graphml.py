import json
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "label_studio_to_graphml.py"
NS = {"g": "http://graphml.graphdrawing.org/xmlns"}


def box(node_id, kind, *labels):
    return {
        "type": "rectanglelabels", "id": node_id, "from_name": kind, "to_name": "image",
        "original_width": 200, "original_height": 400,
        "value": {"rectanglelabels": list(labels), "x": 10, "y": 20, "width": 30, "height": 40},
    }


def edge(source, target):
    return {"type": "relation", "from_id": source, "to_id": target, "labels": ["wrong"]}


def task(task_id, rows):
    return {
        "id": task_id, "data": {"image": f"/data/local-files/?d=all-images%5C{task_id}.png"},
        "annotations": [{"id": task_id, "result": rows}],
    }


class ConversionTest(unittest.TestCase):
    def convert(self, tasks, directory, *options):
        source, output = directory / "input.json", directory / "graphs"
        source.write_text(json.dumps(tasks), encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(SCRIPT), *options, str(source), str(output)],
            capture_output=True, text=True,
        )
        return result, output

    def test_one_graphml_per_image_preserves_disconnected_components(self):
        room = box("r", "room", "Bedroom")
        room["meta"] = {"text": ["11.60"]}
        rows = [
            room, box("p", "item", "Doors"), edge("p", "r"), edge("r", "p"),
            box("s", "room", "Kitchen"), box("i", "item", "Sink"), edge("s", "i"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            result, output = self.convert([task(1, rows)], Path(directory))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(sorted(p.name for p in output.iterdir()), ["1.graphml"])
            graph, = ET.parse(output / "1.graphml").findall("g:graph", NS)
            self.assertEqual(graph.get("edgedefault"), "undirected")
            self.assertEqual({n.get("id") for n in graph.findall("g:node", NS)}, {"r", "p", "s", "i"})
            self.assertCountEqual(
                [(frozenset((e.get("source"), e.get("target"))), e.find("g:data", NS).text)
                 for e in graph.findall("g:edge", NS)],
                [(frozenset(("r", "p")), "connected_to"), (frozenset(("s", "i")), "contains")],
            )
            data = graph.findall("g:node[@id='r']/g:data", NS)
            values = {d.get("key"): d.text for d in data}
            self.assertEqual(values["label"], "Bedroom")
            self.assertEqual([float(values[k]) for k in ("xmin", "ymin", "xmax", "ymax")],
                             [20, 80, 80, 240])
            self.assertEqual(json.loads(values["meta.text"]), ["11.60"])

    def test_overwrite_flag_replaces_existing_graphml(self):
        tasks = [task(1, [box("r", "room", "Bedroom"), box("i", "item", "Bed"), edge("r", "i")])]
        with tempfile.TemporaryDirectory() as directory:
            result, output = self.convert(tasks, Path(directory))
            self.assertEqual(result.returncode, 0, result.stderr)

            existing = output / "1.graphml"
            existing.write_text("stale output", encoding="utf-8")
            result, _ = self.convert(tasks, Path(directory))
            self.assertEqual(result.returncode, 1)
            self.assertIn("refusing to overwrite", result.stderr)
            self.assertEqual(existing.read_text(encoding="utf-8"), "stale output")

            result, _ = self.convert(tasks, Path(directory), "--overwrite")
            self.assertEqual(result.returncode, 0, result.stderr)
            graph, = ET.parse(existing).findall("g:graph", NS)
            self.assertEqual({n.get("id") for n in graph.findall("g:node", NS)}, {"r", "i"})

    def test_any_blocking_error_prevents_all_writes(self):
        valid = task(1, [box("r", "room", "Bedroom"), box("i", "item", "Bed"), edge("r", "i")])
        invalid = task(2, [
            box("r1", "room", "Bedroom"), box("r2", "room", "Kitchen"),
            edge("r1", "r2"), box("r3", "room", "Outdoor"), box("d", "item", "Doors"),
            edge("r1", "d"), edge("r2", "d"), edge("r3", "d"),
            box("p", "item", "OpenSpace"), edge("r1", "p"), edge("p", "r1"),
            box("i", "item", "Bed"), edge("r1", "i"), edge("r3", "i"),
            box("r4", "room", "Outdoor"), box("bad", "item", "Cabinet", "Sink"),
            edge("r1", "missing"),
        ])
        with tempfile.TemporaryDirectory() as directory:
            result, output = self.convert([valid, invalid], Path(directory))
            self.assertEqual(result.returncode, 1)
            self.assertFalse(output.exists())
            for message in (
                "an edge must join a room and an item", "4 (Doors) -> 3", "5 (OpenSpace) -> 1",
                "6 (Bed) -> 2", "7 (Outdoor) -> 0", "node 8 (ID 'bad')", "unknown endpoint",
            ):
                self.assertIn(message, result.stderr)


if __name__ == "__main__":
    unittest.main()
