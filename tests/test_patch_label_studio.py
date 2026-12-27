import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from experiments import patch_label_studio


class PatchLabelStudioTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        calls = self.calls

        class Handler(BaseHTTPRequestHandler):
            def respond(self, status, data):
                payload = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append(("POST", self.path, body))
                self.respond(200, {"access": "access-token"})

            def do_GET(self):
                calls.append(("GET", self.path, self.headers.get("Authorization")))
                if self.path == "/api/tasks/362/":
                    self.respond(200, {"project": 12, "data": {"image": "image.png"}})
                elif self.path == "/api/annotations/168/":
                    self.respond(200, {"task": 362, "project": 12})
                else:
                    self.respond(404, {})

            def do_PATCH(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append(("PATCH", self.path, body, self.headers.get("Authorization")))
                self.respond(200, {"id": 168})

            def log_message(self, format, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.thread.join)
        self.addCleanup(self.server.shutdown)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        env = self.directory / ".env"
        env.write_text(
            f"LABEL_STUDIO_URL=http://127.0.0.1:{self.server.server_port}\n"
            "LABEL_STUDIO_API_KEY=refresh-token\n",
            encoding="utf-8",
        )
        self.env_patch = patch.object(patch_label_studio, "ENV_FILE", env)
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)

    def export_file(self, annotations, image="image.png", single=False):
        task = {"id": 362, "project": 12, "data": {"image": image}, "annotations": annotations}
        path = self.directory / "export.json"
        path.write_text(json.dumps(task if single else [task]), encoding="utf-8")
        return path

    @staticmethod
    def annotation(annotation_id=168):
        return {"id": annotation_id, "task": 362, "project": 12, "result": [{"value": "changed"}]}

    def test_refresh_verify_and_patch_existing_annotation(self):
        patch_label_studio.update_annotations(self.export_file([self.annotation()]))
        self.assertEqual(self.calls, [
            ("POST", "/api/token/refresh/", {"refresh": "refresh-token"}),
            ("GET", "/api/tasks/362/", "Bearer access-token"),
            ("GET", "/api/annotations/168/", "Bearer access-token"),
            ("PATCH", "/api/annotations/168/", {"result": [{"value": "changed"}]}, "Bearer access-token"),
        ])

    def test_all_annotations_are_checked_before_any_patch(self):
        path = self.export_file([self.annotation(), self.annotation(169)])
        with self.assertRaisesRegex(ValueError, "HTTP 404"):
            patch_label_studio.update_annotations(path)
        self.assertFalse(any(call[0] == "PATCH" for call in self.calls))

    def test_rejects_mismatched_task_data_without_patch(self):
        path = self.export_file([self.annotation()], image="other.png")
        with self.assertRaisesRegex(ValueError, "project or data differs"):
            patch_label_studio.update_annotations(path)
        self.assertFalse(any(call[0] == "PATCH" for call in self.calls))

    def test_accepts_single_task_object(self):
        patch_label_studio.update_annotations(self.export_file([self.annotation()], single=True))
        self.assertEqual(self.calls[-1][0:2], ("PATCH", "/api/annotations/168/"))


if __name__ == "__main__":
    unittest.main()
