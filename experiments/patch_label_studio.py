import argparse
import json
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def load_config():
    config = {}
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            key, separator, value = line.partition("=")
            if not separator:
                raise ValueError(f"Invalid entry in {ENV_FILE}")
            config[key.strip()] = value.strip().strip("\"'")
    token = config.get("LABEL_STUDIO_API_KEY")
    if not token:
        raise ValueError(f"LABEL_STUDIO_API_KEY is missing in {ENV_FILE}")
    url = config.get("LABEL_STUDIO_URL", "http://localhost:8080").rstrip("/")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc or parts.username or parts.password:
        raise ValueError("LABEL_STUDIO_URL must be an HTTP(S) URL without credentials")
    return url, token


def request_json(url, method="GET", body=None, token=None):
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with build_opener(NoRedirect()).open(request, timeout=30) as response:
            return json.load(response)
    except HTTPError as exc:
        raise ValueError(f"{method} {url}: HTTP {exc.code} ({exc.reason})") from exc
    except URLError as exc:
        raise ValueError(f"{method} {url}: {exc.reason}") from exc


def positive_id(value):
    return type(value) is int and value > 0


def read_export(path):
    with path.open(encoding="utf-8") as file:
        tasks = json.load(file)
    if isinstance(tasks, dict):
        tasks = [tasks]
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("The export must be a task object or a non-empty array of tasks")
    seen = set()
    for task in tasks:
        if not isinstance(task, dict) or not positive_id(task.get("id")) or not positive_id(task.get("project")):
            raise ValueError("Each task must have positive integer id and project fields")
        if not isinstance(task.get("data"), dict):
            raise ValueError(f"Task {task['id']}: missing data object")
        annotations = task.get("annotations")
        if not isinstance(annotations, list) or not annotations:
            raise ValueError(f"Task {task['id']}: missing annotations")
        for annotation in annotations:
            if not isinstance(annotation, dict) or not positive_id(annotation.get("id")):
                raise ValueError(f"Task {task['id']}: invalid annotation ID")
            annotation_id = annotation["id"]
            if annotation_id in seen:
                raise ValueError(f"Duplicate annotation ID {annotation_id}")
            seen.add(annotation_id)
            if annotation.get("task") != task["id"] or annotation.get("project") != task["project"]:
                raise ValueError(f"Annotation {annotation_id}: task or project does not match the export")
            if not isinstance(annotation.get("result"), list):
                raise ValueError(f"Annotation {annotation_id}: result must be an array")
    return tasks


def update_annotations(path):
    tasks = read_export(path)
    url, refresh_token = load_config()
    access = request_json(f"{url}/api/token/refresh/", "POST", {"refresh": refresh_token})
    access_token = access.get("access")
    if not isinstance(access_token, str) or not access_token:
        raise ValueError("Token refresh response did not contain an access token")

    for task in tasks:
        remote = request_json(f"{url}/api/tasks/{task['id']}/", token=access_token)
        if remote.get("project") != task["project"] or remote.get("data") != task["data"]:
            raise ValueError(f"Task {task['id']}: project or data differs from the server")
        for annotation in task["annotations"]:
            remote_annotation = request_json(
                f"{url}/api/annotations/{annotation['id']}/", token=access_token
            )
            if remote_annotation.get("task") != task["id"] or remote_annotation.get("project") != task["project"]:
                raise ValueError(f"Annotation {annotation['id']}: task or project differs from the server")

    for task in tasks:
        for annotation in task["annotations"]:
            request_json(
                f"{url}/api/annotations/{annotation['id']}/",
                "PATCH",
                {"result": annotation["result"]},
                access_token,
            )
            print(f"Updated annotation {annotation['id']} on task {task['id']}")


def main():
    parser = argparse.ArgumentParser(description="Update existing Label Studio annotations from a JSON export")
    parser.add_argument("json_file", type=Path, help="Path to the Label Studio JSON export")
    args = parser.parse_args()
    try:
        update_annotations(args.json_file)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
