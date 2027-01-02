"""Local web dashboard of the SegESR jobs on the cluster.

Runs on your own machine (standard library only). Every --interval seconds it sends collect.py to the cluster over
SSH, without needing a checkout there, and serves the result as one page:

    python3 tools/dashboard/server.py                # then open http://localhost:8000
    python3 tools/dashboard/server.py --host segesr --port 8000 --interval 60

The disk usage (`du` of the home folder takes minutes) is refreshed every --disk-interval seconds instead.
Validation samples are fetched on demand and cached in ~/.cache/segesr_dashboard.

The ideas page (/ideas, tools/dashboard/ideas.html) is edited from the browser: POST /api/ideas writes the whole list to
tools/dashboard/ideas.json (kept in the repository). Each save carries the version it started from; a save from an older
version (a second tab) is refused with 409, so that it cannot overwrite newer edits.
"""

import argparse
import json
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache" / "segesr_dashboard"
SAFE_PATH = re.compile(r"^preset/train_output/[\w.-]+/validation_samples/[\w.-]+\.png$")
IDEAS = HERE / "ideas.json"
IDEA_STATUS = {"planned", "running", "passed", "mixed", "failed", "done"}
IDEA_FIELDS = {"id": str, "title": str, "notes": str, "status": str, "created": str, "changed": str, "children": list}
ideas_lock = threading.Lock()


def read_ideas():
    return json.loads(IDEAS.read_text()) if IDEAS.exists() else {"version": 0, "ideas": []}


def check_ideas(items, depth=0):
    """A list of ideas as the page writes them (known fields and statuses, nested at most 20 levels)."""
    if not isinstance(items, list) or depth > 20:
        raise ValueError("ideas: a list")
    for n in items:
        if not isinstance(n, dict) or not n.get("id") or not isinstance(n.get("title"), str):
            raise ValueError("an idea needs an id and a title")
        if n.get("status") not in IDEA_STATUS:
            raise ValueError(f"unknown status: {n.get('status')}")
        for key, value in n.items():
            if key not in IDEA_FIELDS or not isinstance(value, IDEA_FIELDS[key]):
                raise ValueError(f"field {key}")
        check_ideas(n.get("children", []), depth + 1)


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.status = None
        self.disk = None
        self.disk_error = None
        self.error = None
        self.updated = None


def ssh(args, command, stdin=None, timeout=120):
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", args.host, command],
        input=stdin, capture_output=True, timeout=timeout,
    )


def collect(args, extra=""):
    result = ssh(args, f"python3 - --root {args.root} {extra}", stdin=(HERE / "collect.py").read_bytes(), timeout=900)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode(errors="replace").strip()[-500:] or f"ssh exit code {result.returncode}")
    return json.loads(result.stdout)


def poll(args, state, extra, key, interval):
    while True:
        try:
            data = collect(args, extra)
            if key == "disk" and "error" in data:
                raise RuntimeError(data["error"])
            with state.lock:
                setattr(state, key, data)
                if key == "status":
                    state.error, state.updated = None, time.time()
                else:
                    state.disk_error = None
        except Exception as error:  # noqa: BLE001 - shown on the page, the loop keeps going
            with state.lock:
                # A failed disk measure keeps the previous one on the page
                if key == "status":
                    state.error = f"{type(error).__name__}: {error}"
                else:
                    state.disk_error = str(error)
        time.sleep(interval)


def make_handler(args, state):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, code, body, content_type):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            # Only the validation samples are cached: a page or an error kept by the browser would hide a restart
            self.send_header("Cache-Control", "max-age=3600" if code == 200 and content_type == "image/png" else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path in ("/", "/index.html"):
                self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif url.path in ("/ideas", "/ideas.html"):
                self.send(200, (HERE / "ideas.html").read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/ideas.json":
                with ideas_lock:
                    self.send(200, json.dumps(read_ideas()).encode(), "application/json")
            elif url.path == "/roadmap.json":
                self.send(200, (HERE / "roadmap.json").read_bytes(), "application/json")
            elif url.path == "/api/status":
                with state.lock:
                    body = {"status": state.status, "disk": state.disk, "disk_error": state.disk_error, "error": state.error,
                            "updated": state.updated, "interval": args.interval, "disk_limit": args.disk_limit}
                self.send(200, json.dumps(body).encode(), "application/json")
            elif url.path == "/image":
                path = parse_qs(url.query).get("path", [""])[0]
                if not SAFE_PATH.match(path) or ".." in path:
                    self.send(400, b"bad path", "text/plain")
                    return
                cached = CACHE / path
                if not cached.exists():
                    result = ssh(args, f"cat {args.root}/{path}", timeout=60)
                    if result.returncode != 0 or not result.stdout:
                        self.send(404, b"not found", "text/plain")
                        return
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    cached.write_bytes(result.stdout)
                self.send(200, cached.read_bytes(), "image/png")
            else:
                self.send(404, b"not found", "text/plain")

        def do_POST(self):
            if urlparse(self.path).path != "/api/ideas":
                self.send(404, b"not found", "text/plain")
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if length > 2_000_000:
                    raise ValueError("too large")
                doc = json.loads(self.rfile.read(length))
                check_ideas(doc.get("ideas"))
            except (ValueError, AttributeError) as error:
                self.send(400, json.dumps({"error": str(error)}).encode(), "application/json")
                return
            with ideas_lock:
                current = read_ideas()
                if doc.get("version") != current.get("version", 0):
                    self.send(409, json.dumps({"error": "changed elsewhere", "version": current.get("version", 0)}).encode(),
                              "application/json")
                    return
                out = {"version": current.get("version", 0) + 1, "updated": time.strftime("%Y-%m-%d %H:%M"),
                       "ideas": doc["ideas"]}
                tmp = IDEAS.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
                tmp.replace(IDEAS)
            self.send(200, json.dumps({"version": out["version"]}).encode(), "application/json")

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="segesr", help="SSH host of the cluster (an alias of ~/.ssh/config).")
    parser.add_argument("--root", default="SegESR", help="Repository folder on the cluster, relative to the home.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--interval", type=int, default=60, help="Seconds between two refreshes of the jobs.")
    parser.add_argument("--disk-interval", type=int, default=3600, help="Seconds between two refreshes of the disk usage.")
    parser.add_argument("--disk-limit", type=float, default=1.5, help="Disk quota you want to stay under, in TB.")
    args = parser.parse_args()

    state = State()
    threading.Thread(target=poll, args=(args, state, "", "status", args.interval), daemon=True).start()
    threading.Thread(target=poll, args=(args, state, "--disk", "disk", args.disk_interval), daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args, state))
    print(f"SegESR dashboard on http://localhost:{args.port} (cluster: {args.host}, refresh every {args.interval}s)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
