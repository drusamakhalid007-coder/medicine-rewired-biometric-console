"""Save-and-forward link between this device and a lab server.

Recordings stay on disk either way. When /etc/bio-ppg/cloud.json has a
base_url, each new or changed file is posted to /v1/sessions. A reply may
carry blood-sample hemoglobin values; those are stored only through
lab_ledger.attach_laboratory, which rejects a number outside 3–25 g/dL and
does nothing if that recording is not already on file. No hemoglobin is
invented here.

The lab computer runs the receiver:

    python cloud_sync.py --serve --directory RECEIVED --token TOKEN --bind 0.0.0.0 --port 8787

Put real blood-sample rows in RECEIVED/lab_samples.json when they exist.
The file is a list of objects with source_file, lab_hb_g_dl, and drawn_local.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import socket
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from lab_ledger import attach_laboratory

SYNC_GLOBS = (
    "data/lab_compare.csv",
    "data/live_status.json",
    "data/learn/**/*",
    "data/pulses/**/*",
    "data/session-*.json",
)
MAX_BYTES = 8_000_000
DEFAULT_CONFIG = Path("/etc/bio-ppg/cloud.json")


def load_config(path=DEFAULT_CONFIG):
    file = Path(path)
    if not file.exists():
        return {"base_url": "", "token": ""}
    data = json.loads(file.read_text(encoding="utf-8"))
    return {"base_url": (data.get("base_url") or "").strip(), "token": data.get("token") or ""}


def iter_files(root):
    base = Path(root)
    for pattern in SYNC_GLOBS:
        for path in base.glob(pattern):
            if path.is_file() and path.stat().st_size <= MAX_BYTES and "outbox" not in path.parts:
                yield path


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sent_path(root):
    return Path(root) / "data" / "outbox" / "sent.json"


def load_sent(root):
    path = _sent_path(root)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_sent(root, sent):
    path = _sent_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sent, indent=2), encoding="utf-8")


def upload(base_url, token, root, path):
    file = Path(path)
    payload = {
        "device": socket.gethostname(),
        "path": file.relative_to(root).as_posix(),
        "sha256": file_sha256(file),
        "content_b64": base64.b64encode(file.read_bytes()).decode("ascii"),
    }
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/sessions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def apply_reply(reply, root):
    """Store blood-sample values that name a recording already on file."""
    applied = []
    inbox = Path(root) / "data" / "cloud_inbox"
    for sample in reply.get("lab_samples") or []:
        if not isinstance(sample, dict):
            continue
        try:
            result = attach_laboratory(
                sample["source_file"],
                sample["lab_hb_g_dl"],
                sample.get("drawn_local") or "",
                sample.get("note") or "",
                root=root,
            )
        except (KeyError, TypeError, ValueError):
            continue
        if result is not None:
            applied.append(sample["source_file"])
    extra = {key: value for key, value in reply.items() if key not in {"accepted", "lab_samples"}}
    if extra:
        inbox.mkdir(parents=True, exist_ok=True)
        (inbox / "latest.json").write_text(json.dumps(extra, indent=2), encoding="utf-8")
    return applied


def sync_once(root, config):
    base = Path(root)
    sent = load_sent(base)
    summary = {"uploaded": [], "waiting": [], "applied": [], "errors": []}
    url = config.get("base_url") or ""
    for path in sorted(iter_files(base)):
        key = path.relative_to(base).as_posix()
        digest = file_sha256(path)
        if sent.get(key) == digest:
            continue
        if not url:
            summary["waiting"].append(key)
            continue
        try:
            reply = upload(url, config.get("token") or "", base, path)
        except (OSError, urllib.error.URLError, ValueError, json.JSONDecodeError) as exc:
            summary["errors"].append(f"{key}: {type(exc).__name__}")
            continue
        if not reply.get("accepted"):
            summary["errors"].append(f"{key}: rejected")
            continue
        sent[key] = digest
        summary["uploaded"].append(key)
        summary["applied"].extend(apply_reply(reply, base))
    save_sent(base, sent)
    return summary


def _lab_samples(directory):
    path = Path(directory) / "lab_samples.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else []


def make_server(directory, host="127.0.0.1", port=8787, token=""):
    folder = Path(directory)
    incoming = folder / "incoming"
    incoming.mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path.split("?", 1)[0] != "/v1/sessions":
                self.send_error(404)
                return
            if token and self.headers.get("Authorization", "") != f"Bearer {token}":
                self.send_error(401)
                return
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0 or length > 12_000_000:
                self.send_error(413)
                return
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                name = Path(str(payload["path"])).name
                content = base64.b64decode(payload["content_b64"], validate=True)
                if payload.get("sha256") and hashlib.sha256(content).hexdigest() != payload["sha256"]:
                    raise ValueError("sha256")
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                self.send_error(400)
                return
            (incoming / name).write_bytes(content)
            body = json.dumps({"accepted": True, "lab_samples": _lab_samples(folder)}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            return

    return ThreadingHTTPServer((host, port), Handler)


def serve(directory, host="127.0.0.1", port=8787, token=""):
    server = make_server(directory, host, port, token)
    bound_host, bound_port = server.server_address[:2]
    print(f"listening http://{bound_host}:{bound_port}/v1/sessions", flush=True)
    server.serve_forever()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--directory", default="received")
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--token", default="")
    parser.add_argument("--root", default="")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    if args.serve:
        serve(args.directory, args.bind, args.port, args.token)
        return 0
    root = Path(args.root) if args.root else Path(__file__).resolve().parents[1]
    while True:
        summary = sync_once(root, load_config(args.config))
        print(
            f"uploaded {len(summary['uploaded'])} waiting {len(summary['waiting'])} "
            f"lab {len(summary['applied'])} errors {len(summary['errors'])}",
            flush=True,
        )
        if args.once:
            return 0
        time.sleep(30)


if __name__ == "__main__":
    raise SystemExit(main())
