"""Local browser interface for UAR-Seg. Run with .venv/bin/python app.py."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import logging
from pathlib import Path
import shutil
import tempfile
import threading

from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import nibabel as nib
import numpy as np
import torch
from PIL import Image

from src.run import run_inference

ROOT = Path(__file__).resolve().parent
MAX_UPLOAD = 256 * 1024 * 1024
VIEWS = {
    "input": "input.nii.gz",
    "processed_input": "processed_input.nii.gz",
    "restored": "restored.nii.gz",
    **{f"segmentation_{p}": f"segmentation_{p}.nii.gz" for p in "abcd"},
    "epistemic_variance": "epistemic_variance.nii.gz",
    "segmentation": "segmentation.nii.gz",
    "restoration_uncertainty": "restoration_uncertainty.nii.gz",
    "segmentation_uncertainty": "segmentation_uncertainty.nii.gz",
}
DOWNLOADS = {**VIEWS, "summary": "summary.csv", "slice_audit": "slice_audit.csv", "metadata": "metadata.json"}


def analyze(input_path: Path, output_dir: Path, model_path: Path, name: str,
            pipeline="D", degradation="clean", severity=2) -> dict:
    return run_inference(input_path, output_dir, model_path, name, pipeline, degradation, severity)


def slice_png(run_dir: Path, metadata: dict, view: str, axis: int, index: int) -> bytes:
    if view not in VIEWS or axis not in (0, 1, 2):
        raise ValueError("Unknown view or slice axis.")
    image = nib.load(run_dir / VIEWS[view])
    if not 0 <= index < image.shape[axis]:
        raise ValueError("Slice index is outside the scan.")
    selection = [slice(None)] * 3
    selection[axis] = index
    data = np.rot90(np.asarray(image.dataobj[tuple(selection)], dtype=np.float32))
    if view in ("input", "processed_input", "restored"):
        low, high = metadata["window"] if view == "input" else (0, 1)
        pixels = (np.clip((data - low) / max(high - low, 1e-6), 0, 1) * 255).astype(np.uint8)
        preview = Image.fromarray(pixels)
    elif view.startswith("segmentation") and view != "segmentation_uncertainty":
        # Fixed label colors: background, liver, spleen, left/right kidney, stomach.
        palette = np.array([[0, 0, 0], [255, 103, 107], [244, 193, 68],
                            [59, 188, 233], [140, 133, 240], [65, 207, 153]], dtype=np.uint8)
        preview = Image.fromarray(palette[np.clip(data.astype(int), 0, 5)])
    else:
        # Fixed scales make uncertainty comparable between slices (no per-slice autoscale).
        scale = 1.8 if view == "segmentation_uncertainty" else .15
        scaled = np.clip(data / scale, 0, 1)
        preview = Image.fromarray((scaled[..., None] * np.array([255, 171, 64])).astype(np.uint8))
    buffer = BytesIO()
    preview.save(buffer, format="PNG")
    return buffer.getvalue()


class AppHandler(BaseHTTPRequestHandler):
    server_version = "UARSeg/1.0"

    def reply(self, status: int, body: bytes, content_type: str, **headers) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in headers.items():
            self.send_header(key.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(body)

    def json_reply(self, status: int, data: dict) -> None:
        self.reply(status, json.dumps(data).encode(), "application/json")

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        static = {"/": ("index.html", "text/html; charset=utf-8"),
                  "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                  "/style.css": ("style.css", "text/css; charset=utf-8")}
        if url.path in static:
            filename, mime = static[url.path]
            self.reply(200, (ROOT / "web" / filename).read_bytes(), mime)
            return
        if url.path == "/api/health":
            self.json_reply(200, {"status": "ok", "mode": "notebook_v2"})
            return
        parts = url.path.strip("/").split("/")
        if len(parts) != 4 or parts[:2] != ["api", "runs"] or parts[2] not in self.server.runs:
            self.json_reply(404, {"error": "Result not found. Run the pipeline again."})
            return
        run_dir, metadata = self.server.runs[parts[2]]
        params = parse_qs(url.query)
        try:
            if parts[3] == "slice":
                body = slice_png(run_dir, metadata, params.get("view", ["input"])[0],
                                 int(params.get("axis", ["2"])[0]), int(params.get("index", ["0"])[0]))
                self.reply(200, body, "image/png")
            elif parts[3] == "download":
                kind = params.get("kind", ["segmentation"])[0]
                if kind not in DOWNLOADS:
                    raise ValueError("Unknown output file.")
                filename = DOWNLOADS[kind]
                self.reply(200, (run_dir / filename).read_bytes(), "application/octet-stream",
                           Content_Disposition=f'attachment; filename="{filename}"')
            else:
                self.json_reply(404, {"error": "Unknown endpoint."})
        except (ValueError, OSError) as exc:
            self.json_reply(400, {"error": str(exc)})

    def do_POST(self) -> None:
        # A custom header prevents cross-origin forms from triggering local writes.
        if self.headers.get("X-UAR-Request") != "1":
            self.json_reply(403, {"error": "Use the local UAR-Seg interface."})
            return
        url = urlsplit(self.path)
        if url.path not in ("/api/analyze", "/api/sample"):
            self.json_reply(404, {"error": "Unknown endpoint."})
            return
        if not self.server.processing_lock.acquire(blocking=False):
            self.json_reply(409, {"error": "A scan is already running. Wait for it to finish."})
            return
        run_dir = None
        try:
            options = parse_qs(url.query)
            pipeline = options.get("pipeline", ["D"])[0]
            degradation = options.get("degradation", ["clean"])[0]
            severity = int(options.get("severity", ["2"])[0])
            if url.path == "/api/sample":
                candidates = sorted((ROOT / "samples").glob("*.nii*"))
                if not candidates:
                    raise ValueError("No bundled scan found in samples/.")
                source = candidates[0]
                name = source.name
            else:
                name = Path(parse_qs(url.query).get("filename", [""])[0]).name
                if not name.lower().endswith((".nii", ".nii.gz")):
                    raise ValueError("Upload a .nii or .nii.gz file.")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_UPLOAD:
                    raise ValueError("Choose a file between 1 byte and 256 MB.")
            run_id = uuid4().hex
            run_dir = self.server.output_dir / run_id
            run_dir.mkdir(parents=True)
            with tempfile.TemporaryDirectory(prefix="uar-upload-") as temp:
                if url.path == "/api/analyze":
                    source = Path(temp) / ("scan.nii.gz" if name.lower().endswith(".gz") else "scan.nii")
                    remaining = length
                    with source.open("wb") as target:
                        while remaining:
                            chunk = self.rfile.read(min(1024 * 1024, remaining))
                            if not chunk:
                                raise ValueError("The upload was interrupted. Try again.")
                            target.write(chunk)
                            remaining -= len(chunk)
                metadata = analyze(source, run_dir, self.server.model_path, name, pipeline, degradation, severity)
            metadata["id"] = run_id
            self.server.runs[run_id] = (run_dir, metadata)
            self.json_reply(200, metadata)
        except Exception as exc:
            if run_dir:
                shutil.rmtree(run_dir, ignore_errors=True)
            logging.exception("Could not process scan")
            self.json_reply(400, {"error": f"Could not process the scan: {exc}"})
        finally:
            self.server.processing_lock.release()


def create_server(port: int = 8501, output_dir: Path | None = None,
                  model_path: Path | None = None) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), AppHandler)
    torch.set_num_threads(4)
    server.processing_lock = threading.Lock()
    server.runs = {}
    server.output_dir = output_dir or ROOT / "results" / "interface"
    server.model_path = model_path or ROOT / "models" / "uar_seg_cpu_bundle.joblib"
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    with create_server(args.port) as server:
        print(f"UAR-Seg interface: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nInterface stopped.")
