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
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image

from predict import load_pipeline

ROOT = Path(__file__).resolve().parent
MAX_UPLOAD = 256 * 1024 * 1024
MAX_VOXELS = 32_000_000
VIEWS = {
    "input": "input.nii.gz",
    "restored": "restored.nii.gz",
    "segmentation": "segmentation.nii.gz",
    "restoration_uncertainty": "restoration_uncertainty.nii.gz",
    "segmentation_uncertainty": "segmentation_uncertainty.nii.gz",
}
DOWNLOADS = {**VIEWS, "summary": "summary.csv"}


def analyze(input_path: Path, output_dir: Path, model_path: Path, name: str) -> dict:
    image = nib.load(str(input_path))
    if len(image.shape) != 3 or any(n < 1 for n in image.shape):
        raise ValueError("Choose a non-empty 3D NIfTI volume. 4D scans are not supported.")
    if int(np.prod(image.shape, dtype=np.int64)) > MAX_VOXELS:
        raise ValueError("This volume exceeds the local interface limit of 32 million voxels.")
    volume = image.get_fdata(dtype=np.float32)
    if not np.isfinite(volume).all():
        raise ValueError("The scan contains NaN or infinite voxel values.")
    pipeline = load_pipeline(model_path)
    outputs = pipeline.predict(volume)
    output_dir.mkdir(parents=True, exist_ok=True)
    for view, data in {"input": volume, **outputs}.items():
        header = image.header.copy()
        header.set_data_dtype(data.dtype)
        nib.save(nib.Nifti1Image(data, image.affine, header), output_dir / VIEWS[view])
    metrics = {
        "sample_id": name,
        "mean_restoration_uncertainty": float(np.mean(outputs["restoration_uncertainty"])),
        "mean_segmentation_uncertainty": float(np.mean(outputs["segmentation_uncertainty"])),
    }
    pd.DataFrame([metrics]).to_csv(output_dir / "summary.csv", index=False)
    low, high = np.percentile(volume, [1, 99])
    return {
        "name": name,
        "shape": list(image.shape),
        "spacing": [float(n) for n in image.header.get_zooms()[:3]],
        "window": [float(low), float(high)],
        "metrics": metrics,
        "labels": int(np.count_nonzero(np.unique(outputs["segmentation"]))),
        "mode": "placeholder",
    }


def slice_png(run_dir: Path, metadata: dict, view: str, axis: int, index: int) -> bytes:
    if view not in VIEWS or axis not in (0, 1, 2):
        raise ValueError("Unknown view or slice axis.")
    image = nib.load(run_dir / VIEWS[view])
    if not 0 <= index < image.shape[axis]:
        raise ValueError("Slice index is outside the scan.")
    selection = [slice(None)] * 3
    selection[axis] = index
    data = np.rot90(np.asarray(image.dataobj[tuple(selection)], dtype=np.float32))
    if view in ("input", "restored"):
        low, high = metadata["window"]
        pixels = (np.clip((data - low) / max(high - low, 1e-6), 0, 1) * 255).astype(np.uint8)
        preview = Image.fromarray(pixels)
    else:
        scaled = np.clip(data / max(float(np.max(data)), 1e-6), 0, 1)
        color = np.array([39, 212, 176] if view == "segmentation" else [255, 171, 64])
        preview = Image.fromarray((scaled[..., None] * color).astype(np.uint8))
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
            self.json_reply(200, {"status": "ok", "mode": "placeholder"})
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
        run_dir = None
        try:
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
                metadata = analyze(source, run_dir, self.server.model_path, name)
            metadata["id"] = run_id
            self.server.runs[run_id] = (run_dir, metadata)
            self.json_reply(200, metadata)
        except Exception as exc:
            if run_dir:
                shutil.rmtree(run_dir, ignore_errors=True)
            logging.exception("Could not process scan")
            self.json_reply(400, {"error": f"Could not process the scan: {exc}"})


def create_server(port: int = 8501, output_dir: Path | None = None,
                  model_path: Path | None = None) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), AppHandler)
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
