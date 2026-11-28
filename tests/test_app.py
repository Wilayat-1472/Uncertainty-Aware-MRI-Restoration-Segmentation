"""Exercise the local interface with real NIfTI uploads and HTTP requests."""
from http.client import HTTPConnection
from io import BytesIO
import json
import joblib
from model_fixture import make_bundle
from pathlib import Path
import tempfile
import threading
import unittest
import nibabel as nib
import numpy as np
from PIL import Image
from app import analyze, create_server


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.affine = np.diag([1.5, 2.0, 3.0, 1.0])
        self.scan = self.root / "scan.nii"
        nib.save(nib.Nifti1Image(np.arange(120, dtype=np.float32).reshape(4, 5, 6), self.affine), self.scan)
        self.model = self.root / "test_bundle.joblib"
        joblib.dump(make_bundle(), self.model)
        self.server = create_server(0, self.root / "runs", self.model)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.temp.cleanup()

    def request(self, method, path, body=None, headers=None):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=20)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            response = conn.getresponse()
            return response.status, response.getheader("Content-Type"), response.read()
        finally:
            conn.close()

    def test_upload_preview_and_download_preserve_geometry(self):
        status, _, body = self.request("POST", "/api/analyze?filename=scan.nii", self.scan.read_bytes(), {"X-UAR-Request": "1"})
        self.assertEqual(status, 200, body)
        result = json.loads(body)
        self.assertEqual(result["shape"], [4, 5, 6])
        self.assertEqual(result["spacing"], [1.5, 2.0, 3.0])
        run = result["id"]
        for axis, expected in [(0, (5, 6)), (1, (4, 6)), (2, (4, 5))]:
            status, content_type, png = self.request("GET", f"/api/runs/{run}/slice?axis={axis}&index=1")
            self.assertEqual(status, 200)
            self.assertEqual(content_type, "image/png")
            self.assertEqual(Image.open(BytesIO(png)).size, expected)
        status, _, body = self.request("GET", f"/api/runs/{run}/download?kind=segmentation")
        self.assertEqual(status, 200)
        output = self.root / "download.nii.gz"
        output.write_bytes(body)
        image = nib.load(output)
        np.testing.assert_array_equal(image.affine, self.affine)
        self.assertEqual(image.get_data_dtype(), np.dtype("uint8"))
        status, _, body = self.request("GET", f"/api/runs/{run}/download?kind=summary")
        self.assertEqual(status, 200)
        self.assertIn(b"mean_segmentation_uncertainty", body)
        self.assertEqual(self.request("GET", f"/api/runs/{run}/slice?index=99")[0], 400)
        self.assertEqual(self.request("GET", f"/api/runs/{run}/download?kind=../../app.py")[0], 400)

    def test_reject_cross_origin_form_and_unknown_result(self):
        self.assertEqual(self.request("POST", "/api/sample")[0], 403)
        self.assertEqual(self.request("GET", "/api/runs/unknown/download")[0], 404)
        self.assertEqual(self.request("GET", "/")[0], 200)

    def test_reject_4d_and_nonfinite_volumes(self):
        for data in [np.zeros((2, 2, 2, 2)), np.full((2, 2, 2), np.nan)]:
            nib.save(nib.Nifti1Image(data, self.affine), self.scan)
            with self.assertRaises(ValueError):
                analyze(self.scan, self.root / "invalid", self.root / "missing.joblib", "invalid")
            self.assertFalse((self.root / "invalid").exists())


if __name__ == "__main__":
    unittest.main()
