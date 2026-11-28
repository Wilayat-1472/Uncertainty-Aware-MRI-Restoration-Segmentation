"""Shared NIfTI execution and export used by the CLI and local interface."""
from pathlib import Path
import json
import hashlib
import torch

import nibabel as nib
import numpy as np
import pandas as pd

from src.inference import InferenceConfig, ORGANS, UARSegPipeline


def run_inference(input_path: Path, output_dir: Path, model_path: Path, name: str,
                  pipeline="D", degradation="clean", severity=2,
                  config: InferenceConfig | None = None, prefix="", progress=None):
    if pipeline not in ("A", "B", "C", "D"):
        raise ValueError("Pipeline must be A, B, C, or D.")
    image = nib.load(str(input_path))
    if len(image.shape) != 3 or any(n < 1 for n in image.shape):
        raise ValueError("Choose a non-empty 3D NIfTI volume. 4D scans are not supported.")
    if int(np.prod(image.shape, dtype=np.int64)) > 32_000_000:
        raise ValueError("The volume exceeds the limit of 32 million voxels.")
    if not np.isfinite(image.get_fdata(dtype=np.float32)).all():
        raise ValueError("The scan contains NaN or infinite voxel values.")
    model = UARSegPipeline.from_bundle(model_path, config)
    result = model.predict_nifti(image, degradation, severity, progress)
    volumes = result.pop("volumes")
    volumes["input"] = image.get_fdata(dtype=np.float32)
    volumes["segmentation"] = volumes[f"segmentation_{pipeline.lower()}"]
    scores = np.array([row["task_uncertainty"] for row in result["slice_audit"]])
    metrics = {
        "sample_id": name, "pipeline": pipeline,
        "mean_restoration_uncertainty": float(volumes["restoration_uncertainty"].mean()),
        "mean_segmentation_uncertainty": float(volumes["segmentation_uncertainty"].mean()),
        "mean_task_uncertainty": float(scores.mean()),
        "flagged_slices": sum(row["flagged"] for row in result["slice_audit"]),
        "total_slices": len(scores),
        "gate_threshold": result["gate_threshold"],
        "mc_samples": result["mc_samples"],
        "seed": model.config.seed,
        "degradation": result["degradation"], "severity": result["severity"],
    }
    low, high = np.percentile(volumes["input"], [1, 99])
    metadata = {
        "name": name, "shape": list(image.shape),
        "spacing": [float(n) for n in image.header.get_zooms()[:3]],
        "window": [float(low), float(high)], "metrics": metrics,
        "labels": int(np.count_nonzero(np.unique(volumes["segmentation"]))),
        "organs": list(ORGANS), "mode": "notebook_v2", "pipeline": pipeline,
        "threshold_source": "Notebook v2 degraded test rows, 75th percentile; exploratory, not independent calibration",
        "normalization": result["normalization"],
        "model_file": model_path.name,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "img_size": model.img_size, "cpu_threads": torch.get_num_threads(),
        "canonical_shape": list(nib.as_closest_canonical(image).shape),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for key, data in volumes.items():
        header = image.header.copy()
        header.set_data_dtype(data.dtype)
        nib.save(nib.Nifti1Image(data, image.affine, header), output_dir / f"{prefix}{key}.nii.gz")
    pd.DataFrame([metrics]).to_csv(output_dir / f"{prefix}summary.csv", index=False)
    pd.DataFrame(result["slice_audit"]).to_csv(output_dir / f"{prefix}slice_audit.csv", index=False)
    (output_dir / f"{prefix}metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata
