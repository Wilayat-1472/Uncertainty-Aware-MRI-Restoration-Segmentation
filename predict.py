"""CLI inference script for Uncertainty-Aware MRI Restoration & Segmentation."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import nibabel as nib
import numpy as np
import pandas as pd

from src.models import UARSegPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run UAR-Seg restoration, segmentation, and uncertainty audit on MRI NIfTI volumes."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("samples/sample_s0630.nii"),
        help="Path to input .nii or .nii.gz MRI volume.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/uar_seg_cpu_bundle.joblib"),
        help="Path to serialized UAR-Seg joblib bundle.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory to write segmentation outputs and summary metrics.",
    )
    return parser.parse_args()


def load_pipeline(model_path: Path) -> UARSegPipeline:
    if model_path.exists():
        loaded = joblib.load(model_path)
        if isinstance(loaded, UARSegPipeline):
            return loaded
    return UARSegPipeline()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(
            f"Input volume not found: {args.input}. Place NIfTI samples in samples/ first."
        )

    nii = nib.load(str(args.input))
    volume = nii.get_fdata(dtype=np.float32)

    pipeline = load_pipeline(args.model)
    outputs = pipeline.predict(volume)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.input.name.replace(".nii.gz", "").replace(".nii", "")

    seg_img = nib.Nifti1Image(outputs["segmentation"], nii.affine, nii.header)
    nib.save(seg_img, str(args.output_dir / f"{stem}_seg.nii.gz"))

    summary = pd.DataFrame(
        [
            {
                "sample_id": stem,
                "mean_restoration_uncertainty": float(np.mean(outputs["restoration_uncertainty"])),
                "mean_segmentation_uncertainty": float(np.mean(outputs["segmentation_uncertainty"])),
            }
        ]
    )
    summary.to_csv(args.output_dir / f"{stem}_summary.csv", index=False)
    print(f"Saved outputs for {stem} to {args.output_dir}")


if __name__ == "__main__":
    main()
