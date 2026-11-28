"""Inference port of notebook cells 4, 5, 11, 15–17 (final v2 experiment)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import joblib
import nibabel as nib
import numpy as np
import torch

from src.models import MCResidualRestorer25D, SegUNet25D

ORGANS = ("liver", "spleen", "kidney_left", "kidney_right", "stomach")
# Cell 15: 75th percentile of task_uncertainty on the degraded test rows.
# Exploratory test-derived threshold, NOT an independently calibrated cutoff.
NOTEBOOK_GATE_THRESHOLD = 0.28185319900512695


@dataclass(frozen=True)
class InferenceConfig:
    mc_samples: int = 6
    gate_threshold: float = NOTEBOOK_GATE_THRESHOLD
    seed: int = 42

    def __post_init__(self):
        if not 2 <= self.mc_samples <= 32:
            raise ValueError("Monte Carlo samples must be between 2 and 32.")
        if not np.isfinite(self.gate_threshold) or self.gate_threshold < 0:
            raise ValueError("Gate threshold must be finite and non-negative.")


def apply_mri_degradation(stack_np, deg_type="rician", severity=2, seed=None):
    """Notebook cell 5; spatial down/up-sampling, not a k-space simulation."""
    if deg_type not in ("clean", "rician", "lowres", "bias", "composite"):
        raise ValueError("Unknown degradation type.")
    if severity not in (1, 2, 3):
        raise ValueError("Severity must be 1, 2, or 3.")
    rng = np.random.default_rng(seed)
    out = stack_np.astype(np.float32).copy()
    _, height, width = out.shape
    if deg_type == "rician":
        sigma = {1: .04, 2: .08, 3: .13}[severity]
        n1 = rng.normal(0, sigma, size=out.shape).astype(np.float32)
        n2 = rng.normal(0, sigma, size=out.shape).astype(np.float32)
        out = np.sqrt((out + n1) ** 2 + n2 ** 2)
    elif deg_type == "lowres":
        factor = {1: 2, 2: 3, 3: 4}[severity]
        for channel in range(out.shape[0]):
            small = cv2.resize(out[channel], (width // factor, height // factor), interpolation=cv2.INTER_AREA)
            out[channel] = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)
    elif deg_type == "bias":
        strength = {1: .25, 2: .45, 3: .65}[severity]
        yy, xx = np.meshgrid(np.linspace(-1, 1, height), np.linspace(-1, 1, width), indexing="ij")
        cx, cy = rng.uniform(-.4, .4), rng.uniform(-.4, .4)
        field = np.clip(1 - strength * (((xx - cx) ** 2 + (yy - cy) ** 2) / 2), .25, 1.25).astype(np.float32)
        out *= field[None]
    elif deg_type == "composite":
        out = apply_mri_degradation(out, "bias", severity, seed)
        out = apply_mri_degradation(out, "lowres", max(1, severity - 1), seed)
        out = apply_mri_degradation(out, "rician", severity, seed)
    return np.clip(out, 0, 1)


class UARSegPipeline:
    """Run all four notebook pipelines using the exported CPU state dictionaries."""

    def __init__(self, bundle: dict, config: InferenceConfig | None = None):
        self.config = config or InferenceConfig()
        if tuple(bundle.get("organs", ())) != ORGANS:
            raise ValueError("Bundle organ order does not match the notebook's five labels.")
        self.img_size = int(bundle["img_size"])
        if self.img_size < 8 or self.img_size % 8:
            raise ValueError("Bundle image size must be a positive multiple of eight.")
        for key, architecture in [("seg_clean", SegUNet25D), ("seg_aug", SegUNet25D), ("restorer", MCResidualRestorer25D)]:
            weights = bundle[key]
            # Export prefers the base-32 v2 segmenters but permits earlier base-24 checkpoints.
            base = int(weights["e1.net.0.weight"].shape[0])
            model = architecture(base_c=base)
            model.load_state_dict(weights, strict=True)
            model.eval()
            setattr(self, key, model)

    @classmethod
    def from_bundle(cls, path: Path, config: InferenceConfig | None = None):
        if not path.is_file():
            raise FileNotFoundError(f"Trained notebook bundle not found: {path}")
        return cls(joblib.load(path), config)

    @torch.inference_mode()
    def predict_stack(self, stack: np.ndarray) -> dict:
        """Cell 15 inference on one normalized [3,H,W] notebook-format stack."""
        tensor = torch.from_numpy(np.ascontiguousarray(stack, dtype=np.float32)).unsqueeze(0)
        pred_a = self.seg_clean(tensor).argmax(1)[0]
        pred_b = self.seg_aug(tensor).argmax(1)[0]
        # Activate Dropout2d only; BatchNorm retains its checkpoint running statistics.
        self.restorer.eval()
        for module in self.restorer.modules():
            if isinstance(module, torch.nn.Dropout2d):
                module.train()
        probability_samples, center_samples = [], []
        for _ in range(self.config.mc_samples):
            channels = [self.restorer(tensor[:, [max(0, c - 1), c, min(2, c + 1)]]) for c in range(3)]
            center_samples.append(channels[1])
            probability_samples.append(torch.softmax(self.seg_clean(torch.cat(channels, dim=1)), dim=1))
        probabilities = torch.stack(probability_samples)
        mean = probabilities.mean(0)[0]
        pred_c = mean.argmax(0)
        entropy = -(mean * torch.log(mean + 1e-6)).sum(0)
        variance = probabilities.var(0)[0].sum(0)
        foreground = (pred_c > 0) | (pred_a > 0)
        # Cell 15 reduces the foreground score in NumPy after transferring maps.
        entropy_array, variance_array, foreground_array = entropy.numpy(), variance.numpy(), foreground.numpy()
        score = float((entropy_array + 2 * variance_array)[foreground_array].mean()) if foreground_array.any() else float(entropy_array.mean())
        flagged = score >= self.config.gate_threshold
        restored = torch.stack(center_samples)
        return {
            "segmentation_a": pred_a.numpy().astype(np.uint8),
            "segmentation_b": pred_b.numpy().astype(np.uint8),
            "segmentation_c": pred_c.numpy().astype(np.uint8),
            "segmentation_d": (pred_b if flagged else pred_c).numpy().astype(np.uint8),
            "restored": restored.mean(0)[0, 0].numpy(),
            "restoration_uncertainty": restored.std(0)[0, 0].numpy(),
            "segmentation_uncertainty": entropy_array,
            "epistemic_variance": variance_array,
            "task_uncertainty": score,
            "flagged": flagged,
        }

    def predict_nifti(self, image: nib.spatialimages.SpatialImage, degradation="clean", severity=2, progress=None) -> dict:
        if len(image.shape) != 3 or any(n < 1 for n in image.shape):
            raise ValueError("Choose a non-empty 3D NIfTI volume.")
        canonical = nib.as_closest_canonical(image)
        volume = canonical.get_fdata(dtype=np.float32)
        if not np.isfinite(volume).all():
            raise ValueError("The scan contains NaN or infinite voxel values.")
        low, high = np.percentile(volume, [.5, 99.5])
        volume = np.clip((volume - low) / (high - low + 1e-6), 0, 1)
        shape = volume.shape
        fields = ("processed_input", "restored", "restoration_uncertainty", "segmentation_uncertainty", "epistemic_variance")
        outputs = {key: np.empty(shape, dtype=np.float32) for key in fields}
        outputs.update({f"segmentation_{p}": np.empty(shape, dtype=np.uint8) for p in "abcd"})
        slices = []
        # Local execution extends the notebook's selected foreground slices to all slices.
        # Boundary context is replicated, rather than silently leaving boundary outputs blank.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config.seed)
            for z in range(shape[2]):
                indices = [max(0, z - 1), z, min(shape[2] - 1, z + 1)]
                # Notebook cached arrays are float16, converted back to float32 at inference.
                stack = np.stack([cv2.resize(volume[:, :, i], (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR) for i in indices]).astype(np.float16).astype(np.float32)
                stack = apply_mri_degradation(stack, degradation, severity, seed=1000 + z)
                prediction = self.predict_stack(stack)
                prediction["processed_input"] = stack[1]
                for key in outputs:
                    interpolation = cv2.INTER_NEAREST if key.startswith("segmentation_") and key != "segmentation_uncertainty" else cv2.INTER_LINEAR
                    outputs[key][:, :, z] = cv2.resize(prediction[key], (shape[1], shape[0]), interpolation=interpolation)
                slices.append({"canonical_z": z, "task_uncertainty": prediction["task_uncertainty"], "flagged": prediction["flagged"], "selected_pipeline": "B" if prediction["flagged"] else "C"})
                if progress:
                    progress(z + 1, shape[2])
        # Undo canonical axis permutations/flips; exports retain the original scan geometry.
        transform = nib.orientations.ornt_transform(nib.orientations.io_orientation(canonical.affine), nib.orientations.io_orientation(image.affine))
        outputs = {key: np.ascontiguousarray(nib.orientations.apply_orientation(data, transform)) for key, data in outputs.items()}
        return {"volumes": outputs, "slice_audit": slices, "normalization": [float(low), float(high)],
                "mc_samples": self.config.mc_samples, "gate_threshold": self.config.gate_threshold,
                "degradation": degradation, "severity": 0 if degradation == "clean" else severity}
