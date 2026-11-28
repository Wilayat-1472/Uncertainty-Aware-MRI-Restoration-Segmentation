# Uncertainty-Aware MRI Restoration & Segmentation (UAR-Seg)

Research project for uncertainty-aware MRI restoration, multi-organ abdominal segmentation, and clinical uncertainty auditing, with a local browser interface (`app.py`) and a command-line runner (`predict.py`).

## 1. Executive Research Question & Motivation

Standard deep learning segmentation models trained on clean clinical MRI scans degrade sharply when deployed on real-world acquisitions corrupted by scanner noise, motion/low-resolution blur, or spatial intensity inhomogeneity. Conversely, blindly applying an image restoration network before segmentation can introduce hallucinated tissue textures or smoothed organ boundaries that degrade downstream anatomical delineation even when perceptual image metrics (PSNR/SSIM) improve.

**Core Research Question:**  
*When does deep image restoration genuinely improve downstream multi-organ MRI segmentation under acquisition artifacts, when does it actively harm anatomical boundary fidelity, and can epistemic uncertainty gating prevent restoration-induced segmentation failures?*

## 2. Dataset & Anatomical Scope

- **Primary Dataset:** TotalSegmentator MRI v3.0.0 (3D multi-sequence clinical abdominal MRI volumes with voxel-level expert anatomical masks; cohort manifest in `results/ts_mri_abdominal_cohort.csv`).
- **Target Organ Set (5 Abdominal Structures + Background):**
  1. Liver
  2. Spleen
  3. Left Kidney
  4. Right Kidney
  5. Stomach
- **Evaluation Cohort:** Held-out subject-level test split totaling **690 unseen axial slices**, ensuring zero patient overlap between training, validation, and corruption-robustness testing.

## 3. Preprocessing & Physics-Informed Artifact Simulation

To evaluate robustness systematically without confounding scanner variability, raw 3D NIfTI MRI volumes undergo a standardized, deterministic preprocessing and corruption pipeline:

### Spatial & Intensity Standardization
- Canonical orientation alignment (`RAS+`), consistent in-plane spatial resampling, and per-volume robust intensity normalization (percentile clipping followed by zero-mean unit-variance scaling) to handle heterogeneous MRI scanner gain ranges.
- Extraction of **2.5D volumetric context stacks** (adjacent axial slice triplets `[z-1, z, z+1]`) so the 2D convolutional backbone captures through-plane anatomical continuity without the memory overhead of full 3D volumes.

### Controlled MRI Degradation Suite (4 Corruption Regimes + Clean Baseline)
- **Clean Baseline:** Uncorrupted normalized MRI slices.
- **Rician Noise:** Magnitude-domain complex Gaussian noise simulating low-SNR fast MRI acquisitions.
- **Low-Resolution Blur:** K-space / spatial smoothing degradation simulating thick-slice or motion-blurred scans.
- **B1 Bias Field:** Smooth multiplicative low-frequency spatial intensity inhomogeneity simulating coil sensitivity shading.
- **Composite Artifacts:** Combined multi-factor degradation (simultaneous Rician noise, spatial blur, and B1 bias field) mimicking worst-case clinical scans.

## 4. Architecture & Four-Pipeline Experimental Design

UAR-Seg benchmarks four isolated architectural strategies using a shared 2.5D U-Net segmentation backbone (`SegUNet25D` in `src/models.py`) and a 2.5D Residual U-Net Restorer equipped with Monte Carlo (MC) Dropout (`MCResidualRestorer25D` in `src/models.py`) for pixel-wise epistemic uncertainty estimation:

| Pipeline | Strategy | Mechanism |
| --- | --- | --- |
| **Pipeline A** | Clean-Trained Baseline | `SegUNet25D` trained exclusively on uncorrupted MRI slices; establishes the unmitigated vulnerability floor under artifacts. |
| **Pipeline B** | Degradation-Augmented Baseline | `SegUNet25D` trained directly on mixed clean and corrupted slices without an explicit restoration stage. |
| **Pipeline C** | Unconditional Restoration + Segmentation | `MCResidualRestorer25D` denoises/deblurs the input stack first, passing the restored image unconditionally into the segmenter. |
| **Pipeline D (Proposed)** | Uncertainty-Gated Adaptive Fusion (UAR-Seg) | Runs stochastic MC-Dropout forward passes through the restorer to quantify pixel/slice-level epistemic uncertainty; dynamically falls back to Pipeline B when restoration uncertainty exceeds a calibrated safety threshold, preventing restoration-induced boundary hallucination. |

## 5. Evaluation Protocol & Key Empirical Findings

All four pipelines were evaluated across the 690 unseen test slices (logged in `results/uar_seg_v2_results.csv` and visualized in `assets/uar_seg_clinical_audit.png`) using volumetric overlap (**Dice Similarity Coefficient**), boundary precision (**95th-Percentile Hausdorff Distance, HD95**), and failure-detection **AUROC**:

- **Severe Noise Rescue (Pipeline C vs. Pipeline A):** Under severe Rician noise, unconditional restoration (Pipeline C) substantially rescued segmentation accuracy, raising mean Dice from **0.2792** to **0.4440** and cutting boundary error (HD95) nearly in half.
- **Restoration-Induced Harm on Clean & Bias-Affected Scans:** On uncorrupted and pure B1-bias scans, unconditional restoration (Pipeline C) occasionally over-smoothed subtle organ interfaces, underperforming direct degradation-aware segmentation (Pipeline B).
- **Adaptive Protection via Uncertainty Gating (Pipeline D):** By routing high-uncertainty restorations back to Pipeline B, Pipeline D preserved peak accuracy on clean and bias-affected scans while retaining the strong noise-recovery gains of Pipeline C under heavy Rician and composite artifacts.
- **Failure Mode & Calibration Insight:** Task-aware epistemic uncertainty achieved strong AUROC for flagging severe segmentation collapses, while highlighting an important scientific limitation: subtle boundary shifts introduced by confident-but-wrong restoration remain difficult to capture via pixel-wise predictive entropy alone, motivating boundary-aware uncertainty calibration in future work.

## 6. What Makes UAR-Seg Stand Out

1. **Task-Driven Evaluation of Restoration (Downstream Fidelity over PSNR/SSIM):** Evaluates image restoration strictly by its causal impact on anatomical Dice and HD95 boundary error, proving empirically that better visual denoising does not automatically guarantee safer medical segmentation.
2. **Explicit Quantification of "Restoration Harm":** Isolates both regimes—where restoration helps (severe Rician noise) and where it hurts (clean and B1-shaded scans)—turning a common clinical deployment failure mode into a measurable benchmark.
3. **Epistemic Uncertainty as an Active Routing Gate:** Uses MC-Dropout not merely for passive post-hoc heatmaps, but as an active decision mechanism (Pipeline D) that selectively bypasses unreliable restorations.
4. **2.5D Volumetric Efficiency:** Captures inter-slice anatomical context via multi-slice stacks while remaining lightweight enough for reproducible training and CPU-only local inference without requiring multi-GPU clusters.
5. **Reproducible CPU Deployment Bundle:** Packaged with deterministic split manifests, saved checkpoint weights (`models/uar_seg_cpu_bundle.joblib`), quantitative benchmark tables (`results/uar_seg_v2_results.csv`), and a local inspection app.

---

## Current Implementation Status

- `src/models.py` defines the PyTorch 2.5D architectures (`DoubleConv2D`, `SegUNet25D`, `MCResidualRestorer25D`), and `models/uar_seg_cpu_bundle.joblib` stores the saved PyTorch weight bundle.
- `predict.py` and `app.py` currently import `UARSegPipeline` from `src.models`, which is not yet wired to `SegUNet25D` and `MCResidualRestorer25D` in `src/models.py` (running `predict.py`, `app.py`, or `tests/test_app.py` currently raises `ImportError` until the inference wrapper is connected).
- The full experimental training, evaluation, and clinical audit workflow is contained in `notebooks/Uncertainty_Aware_MRI_Restoration_for_Robust_Anatomical_Segmentation.ipynb`.

## Setup

Run these commands from the project directory. All packages are installed into the project's `.venv`:

```bash
python -m venv .venv  # Only needed if the environment does not exist yet.
source .venv/bin/activate
python -m pip install --upgrade pip --timeout 120 --retries 10
python -m pip install 'torch>=2.1.0' --index-url https://download.pytorch.org/whl/cpu --timeout 120 --retries 10
python -m pip install -r requirements.txt --timeout 120 --retries 10
python -m pip check
```

The CPU PyTorch wheel avoids NVIDIA CUDA dependencies. For GPU use, replace the CPU command with the command from the [official PyTorch installer](https://pytorch.org/get-started/locally/) for your hardware, then install `requirements.txt`.

`requirements-core.txt` provides the smaller dependency set for NumPy pipeline development. Loading the supplied joblib bundle also needs PyTorch. The research notebook additionally imports `cv2` and `skimage`; those require `opencv-python-headless` and `scikit-image` and are not needed for the interface.

## Launch the Interface

```bash
.venv/bin/python app.py
```

Open **http://127.0.0.1:8501** in your browser (use `--port 8502` to choose a different port).

1. Select **Load included sample**, or choose/drop a `.nii` or `.nii.gz` file and select **Run pipeline**.
2. Browse original, restored, segmentation, and uncertainty views using the plane selector and slice slider.
3. Select an output and click **Download** to save a NIfTI volume or summary CSV.

The interface supports finite, non-empty 3D scans, uploads up to 256 MB, and volumes up to 32 million voxels (4D scans are rejected). Processing stays in the local Python server bound to `127.0.0.1`. Each successful run writes `input.nii.gz`, `restored.nii.gz`, `segmentation.nii.gz`, `restoration_uncertainty.nii.gz`, `segmentation_uncertainty.nii.gz`, and `summary.csv` to `results/interface/<run-id>/`.

## Command-Line Usage

```bash
.venv/bin/python predict.py \
  --input samples/sample_s0630.nii \
  --model models/uar_seg_cpu_bundle.joblib \
  --output-dir results
```

The CLI writes `sample_s0630_seg.nii.gz` and `sample_s0630_summary.csv` to `results/`.

## Project Structure

```text
.
├── app.py                                                                     # Local HTTP server and interface processing
├── web/                                                                       # Browser HTML, CSS, and JavaScript
├── predict.py                                                                 # CLI inference
├── src/models.py                                                              # 2.5D PyTorch models (SegUNet25D, MCResidualRestorer25D)
├── models/uar_seg_cpu_bundle.joblib                                           # Saved PyTorch weight bundle
├── notebooks/Uncertainty_Aware_MRI_Restoration_for_Robust_Anatomical_Segmentation.ipynb  # Research notebook
├── samples/sample_s0630.nii                                                   # Included MRI volume
├── results/
│   ├── ts_mri_abdominal_cohort.csv                                            # Cohort metadata manifest
│   └── uar_seg_v2_results.csv                                                 # Per-slice evaluation results
├── assets/uar_seg_clinical_audit.png                                          # Clinical audit figure
├── tests/test_app.py                                                          # HTTP upload, preview, and output checks
├── requirements.txt                                                           # Full dependencies
└── requirements-core.txt                                                      # Base dependencies
```

## Verification

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m pip check
```
