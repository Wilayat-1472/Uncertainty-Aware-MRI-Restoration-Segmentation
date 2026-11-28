# Uncertainty-Aware MRI Restoration & Segmentation (UAR-Seg)

This repository follows [Uncertainty_Aware_MRI_Restoration_for_Robust_Anatomical_Segmentation.ipynb](notebooks/Uncertainty_Aware_MRI_Restoration_for_Robust_Anatomical_Segmentation.ipynb).
The notebook is the reference for training, preprocessing, degradation simulation,
and evaluation. The CLI and local interface run its exported trained weights.

The research question is whether MRI restoration helps downstream segmentation,
when it harms organ boundaries, and whether task-aware uncertainty can identify
those cases. The final saved results show useful noise recovery, but limited
failure detection. They do not establish a reliable safety gate.

## Dataset and preprocessing

The notebook downloads TotalSegmentator MRI v3.0.0, inspects 1,296 examinations,
and retains 768 abdominal examinations with at least 200 foreground voxels in
any target organ. The retained official split is 699 train and 69 test scans.
It uses a source-stratified subset of complete five-organ scans: 140 training
patients and 30 validation patients, with all 69 retained test patients held out.

The five classes, in saved bundle order, are:

| Label | Organ |
| --- | --- |
| 0 | Background |
| 1 | Liver |
| 2 | Spleen |
| 3 | Left kidney |
| 4 | Right kidney |
| 5 | Stomach |

Notebook cell 4 reorients each volume to RAS+, clips and scales the whole volume
using its 0.5th and 99.5th intensity percentiles to `[0, 1]`, and resizes each
axial slice to 192×192 with OpenCV linear interpolation. Three adjacent slices
form a `[3, 192, 192]` input. Labels use nearest-neighbor interpolation. There
is no z-score normalization or fixed-millimeter resampling in that cell.

Up to ten organ-containing, non-boundary slices are selected per scan using
ground-truth masks (at least 150 foreground pixels). Saved counts are 1,397
training, 300 validation, and 690 test slices. The cache stores float16 inputs,
which are converted back to float32 for inference.

## Models and four pipelines

The exported `models/uar_seg_cpu_bundle.joblib` contains `seg_clean`, `seg_aug`,
`restorer`, `img_size=192`, and the five-organ list. The final v2 segmenters
use base width 32; the MC residual restorer uses base width 24 and Dropout2d
probability 0.15. The loader validates checkpoint keys and shapes; missing or
incompatible weights raise an error rather than producing placeholder masks.

| Pipeline | Notebook behavior |
| --- | --- |
| A | Clean-trained `SegUNet25D` directly on the input triplet |
| B | Degradation-augmented `SegUNet25D` directly on the input triplet |
| C | Six stochastic restored triplets → clean segmenter → mean class probabilities → argmax |
| D | Select B when C's slice task uncertainty is at or above the threshold; otherwise select C |

For C, each of the triplet's channels is restored using the notebook's local
channel windows `[0,0,1]`, `[0,1,2]`, and `[1,2,2]`. BatchNorm stays in evaluation
mode while restorer Dropout2d is enabled. Predictive entropy is
`-sum(mean_probs * log(mean_probs + 1e-6))`; epistemic variance is the sum of
sample class-probability variances. The gate score averages
`entropy + 2 * variance` over `(pred_C > 0) | (pred_A > 0)`. If that region is
empty, it uses the whole-slice mean entropy, as in notebook cell 15.

The D threshold is **0.28185319900512695**, the 75th percentile of task uncertainty
on the saved *degraded test rows*. This is the final v2 rule, not the earlier
80th-percentile restoration-std rule. It is test-derived and is not an
independently calibrated threshold for new scans.

## Degradations and training

Cell 5 implements the following deterministic simulations when a seed is given:

- Rician noise: sigma 0.04, 0.08, or 0.13 for severity 1, 2, or 3.
- Low resolution: spatial area downsampling by 2, 3, or 4, followed by cubic
  upsampling. This is not a k-space or explicit motion simulation.
- Bias field: a smooth multiplicative field with strengths 0.25, 0.45, or 0.65.
- Composite: bias, then low resolution at `max(1, severity - 1)`, then Rician noise.

The notebook first trains base-24 segmenters for 15 epochs, then trains the
final base-32 v2 segmenters for 35 epochs with AdamW, cosine scheduling, and a
present-organ Dice + cross-entropy loss. The restorer trains for 15 epochs with
L1 + 0.25 × Sobel edge loss. Cell 17 exports the v2 segmentation checkpoints
when available, with earlier checkpoints as a fallback.

## Saved final benchmark

Cell 15 evaluates six conditions over 690 slices: clean, Rician severity 2,
Rician severity 3, low-resolution severity 3, bias severity 3, and composite
severity 3. `results/uar_seg_v2_results.csv` has 4,140 rows from 69 test subjects.
The Rician row below pools both severities, matching the notebook summary.
Dice is averaged over organs present in the ground truth; HD95 uses pixel
spacing with a 50 mm penalty for an empty prediction or ground truth.

| Degradation | Dice A | Dice B | Dice C | Dice D | HD95 A (mm) | HD95 C (mm) | HD95 D (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 0.6052 | 0.6062 | 0.6038 | 0.6126 | 32.8388 | 32.9481 | 32.8360 |
| Rician | 0.2792 | 0.5637 | 0.4440 | 0.4495 | 98.2294 | 49.7875 | 49.1007 |
| Low resolution | 0.4349 | 0.5604 | 0.4434 | 0.5279 | 48.4293 | 48.1589 | 42.4377 |
| Bias | 0.6014 | 0.6046 | 0.6026 | 0.6102 | 32.2914 | 32.3315 | 32.8017 |
| Composite | 0.1304 | 0.4954 | 0.2691 | 0.2826 | 110.6229 | 68.6188 | 67.5403 |

Restoration improves the clean-trained baseline under noise, but Pipeline B
outperforms C and D on the pooled Rician and composite conditions. Restoration
harms Dice by more than 0.02 relative to A on **412/3,450 degraded rows (11.9%)**.
Task uncertainty AUROC is **0.4533** for restoration harm and **0.5911** for severe
segmentation failure (Dice C < 0.55). These are limited detection results.

Recompute these values and the D routing from the saved CSV:

```bash
.venv/bin/python scripts/audit_results.py
```

The CSV was saved before the notebook adds D columns, so the audit script
reconstructs them using the notebook rule. The supplied figure in
`assets/uar_seg_clinical_audit.png` shows selected Rician success/harm examples.

## Setup in this project's virtual environment

From the project directory:

```bash
python -m venv .venv  # Only if it does not exist.
source .venv/bin/activate
python -m pip install --upgrade pip --timeout 120 --retries 10
python -m pip install 'torch>=2.2.0' --index-url https://download.pytorch.org/whl/cpu --timeout 120 --retries 10
python -m pip install -r requirements.txt --timeout 120 --retries 10
python -m pip check
```

Install CPU PyTorch first to avoid CUDA downloads. For GPU experimentation,
choose the appropriate build from the [PyTorch installer](https://pytorch.org/get-started/locally/).
The provided local inference code runs on CPU. OpenCV is required for notebook
preprocessing; scikit-image supports the notebook's image-quality metrics.
MONAI is not used by this notebook. `requirements-core.txt` lists the non-PyTorch
base dependencies; use the full requirements for inference and notebook work.

## Local interface

```bash
.venv/bin/python app.py
```

Open **http://127.0.0.1:8501** (or use `--port 8502`). Upload a 3D `.nii` or
`.nii.gz` volume, or load the included sample. Choose the exported segmentation
pipeline and optionally simulate a degradation. All four masks are computed
and available for comparison. Full-volume CPU processing with six MC passes
can take several minutes; the interface prevents concurrent runs.

Browse the raw scan, normalized model input, restored image, A/B/C/D masks,
MC restoration standard deviation, and C predictive entropy. Label colors are
fixed by organ. Uncertainty displays use fixed scales across slices. The C
entropy map describes C even when D selects B; it is not D's confidence map.

Each run saves source-geometry NIfTI volumes, `summary.csv`, `slice_audit.csv`,
and `metadata.json` in `results/interface/<run-id>/`. The gate audit records
canonical axial slice indices, task scores, and B/C routing. Outputs preserve
the input affine and spacing; the viewer uses the source voxel axes.
Restored and processed-input intensities are normalized, not scanner units.

Processing is local, bound to `127.0.0.1`, with no external inference service.
Uploads are limited to 256 MB and 32 million voxels; 4D scans and non-finite
values are rejected. Stop with Ctrl+C. Results persist on disk, while session
download links expire on restart. The local server has no multi-user login.

## CLI

```bash
.venv/bin/python predict.py \
  --input samples/sample_s0630.nii \
  --model models/uar_seg_cpu_bundle.joblib \
  --pipeline D \
  --output-dir results
```

To simulate the notebook's severe Rician condition, add
`--degradation rician --severity 3`. Defaults are six MC samples, random seed 42,
four CPU threads, and the test-derived threshold above. `--mc-samples`,
`--gate-threshold`, `--seed`, and `--threads` are available for explicit experiments.
Changing them changes the experiment.

The CLI prefixes files with the sample name: `sample_s0630_segmentation.nii.gz`
is the selected mask (also saved as `_seg.nii.gz` for CLI compatibility); `_segmentation_a` through `_segmentation_d` are the four
masks. It also saves raw/processed input, restoration, restoration std, C entropy,
C epistemic variance, summary, slice audit, and run metadata.

## Reproduction limits and source map

The local runner extends the notebook to whole volumes, including slices without
organs; it repeats boundary context for first/last slices. The notebook evaluates
up to ten foreground slices per patient and excludes boundary slices. Local
simulation seeds use `1000 + canonical_z`, whereas the benchmark uses
`1000 + test-row index`. Local MC seed 42 makes repeated local runs reproducible;
it does not reproduce the notebook's historical stochastic RNG state. There are
no ground-truth masks in the local upload flow, so it does not report Dice,
HD95, PSNR, or SSIM for a new scan. Reproduce the published benchmark in the
notebook with the dataset and cached split files, not by treating local
whole-volume outputs as new benchmark measurements.

See [docs/notebook_alignment.md](docs/notebook_alignment.md) for the cell-to-code
mapping and [the notebook](notebooks/Uncertainty_Aware_MRI_Restoration_for_Robust_Anatomical_Segmentation.ipynb)
for the complete training and evaluation sequence. Its Colab/Kaggle paths and
dataset download commands need environment-specific configuration.

## Project structure and verification

```text
app.py                 Local browser server
web/                   HTML, CSS, JavaScript interface
predict.py             CLI
src/models.py          Notebook U-Net architectures
src/inference.py       Preprocessing, degradation, MC prediction, gating
src/run.py             Shared execution and geometry-preserving export
scripts/audit_results.py  Recompute notebook v2 findings
notebooks/             Authoritative research workflow
models/                Trained state-dictionary bundle
samples/               Included MRI scan
results/               Research CSVs and generated outputs
assets/                Notebook audit figure
tests/                 Notebook parity, geometry, HTTP and export checks
```

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m pip check
```
