# Uncertainty-Aware MRI Restoration & Segmentation

**UAR-Seg** studies how MRI restoration affects downstream anatomical segmentation
and whether task-aware uncertainty can identify restoration-induced failures.
It includes the Google Colab research notebook, trained checkpoints exported for CPU use, benchmark results,
a command-line runner, and a local browser interface for five-organ inference.

The implementation follows the **final v2 experiment** in the
[research notebook](notebooks/Uncertainty_Aware_MRI_Restoration_for_Robust_Anatomical_Segmentation.ipynb).
The interface and CLI load the trained weights and compute all four experimental
pipelines. Missing or incompatible checkpoints raise an error.

## Research environment: Google Colab GPU

The research notebook was developed and executed in **Google Colab with a GPU
runtime**. Model training and the reported research evaluations used CUDA in
that Colab runtime. The notebook metadata specifies `accelerator: GPU`, and its
saved execution output confirms `Using device: cuda`.

To run the research workflow, open the
[notebook](notebooks/Uncertainty_Aware_MRI_Restoration_for_Robust_Anatomical_Segmentation.ipynb)
in Google Colab, select a GPU hardware accelerator in the runtime settings, and
run the cells in sequence. The notebook uses `/content` paths for the dataset,
slice cache, checkpoints, and evaluation artifacts. It exports the trained
weights into a portable CPU bundle for the separate local application.

## Local setup: CPU inference

The **local interface and CLI** have been validated on **Linux with Python 3.12.3
and CPU PyTorch**. This local validation is separate from the Colab GPU research
runtime and does not describe the hardware used to produce the benchmark.
Run the following from the repository root:

```bash
git clone https://github.com/Wilayat-1472/Uncertainty-Aware-MRI-Restoration-Segmentation.git
cd Uncertainty-Aware-MRI-Restoration-Segmentation

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip --timeout 120 --retries 10
python -m pip install 'torch>=2.2.0' --index-url https://download.pytorch.org/whl/cpu --timeout 120 --retries 10
python -m pip install -r requirements.txt --timeout 120 --retries 10
python -m pip check
```

Installing the CPU PyTorch build first avoids CUDA dependency downloads. All
commands below use this project's `.venv` explicitly. OpenCV provides the
notebook's resizing and degradation operations; scikit-image supports its
image-quality evaluation. MONAI is not used by this workflow.

The repository includes a trained bundle at `models/uar_seg_cpu_bundle.joblib`
and a sample volume at `samples/sample_s0630.nii`. Training the models again
is not required to use the local interface or CLI.

## Browser interface

```bash
.venv/bin/python app.py
```

Open **http://127.0.0.1:8501**. Use `--port 8502` to select another port.

1. Upload a 3D `.nii` or `.nii.gz` volume, or select **Load included sample**.
2. Choose the primary segmentation pipeline and, optionally, a simulated
   degradation and severity.
3. Run inference and browse the normalized input, restoration, A/B/C/D masks,
   restoration standard deviation, and predictive entropy.
4. Download the NIfTI outputs, summary CSV, slice-level gate audit, or run metadata.

All four pipelines are computed for comparison. The primary selection determines
which mask is exported as `segmentation.nii.gz`. Full-volume CPU inference with
six Monte Carlo passes can take several minutes. The server permits one
inference run at a time.

Processing remains local to the Python server, which binds to `127.0.0.1`.
Uploads are limited to **256 MB** and **32 million voxels**. Only non-empty,
finite 3D volumes are accepted. Stop the server with **Ctrl+C**. Output files
remain on disk; download links from the session expire after a server restart.
The server is intended for local use and does not provide multi-user login.

## Command-line inference

Run the included scan through the uncertainty-gated pipeline:

```bash
.venv/bin/python predict.py \
  --input samples/sample_s0630.nii \
  --model models/uar_seg_cpu_bundle.joblib \
  --pipeline D \
  --output-dir results
```

To simulate severe Rician noise, add `--degradation rician --severity 3`.

| Option | Default | Purpose |
| --- | --- | --- |
| `--pipeline` | `D` | Primary exported mask: A, B, C, or D |
| `--degradation` | `clean` | Input unchanged, Rician noise, low resolution, bias, or composite |
| `--severity` | `2` | Simulated degradation severity: 1, 2, or 3 |
| `--mc-samples` | `6` | Monte Carlo restoration passes |
| `--gate-threshold` | `0.28185319900512695` | Slice-level B/C routing threshold |
| `--seed` | `42` | Local Monte Carlo random seed |
| `--threads` | `4` | CPU inference threads |

Changing the MC count, seed, threshold, or degradation changes the experiment.
The local runner executes on CPU. The original training and evaluation workflow
was executed in the notebook on Google Colab with a GPU runtime.

## Output files

Interface runs are saved under `results/interface/<run-id>/`. CLI files are
saved directly in `--output-dir` with the sample name as a prefix.

| Output | Description |
| --- | --- |
| `input.nii.gz` | Original scan in source intensity units |
| `processed_input.nii.gz` | Normalized model input, including any selected simulation |
| `restored.nii.gz` | Mean Monte Carlo restored center slices |
| `segmentation_a.nii.gz` – `segmentation_d.nii.gz` | Masks from all four pipelines |
| `segmentation.nii.gz` | Selected primary mask |
| `restoration_uncertainty.nii.gz` | Standard deviation of MC restoration predictions |
| `segmentation_uncertainty.nii.gz` | Pipeline C predictive entropy |
| `epistemic_variance.nii.gz` | Pipeline C class-probability variance, summed over classes |
| `summary.csv` | Aggregate uncertainty, gate counts, and run settings |
| `slice_audit.csv` | Canonical axial indices, task scores, flags, and B/C routing |
| `metadata.json` | Geometry, normalization limits, model checksum, seed, and provenance |

The CLI also saves the selected mask as `<sample>_seg.nii.gz` for compatibility.
All exported volumes preserve the source affine and voxel spacing. Processed
and restored intensities are normalized to `[0, 1]`. Inference operates in RAS+
orientation, while exports and the slice viewer use the original voxel axes.
The entropy and variance maps describe **Pipeline C**, including where D selects B.

## Experimental design

The target classes are background, liver, spleen, left kidney, right kidney,
and stomach, with labels **0–5** in that order.

| Pipeline | Method |
| --- | --- |
| **A — Clean baseline** | Clean-trained 2.5D U-Net applied directly to the input triplet |
| **B — Augmented baseline** | Degradation-augmented 2.5D U-Net applied directly to the input triplet |
| **C — MC restoration** | Six stochastic restored triplets, followed by the clean segmenter; predictions use mean class probabilities |
| **D — Uncertainty gate** | Select B when C's task uncertainty meets or exceeds the threshold; otherwise select C |

Preprocessing matches notebook cell 4: RAS+ reorientation, whole-volume
0.5th–99.5th percentile scaling, OpenCV resizing to **192×192**, and adjacent
three-slice context. The final segmenters use base width 32. The residual
restorer uses base width 24 and Dropout2d probability 0.15, with BatchNorm held
in evaluation mode during MC sampling.

The gate score combines predictive entropy and twice the epistemic variance
over predicted foreground. Its default threshold is the **75th percentile of
task uncertainty on the notebook's degraded test rows**. This is an exploratory,
test-derived threshold; it has not been independently calibrated for new scans.

See [methodology](docs/methodology.md) for the preprocessing, degradation equations,
training stages, and uncertainty calculation, and
[notebook alignment](docs/notebook_alignment.md) for the cell-to-code mapping.

## Benchmark results and interpretation

The retained abdominal cohort contains 768 examinations: 699 from the official
training split and 69 from the official test split. The notebook selects 140
training patients and 30 validation patients, retaining all 69 test patients.
It caches 1,397 training, 300 validation, and 690 test slices.

The final CSV contains **4,140 slice-condition evaluations** across clean,
Rician severity 2, Rician severity 3, low-resolution severity 3, bias severity 3,
and composite severity 3. The Rician summary below pools both severities,
matching the notebook. Dice is averaged over organs present in the ground truth.

| Condition | Dice A | Dice B | Dice C | Dice D | HD95 A (mm) | HD95 C (mm) | HD95 D (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 0.6052 | 0.6062 | 0.6038 | 0.6126 | 32.8388 | 32.9481 | 32.8360 |
| Rician | 0.2792 | 0.5637 | 0.4440 | 0.4495 | 98.2294 | 49.7875 | 49.1007 |
| Low resolution | 0.4349 | 0.5604 | 0.4434 | 0.5279 | 48.4293 | 48.1589 | 42.4377 |
| Bias | 0.6014 | 0.6046 | 0.6026 | 0.6102 | 32.2914 | 32.3315 | 32.8017 |
| Composite | 0.1304 | 0.4954 | 0.2691 | 0.2826 | 110.6229 | 68.6188 | 67.5403 |

Restoration improves the clean-trained baseline under noise, but the augmented
baseline B outperforms C and D on pooled Rician and composite conditions.
Restoration reduces Dice by more than 0.02 relative to A in **412 of 3,450
degraded evaluations (11.9%)**. Task uncertainty yields AUROC **0.4533** for
restoration harm and **0.5911** for severe failure, defined as Dice C < 0.55.
These findings indicate limited failure detection and do not establish a
reliable safety gate.

Recompute the table, threshold, harm count, and AUROCs:

```bash
.venv/bin/python scripts/audit_results.py
```

The script reconstructs D from `results/uar_seg_v2_results.csv`, which was saved
before the notebook added the D columns. The
[audit figure](assets/uar_seg_clinical_audit.png) presents selected Rician success
and harm examples.

![Selected notebook cases comparing degraded input, MC restoration, task uncertainty, and segmentation](assets/uar_seg_clinical_audit.png)

## Reproducibility and validation

The local runner extends the notebook to full volumes and replicates context
at boundary slices. The notebook benchmark instead selects up to ten
organ-containing, non-boundary slices per patient using ground-truth masks.
Local simulation seeds use `1000 + canonical_z`; the benchmark uses
`1000 + test-row index`. Seed 42 makes repeated local runs reproducible, but
does not recreate the notebook's historical random-number state.

Uploaded scans have no ground-truth masks in the local workflow. Consequently,
the interface does not report Dice, HD95, PSNR, or SSIM for new scans. Reproduce
the research benchmark with the notebook, dataset, and cached split files.
The original execution environment was Google Colab GPU with `/content` paths.
Although the export code also contains Kaggle path fallbacks, running outside
Colab requires environment-specific path and runtime configuration.

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m pip check
```

The nine automated tests cover notebook architecture and degradation parity,
the original v2 MC prediction block, gate routing, threshold reconstruction,
orientation round trips, upload validation, previews, and geometry-preserving
downloads. The complete included **320×160×240** MRI volume has also completed
CPU inference with all four pipelines and six MC passes, preserving its source
geometry. Browser upload, degradation controls, output views, and responsive
layout have been checked with an excerpt of that scan. These execution checks
do not constitute a new benchmark evaluation.

## Repository structure

```text
app.py                       Local HTTP interface
web/                         Browser HTML, CSS, and JavaScript
predict.py                   Command-line runner
src/models.py                Notebook U-Net architectures
src/inference.py             Preprocessing, MC prediction, and gating
src/run.py                   Shared execution and NIfTI export
scripts/audit_results.py      Saved-benchmark audit
docs/                        Methodology and notebook alignment
notebooks/                   Reference research notebook
models/                      Exported trained CPU bundle
samples/                     Included MRI scan
results/                     Research CSVs and local outputs
assets/                      Research audit figure
tests/                       Automated parity and integration tests
requirements.txt             Complete dependencies
requirements-core.txt        Base dependencies excluding PyTorch
```

The virtual environment, caches, local configuration, uploaded/generated run
folders, and inference outputs are excluded from version control through
[`.gitignore`](.gitignore).
