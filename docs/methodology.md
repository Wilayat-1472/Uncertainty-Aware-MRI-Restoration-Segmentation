# Methodology and notebook reference

Reference: [research notebook](../notebooks/Uncertainty_Aware_MRI_Restoration_for_Robust_Anatomical_Segmentation.ipynb).
This document describes the notebook’s final v2 experiment and its local inference port.
The research notebook was executed in Google Colab with a GPU runtime (CUDA).
The exported CPU bundle supports the separate local interface and CLI; local CPU
validation is not the execution environment of the reported research benchmark.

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


## Local reproduction boundaries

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


See [notebook alignment](notebook_alignment.md) for the cell-to-code mapping.
