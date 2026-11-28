# Notebook alignment

Reference: `notebooks/Uncertainty_Aware_MRI_Restoration_for_Robust_Anatomical_Segmentation.ipynb`.
Cell indices below are zero-based (the notebook has 18 code cells).

| Notebook cells | Local implementation or artifact |
| --- | --- |
| 0–3 | Dataset inspection and cohort selection; `results/ts_mri_abdominal_cohort.csv` |
| 4 | `src/inference.py`: RAS+, 0.5/99.5 percentile scaling, OpenCV 192×192 triplets, float16 cache round-trip |
| 5 | `apply_mri_degradation`: same Rician, area/cubic blur, bias and composite equations |
| 7–10 | Notebook retains datasets, training loops and restorer training |
| 8 | `src/models.py`: matching layer names and forward definitions |
| 11 | Dropout2d enabled while BatchNorm remains in eval mode; restored mean/std |
| 14 | Final v2 base-32 segmentation training, retained in notebook |
| 15 | `predict_stack`: six MC restored stacks, mean probabilities, entropy, variance, task score and 75th-percentile D gate |
| 15 saved CSV | `scripts/audit_results.py`: reconstruct D and recompute table, harm count and AUROCs |
| 16 | Restored center mean, predictive entropy and organ-colored mask inspection |
| 17 | Strict loading of `seg_clean`, `seg_aug`, `restorer`, `img_size`, `organs`; base widths inferred from tensors |

The local workflow does not silently substitute untrained or all-zero models.
All four masks are generated; selecting A/B/C/D changes the exported primary
mask. Entropy and epistemic variance describe C. D routes whole canonical axial
slices and does not blend pixels or change the C uncertainty estimator.

The notebook's earlier evaluation uses restoration standard deviation and an
80th-percentile gate. The local default follows the later **v2 cell 15** task
uncertainty and **75th percentile** instead. The cutoff is recomputed from the
saved degraded test rows: 0.28185319900512695. It is not independent validation
or a guaranteed failure detector.

Local additions are full-volume inference, replicated boundary context,
inverse orientation to source geometry, HTTP upload/download and an explicit
seed. They are documented extensions, not original benchmark steps. Ground-truth
foreground slice selection, the historical random-number state, training and
benchmark evaluation remain in the notebook. The notebook itself is unchanged.
