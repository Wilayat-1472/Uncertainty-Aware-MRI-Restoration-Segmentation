"""Recompute the final notebook v2 benchmark from its saved per-slice CSV."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def summarize(path):
    data = pd.read_csv(path)
    degraded = data[data.deg_type != 'clean']
    threshold = float(np.quantile(degraded.task_uncertainty, .75))
    flagged = data.task_uncertainty >= threshold
    data['dice_D'] = np.where(flagged, data.dice_B, data.dice_C)
    data['hd95_D'] = np.where(flagged, data.hd95_B, data.hd95_C)
    harmed = degraded.dice_C < degraded.dice_A - .02
    return {
        'rows': len(data), 'test_subjects': int(data.image_id.nunique()),
        'gate_threshold': threshold,
        'restoration_harm_count': int(harmed.sum()), 'degraded_rows': len(degraded),
        'auroc_restoration_harm': float(roc_auc_score(harmed, degraded.task_uncertainty)),
        'auroc_severe_failure': float(roc_auc_score(degraded.dice_C < .55, degraded.task_uncertainty)),
        'by_degradation': data.groupby('deg_type')[['dice_A','dice_B','dice_C','dice_D','hd95_A','hd95_C','hd95_D']].mean().round(4).to_dict('index'),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parents[1] / 'results' / 'uar_seg_v2_results.csv')
    args = parser.parse_args()
    print(json.dumps(summarize(args.results), indent=2))
