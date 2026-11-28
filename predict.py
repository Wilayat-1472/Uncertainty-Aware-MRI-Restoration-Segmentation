"""Run the notebook's final A/B/C/D pipelines with the exported trained weights."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
import torch

from src.inference import InferenceConfig, NOTEBOOK_GATE_THRESHOLD, UARSegPipeline
from src.run import run_inference


def load_pipeline(model_path: Path, config: InferenceConfig | None = None) -> UARSegPipeline:
    return UARSegPipeline.from_bundle(model_path, config)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('samples/sample_s0630.nii'))
    parser.add_argument('--model', type=Path, default=Path('models/uar_seg_cpu_bundle.joblib'))
    parser.add_argument('--output-dir', type=Path, default=Path('results'))
    parser.add_argument('--pipeline', choices=list('ABCD'), default='D')
    parser.add_argument('--degradation', choices=['clean','rician','lowres','bias','composite'], default='clean')
    parser.add_argument('--severity', type=int, choices=[1,2,3], default=2)
    parser.add_argument('--mc-samples', type=int, default=6)
    parser.add_argument('--gate-threshold', type=float, default=NOTEBOOK_GATE_THRESHOLD)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=4)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.threads < 1:
        raise ValueError('Threads must be positive.')
    torch.set_num_threads(args.threads)
    config = InferenceConfig(args.mc_samples, args.gate_threshold, args.seed)
    stem = args.input.name.removesuffix('.gz').removesuffix('.nii')
    def progress(done, total):
        if done == 1 or done % 10 == 0 or done == total:
            print(f'Processed canonical axial slice {done}/{total}', flush=True)
    result = run_inference(args.input, args.output_dir, args.model, stem,
                           args.pipeline, args.degradation, args.severity, config,
                           prefix=f'{stem}_', progress=progress)
    shutil.copyfile(args.output_dir / f'{stem}_segmentation.nii.gz', args.output_dir / f'{stem}_seg.nii.gz')
    print(f"Saved A/B/C/D masks and Pipeline {args.pipeline} selection to {args.output_dir}")
    print(f"Gate flagged {result['metrics']['flagged_slices']}/{result['metrics']['total_slices']} slices.")


if __name__ == '__main__':
    main()
