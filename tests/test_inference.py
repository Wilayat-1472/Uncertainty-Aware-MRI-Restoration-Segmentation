"""Compare the port against executable definitions from the authoritative notebook."""
import ast
import json
from pathlib import Path
import unittest

import cv2
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_fixture import make_bundle
from src.inference import (InferenceConfig, NOTEBOOK_GATE_THRESHOLD, UARSegPipeline,
                           apply_mri_degradation)
from src.models import SegUNet25D, MCResidualRestorer25D

ROOT = Path(__file__).resolve().parents[1]


class NotebookParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cells = json.loads((ROOT / 'notebooks/Uncertainty_Aware_MRI_Restoration_for_Robust_Anatomical_Segmentation.ipynb').read_text())['cells']
        cls.namespace = {'np': np, 'cv2': cv2, 'torch': torch, 'nn': nn, 'F': F}
        for i in [5, 8, 11]:
            tree = ast.parse(''.join(cls.cells[i]['source']))
            definitions = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
            exec(compile(ast.Module(body=definitions, type_ignores=[]), f'notebook-cell-{i}', 'exec'), cls.namespace)

    def test_architecture_forward_parity(self):
        x = torch.rand(1, 3, 16, 16)
        for architecture in [SegUNet25D, MCResidualRestorer25D]:
            model = architecture(base_c=2).eval()
            reference = self.namespace[architecture.__name__](base_c=2).eval()
            reference.load_state_dict(model.state_dict(), strict=True)
            with torch.inference_mode():
                torch.testing.assert_close(model(x), reference(x), rtol=0, atol=0)

    def test_all_degradations_match_notebook(self):
        stack = np.linspace(0, 1, 3 * 16 * 16).reshape(3, 16, 16).astype(np.float32)
        for kind in ['rician', 'lowres', 'bias', 'composite']:
            for severity in [1, 2, 3]:
                expected = self.namespace['apply_mri_degradation'](stack, kind, severity, seed=23)
                actual = apply_mri_degradation(stack, kind, severity, seed=23)
                np.testing.assert_array_equal(actual, expected)

    def test_final_v2_mc_probability_entropy_variance_and_gate(self):
        pipeline = UARSegPipeline(make_bundle())
        stack = np.random.default_rng(11).random((3, 16, 16), dtype=np.float32)
        env = dict(self.namespace, seg_clean=pipeline.seg_clean, seg_aug=pipeline.seg_aug,
                   restorer=pipeline.restorer, deg_t=torch.from_numpy(stack).unsqueeze(0))
        helper = next(n for n in ast.parse(''.join(self.cells[11]['source'])).body
                      if isinstance(n, ast.FunctionDef) and n.name == 'enable_mc_dropout')
        exec(compile(ast.Module(body=[helper], type_ignores=[]), 'notebook-cell-11', 'exec'), env)
        # Execute the original cell 15 torch.no_grad block, not a rewritten reference.
        tree = ast.parse(''.join(self.cells[15]['source']))
        block = next(n for n in ast.walk(tree) if isinstance(n, ast.With))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            exec(compile(ast.Module(body=[block], type_ignores=[]), 'notebook-cell-15', 'exec'), env)
            torch.manual_seed(19)
            actual = pipeline.predict_stack(stack)
        for key, reference in [('segmentation_a', env['pred_a']), ('segmentation_b', env['pred_b']), ('segmentation_c', env['pred_c'])]:
            np.testing.assert_array_equal(actual[key], reference)
        np.testing.assert_allclose(actual['segmentation_uncertainty'], env['pred_entropy'], rtol=0, atol=0)
        np.testing.assert_allclose(actual['epistemic_variance'], env['epistemic_var'], rtol=0, atol=0)
        self.assertEqual(actual['task_uncertainty'], env['task_unc'])
        expected = actual['segmentation_b'] if env['task_unc'] >= NOTEBOOK_GATE_THRESHOLD else actual['segmentation_c']
        np.testing.assert_array_equal(actual['segmentation_d'], expected)
        self.assertTrue(all(not m.training for m in pipeline.restorer.modules() if isinstance(m, nn.BatchNorm2d)))
        self.assertGreater(float(actual['restoration_uncertainty'].max()), 0)

    def test_gate_routes_b_and_c_and_missing_bundle_fails(self):
        stack = np.ones((3, 16, 16), dtype=np.float32) * .5
        for threshold, key in [(0, 'segmentation_b'), (100, 'segmentation_c')]:
            model = UARSegPipeline(make_bundle(), InferenceConfig(gate_threshold=threshold))
            result = model.predict_stack(stack)
            np.testing.assert_array_equal(result['segmentation_d'], result[key])
        with self.assertRaises(FileNotFoundError):
            UARSegPipeline.from_bundle(ROOT / 'models/nonexistent.joblib')

    def test_threshold_recomputed_from_saved_final_results(self):
        data = pd.read_csv(ROOT / 'results/uar_seg_v2_results.csv')
        self.assertEqual(float(data.loc[data.deg_type != 'clean', 'task_uncertainty'].quantile(.75)), NOTEBOOK_GATE_THRESHOLD)

    def test_native_geometry_inverse_orientation_and_repeatability(self):
        # Permuted and flipped voxel axes test an actual orientation round trip.
        affine = np.array([[0, -2, 0, 20], [1.5, 0, 0, -10], [0, 0, -3, 12], [0, 0, 0, 1]])
        data = np.arange(4 * 5 * 3, dtype=np.float32).reshape(4, 5, 3)
        image = nib.Nifti1Image(data, affine)
        canonical = nib.as_closest_canonical(image)
        model = UARSegPipeline(make_bundle(), InferenceConfig(mc_samples=2))
        native = model.predict_nifti(image)
        reference = model.predict_nifti(canonical)
        repeated = model.predict_nifti(image)
        forward = nib.orientations.ornt_transform(nib.orientations.io_orientation(image.affine), nib.orientations.io_orientation(canonical.affine))
        for key in native['volumes']:
            self.assertEqual(native['volumes'][key].shape, image.shape)
            np.testing.assert_array_equal(nib.orientations.apply_orientation(native['volumes'][key], forward), reference['volumes'][key])
            np.testing.assert_array_equal(native['volumes'][key], repeated['volumes'][key])
        np.testing.assert_allclose(native['normalization'], np.percentile(data, [.5, 99.5]))


if __name__ == '__main__':
    unittest.main()
