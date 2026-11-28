"""Small deterministic weights for fast integration tests, never used by the app."""
import torch
from src.models import MCResidualRestorer25D, SegUNet25D
from src.inference import ORGANS


def make_bundle():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        return {
            'seg_clean': SegUNet25D(base_c=2).state_dict(),
            'seg_aug': SegUNet25D(base_c=2).state_dict(),
            'restorer': MCResidualRestorer25D(base_c=2).state_dict(),
            'organs': list(ORGANS), 'img_size': 16,
        }
