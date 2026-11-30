"""
Evaluation metrics aligned with XReflection (`calculate_psnr`, `calculate_ssim`)
plus LPIPS perceptual metric and standardized timing utilities.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import lpips
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim


def to_uint8_rgb(img: np.ndarray) -> np.ndarray:
    """Convert float [0, 1] or uint8 RGB image to contiguous uint8 [0, 255]."""
    if img.dtype == np.uint8:
        return img
    return np.round(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


def calculate_psnr_xreflection(pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> float:
    """Match XReflection `calculate_psnr` (RGB uint8 [0, 255], data_range=255)."""
    pred_u8 = to_uint8_rgb(pred_rgb)
    gt_u8 = to_uint8_rgb(gt_rgb)
    if pred_u8.shape != gt_u8.shape:
        raise ValueError(f"Shape mismatch: pred={pred_u8.shape}, gt={gt_u8.shape}")
    return float(compare_psnr(gt_u8, pred_u8, data_range=255))


def calculate_ssim_xreflection(pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> float:
    """
    Match XReflection `calculate_ssim` (`Bandwise(partial(compare_ssim, data_range=255))`
    called as `cal_bwssim(img2, img)` with uint8 [0, 255] RGB images).
    """
    pred_u8 = to_uint8_rgb(pred_rgb)
    gt_u8 = to_uint8_rgb(gt_rgb)
    if pred_u8.shape != gt_u8.shape:
        raise ValueError(f"Shape mismatch: pred={pred_u8.shape}, gt={gt_u8.shape}")
    scores = [
        compare_ssim(gt_u8[:, :, c], pred_u8[:, :, c], data_range=255)
        for c in range(gt_u8.shape[2])
    ]
    return float(np.mean(scores))


class LPIPSCalculator:
    """Lazy-initialized AlexNet LPIPS calculator on GPU/CPU."""

    def __init__(self, device: Optional[torch.device] = None, net: str = "alex") -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = lpips.LPIPS(net=net, verbose=False).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.inference_mode()
    def compute(self, pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> float:
        pred_u8 = to_uint8_rgb(pred_rgb)
        gt_u8 = to_uint8_rgb(gt_rgb)
        if pred_u8.shape != gt_u8.shape:
            raise ValueError(f"Shape mismatch: pred={pred_u8.shape}, gt={gt_u8.shape}")

        # Convert [0, 255] HWC RGB -> [-1, 1] NCHW tensor
        t_pred = (
            torch.from_numpy(pred_u8).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32)
            / 127.5
            - 1.0
        )
        t_gt = (
            torch.from_numpy(gt_u8).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32)
            / 127.5
            - 1.0
        )
        val = self.model(t_pred, t_gt)
        return float(val.item())


def compute_all_metrics(
    pred_rgb: np.ndarray,
    gt_rgb: np.ndarray,
    lpips_calc: Optional[LPIPSCalculator] = None,
) -> Dict[str, float]:
    """Compute PSNR, SSIM (exact XReflection style) and optionally LPIPS."""
    out = {
        "psnr": calculate_psnr_xreflection(pred_rgb, gt_rgb),
        "ssim": calculate_ssim_xreflection(pred_rgb, gt_rgb),
    }
    if lpips_calc is not None:
        out["lpips"] = lpips_calc.compute(pred_rgb, gt_rgb)
    return out
