"""
Training-Free Adaptive Image Processing Pipeline for Single Image Reflection Removal.

Combines three image-processing & inference components on top of any DL SIRR backbone:
1. Overlapping Tile Inference with 2D Hann Window Blending (handles arbitrary high-res
   inputs without resize distortion, seam artifacts, or GPU OOM).
2. Test-Time Augmentation (TTA: hflip / dihedral4).
3. Edge-Preserving Guided-Filter Soft Mask Blending (He et al. 2010/2013) to preserve
   original crisp background pixels in reflection-free regions while applying removal
   smoothly in reflected areas.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np


InferFn = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]


def guided_filter_gray(
    guide: np.ndarray,
    src: np.ndarray,
    radius: int = 16,
    eps: float = 1e-3,
) -> np.ndarray:
    """
    Fast O(N) Guided Filter (He et al., ECCV 2010 / TPAMI 2013) using pure cv2.boxFilter.

    Args:
        guide: 2D grayscale guidance image in [0, 1], float32/float64, shape (H, W).
        src: 2D filtering input image in [0, 1], float32/float64, shape (H, W).
        radius: Window radius r (kernel size = 2*r + 1).
        eps: Regularization epsilon controlling edge preservation.

    Returns:
        Filtered 2D float32 array in [0, 1] (clipped), shape (H, W).
    """
    I = guide.astype(np.float64)
    p = src.astype(np.float64)
    ksize = (2 * radius + 1, 2 * radius + 1)

    mean_I = cv2.boxFilter(I, ddepth=-1, ksize=ksize, borderType=cv2.BORDER_REFLECT)
    mean_p = cv2.boxFilter(p, ddepth=-1, ksize=ksize, borderType=cv2.BORDER_REFLECT)
    corr_I = cv2.boxFilter(I * I, ddepth=-1, ksize=ksize, borderType=cv2.BORDER_REFLECT)
    corr_Ip = cv2.boxFilter(I * p, ddepth=-1, ksize=ksize, borderType=cv2.BORDER_REFLECT)

    var_I = corr_I - mean_I * mean_I
    cov_Ip = corr_Ip - mean_I * mean_p

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, ddepth=-1, ksize=ksize, borderType=cv2.BORDER_REFLECT)
    mean_b = cv2.boxFilter(b, ddepth=-1, ksize=ksize, borderType=cv2.BORDER_REFLECT)

    q = mean_a * I + mean_b
    return np.clip(q, 0.0, 1.0).astype(np.float32)


def make_2d_hann_window(h: int, w: int, overlap: int, floor: float = 1e-3) -> np.ndarray:
    """Create a smooth 2D separable cosine/Hann taper window for tile blending."""
    def _1d(length: int, ov: int) -> np.ndarray:
        win = np.ones(length, dtype=np.float32)
        if ov <= 0 or length <= 2:
            return win
        ramp = min(ov, length // 2)
        if ramp > 0:
            x = np.linspace(0.0, np.pi, ramp, endpoint=False, dtype=np.float32)
            taper = 0.5 * (1.0 - np.cos(x))
            taper = np.maximum(taper, floor)
            win[:ramp] = taper
            win[-ramp:] = taper[::-1]
        return win

    wy = _1d(h, overlap)
    wx = _1d(w, overlap)
    return (wy[:, None] * wx[None, :]).astype(np.float32)


def _compute_tile_starts(length: int, tile_size: int, overlap: int) -> list[int]:
    if length <= tile_size:
        return [0]
    stride = max(1, tile_size - overlap)
    starts = list(range(0, max(1, length - tile_size + 1), stride))
    last = length - tile_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def infer_tiled_hann(
    img_rgb: np.ndarray,
    infer_fn: InferFn,
    tile_size: int = 512,
    overlap: int = 64,
    force_tiling: bool = False,
    use_hann: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run inference on an RGB float32 [0,1] image with overlapping tiles and 2D Hann blending.
    If image fits within tile_size and force_tiling is False, runs single-pass inference.
    """
    h, w, _ = img_rgb.shape
    if not force_tiling and max(h, w) <= tile_size:
        return infer_fn(img_rgb)

    th = min(tile_size, h)
    tw = min(tile_size, w)
    ys = _compute_tile_starts(h, th, overlap)
    xs = _compute_tile_starts(w, tw, overlap)

    acc_t = np.zeros((h, w, 3), dtype=np.float64)
    acc_r = np.zeros((h, w, 3), dtype=np.float64)
    acc_w = np.zeros((h, w, 1), dtype=np.float64)

    win = make_2d_hann_window(th, tw, overlap)[:, :, None] if use_hann else np.ones((th, tw, 1), dtype=np.float32)

    for y in ys:
        for x in xs:
            tile = img_rgb[y : y + th, x : x + tw]
            t_tile, r_tile = infer_fn(tile)
            acc_t[y : y + th, x : x + tw] += t_tile.astype(np.float64) * win
            acc_r[y : y + th, x : x + tw] += r_tile.astype(np.float64) * win
            acc_w[y : y + th, x : x + tw] += win

    T = np.clip(acc_t / np.maximum(acc_w, 1e-8), 0.0, 1.0).astype(np.float32)
    R = np.clip(acc_r / np.maximum(acc_w, 1e-8), 0.0, 1.0).astype(np.float32)
    return T, R


def infer_with_tta(
    img_rgb: np.ndarray,
    single_infer_fn: InferFn,
    tta_mode: str = "hflip",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply Test-Time Augmentation (`none`, `hflip`, or `dihedral4`).
    """
    if tta_mode == "none":
        return single_infer_fn(img_rgb)

    transforms = [("id", lambda a: a, lambda a: a)]
    if tta_mode in ("hflip", "dihedral4"):
        transforms.append(("hflip", lambda a: np.ascontiguousarray(a[:, ::-1]), lambda a: np.ascontiguousarray(a[:, ::-1])))
    if tta_mode == "dihedral4":
        transforms.append(("vflip", lambda a: np.ascontiguousarray(a[::-1, :]), lambda a: np.ascontiguousarray(a[::-1, :])))
        transforms.append(("hvflip", lambda a: np.ascontiguousarray(a[::-1, ::-1]), lambda a: np.ascontiguousarray(a[::-1, ::-1])))

    if tta_mode not in ("none", "hflip", "dihedral4"):
        raise ValueError(f"Unsupported tta_mode: {tta_mode}")

    acc_t = np.zeros_like(img_rgb, dtype=np.float64)
    acc_r = np.zeros_like(img_rgb, dtype=np.float64)
    for _, fwd, inv in transforms:
        t_out, r_out = single_infer_fn(fwd(img_rgb))
        acc_t += inv(t_out).astype(np.float64)
        acc_r += inv(r_out).astype(np.float64)

    n = float(len(transforms))
    T = np.clip(acc_t / n, 0.0, 1.0).astype(np.float32)
    R = np.clip(acc_r / n, 0.0, 1.0).astype(np.float32)
    return T, R


def compute_guided_soft_mask(
    img_rgb: np.ndarray,
    t_hat: np.ndarray,
    r_hat: np.ndarray,
    radius: int = 16,
    eps: float = 1e-3,
    tau_low: float = 0.02,
    tau_high: float = 0.10,
    r_weight: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute reflection strength map S_raw, edge-aware S_guided, and soft alpha mask M in [0, 1].
    """
    diff_map = np.max(np.abs(img_rgb - t_hat), axis=2)
    refl_map = np.max(np.abs(r_hat), axis=2)
    S_raw = np.clip(r_weight * refl_map + (1.0 - r_weight) * diff_map, 0.0, 1.0).astype(np.float32)

    guide_gray = cv2.cvtColor(np.clip(img_rgb, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2GRAY)
    S_guided = guided_filter_gray(guide_gray, S_raw, radius=radius, eps=eps)

    denom = max(1e-6, tau_high - tau_low)
    mask_M = np.clip((S_guided - tau_low) / denom, 0.0, 1.0).astype(np.float32)
    return S_raw, S_guided, mask_M


@dataclass
class AdaptiveConfig:
    tile_size: int = 512
    overlap: int = 64
    force_tiling: bool = False
    use_hann: bool = True
    tta_mode: str = "hflip"  # 'none' | 'hflip' | 'dihedral4'
    passes: int = 1  # 1..3 iterative refinement passes
    use_guided_mask: bool = True
    guided_radius: int = 16
    guided_eps: float = 1e-3
    tau_low: float = 0.02
    tau_high: float = 0.10
    r_weight: float = 0.5


def run_adaptive_pipeline(
    img_rgb: np.ndarray,
    base_infer_fn: InferFn,
    cfg: Optional[AdaptiveConfig] = None,
) -> Dict[str, object]:
    """
    Execute full Adaptive SIRR Pipeline on an RGB float32 [0, 1] image.

    Returns a dictionary with:
        T_final, T_raw, R, S_raw, S_guided, mask_M, timings (dict)
    """
    cfg = cfg or AdaptiveConfig()
    if img_rgb.dtype == np.uint8:
        I = img_rgb.astype(np.float32) / 255.0
    else:
        I = np.clip(img_rgb.astype(np.float32), 0.0, 1.0)

    t0 = time.perf_counter()

    def _tile_fn(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return infer_tiled_hann(
            x,
            base_infer_fn,
            tile_size=cfg.tile_size,
            overlap=cfg.overlap,
            force_tiling=cfg.force_tiling,
            use_hann=cfg.use_hann,
        )

    n_passes = max(1, min(3, int(cfg.passes)))
    cur = I
    cur_r = np.zeros_like(I)
    for _ in range(n_passes):
        cur_t, cur_r = infer_with_tta(cur, _tile_fn, tta_mode=cfg.tta_mode)
        cur = cur_t

    T_raw = cur
    R_hat = np.clip(I - T_raw, 0.0, 1.0).astype(np.float32) if n_passes > 1 else cur_r
    t_infer = time.perf_counter() - t0

    t1 = time.perf_counter()
    S_raw, S_guided, mask_M = compute_guided_soft_mask(
        I,
        T_raw,
        R_hat,
        radius=cfg.guided_radius,
        eps=cfg.guided_eps,
        tau_low=cfg.tau_low,
        tau_high=cfg.tau_high,
        r_weight=cfg.r_weight,
    )
    if cfg.use_guided_mask:
        M3 = mask_M[:, :, None]
        T_final = np.clip(M3 * T_raw + (1.0 - M3) * I, 0.0, 1.0).astype(np.float32)
    else:
        T_final = T_raw
    t_post = time.perf_counter() - t1

    return {
        "T_final": T_final,
        "T_raw": T_raw,
        "R": R_hat,
        "S_raw": S_raw,
        "S_guided": S_guided,
        "mask_M": mask_M,
        "timings": {
            "infer_sec": t_infer,
            "post_sec": t_post,
            "total_sec": t_infer + t_post,
        },
    }
