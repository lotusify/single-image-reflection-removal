"""
Relative Smoothness Layer Separation (Li & Brown, CVPR 2014).

Implements Half-Quadratic Splitting (HQS) in the 2D FFT domain to decompose an
observed image I = L1 + L2 into a sharp-edge transmission layer L1 (sparse
first-order gradients) and a smooth reflection layer L2 (small second-order
gradients), subject to 0 <= L1 <= I.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def psf2otf(psf: np.ndarray, out_shape: Tuple[int, int]) -> np.ndarray:
    """Convert a 2D spatial filter kernel (PSF) to an Optical Transfer Function (OTF)."""
    h, w = out_shape
    kh, kw = psf.shape
    padded = np.zeros((h, w), dtype=np.float64)
    padded[:kh, :kw] = psf
    # Circularly shift so the top-left element moves to (0, 0) consistently with MATLAB psf2otf
    shifted = np.roll(padded, shift=(-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.fft2(shifted)


def _grad_circular(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute forward circular differences matching fx=[1,-1], fy=[[1],[-1]] via roll."""
    # Note: psf2otf for [1, -1] with center at index (0, 1) or (0, 0):
    # Using roll by -1 matches OTF conjugate pair consistently:
    # fx = [[1, -1]], kh=1, kw=2 -> shift=(0, -1) -> pixel(0,0)=-1, pixel(0,w-1)=1
    # Equivalently gx[y, x] = img[y, (x+1)%w] - img[y, x] (up to sign).
    # Let's define exact forward difference consistent with OTF below:
    gx = np.roll(img, shift=-1, axis=1) - img
    gy = np.roll(img, shift=-1, axis=0) - img
    return gx, gy


def separate_relative_smoothness(
    img_rgb: np.ndarray,
    lam: float = 50.0,
    beta_init: float = 2.0,
    beta_rate: float = 2.0,
    beta_max: float = 1e5,
    lb: Optional[np.ndarray] = None,
    ub: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Separate image into transmission (T) and reflection (R) layers.

    Args:
        img_rgb: Input RGB image, float32/float64 in [0, 1] or uint8 in [0, 255], shape (H, W, 3).
        lam: Weight on second-order smoothness of the reflection layer (L2 = I - L1).
        beta_init: Initial HQS penalty parameter.
        beta_rate: Multiplicative factor per outer iteration.
        beta_max: Stopping threshold for beta.
        lb: Lower bound for L1 (defaults to 0).
        ub: Upper bound for L1 (defaults to I).

    Returns:
        (T_rgb, R_rgb, elapsed_sec) where T_rgb and R_rgb are float32 in [0, 1], shape (H, W, 3).
    """
    t0 = time.perf_counter()

    if img_rgb.dtype == np.uint8:
        I = img_rgb.astype(np.float64) / 255.0
    else:
        I = np.clip(img_rgb.astype(np.float64), 0.0, 1.0)

    if I.ndim == 2:
        I = np.repeat(I[:, :, None], 3, axis=2)

    h, w, c = I.shape
    low = np.zeros_like(I) if lb is None else lb.astype(np.float64)
    high = I if ub is None else ub.astype(np.float64)

    # First-order forward difference filters matched to _grad_circular:
    # (roll(x, -1) - x) corresponds to kernel [-1, 1] with origin at index 0.
    # Its OTF is exp(+2pi i k / N) - 1, and |OTF|^2 is identical regardless of sign.
    fx = np.array([[-1.0, 1.0]], dtype=np.float64)
    fy = np.array([[-1.0], [1.0]], dtype=np.float64)
    # Place origin at (0, 0) directly (without half-kernel roll) so fft2 matches roll(-1) - id:
    fx_pad = np.zeros((h, w), dtype=np.float64)
    fx_pad[0, 0] = -1.0
    fx_pad[0, w - 1] = 1.0
    # Wait: convolution with (fx_pad[0,0]=-1, fx_pad[0,w-1]=1) computes:
    # -I[y, x] + I[y, (x+1)%w] = roll(I, -1, axis=1) - I! Let's verify:
    # (f * I)[x] = sum_u f[u] I[(x - u) % w] = -1 * I[x] + 1 * I[(x - (w-1)) % w] = I[(x+1)%w] - I[x]. Exact!
    fy_pad = np.zeros((h, w), dtype=np.float64)
    fy_pad[0, 0] = -1.0
    fy_pad[h - 1, 0] = 1.0

    otf_fx = np.fft.fft2(fx_pad)
    otf_fy = np.fft.fft2(fy_pad)

    # Second-order smoothness filters (PSF -> OTF; only |OTF|^2 enters the equation)
    fxx = np.array([[1.0, -2.0, 1.0]], dtype=np.float64)
    fyy = np.array([[1.0], [-2.0], [1.0]], dtype=np.float64)
    fxy = np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.float64)

    otf_fxx = psf2otf(fxx, (h, w))
    otf_fyy = psf2otf(fyy, (h, w))
    otf_fxy = psf2otf(fxy, (h, w))

    denormin1 = np.abs(otf_fx) ** 2 + np.abs(otf_fy) ** 2
    denormin2 = np.abs(otf_fxx) ** 2 + np.abs(otf_fyy) ** 2 + 2.0 * (np.abs(otf_fxy) ** 2)

    fft_I = np.fft.fft2(I, axes=(0, 1))
    # Expand denormin arrays for broadcasting across channels
    den1_3 = denormin1[:, :, None]
    den2_3 = denormin2[:, :, None]
    normin2 = lam * den2_3 * fft_I

    conj_fx = np.conj(otf_fx)[:, :, None]
    conj_fy = np.conj(otf_fy)[:, :, None]

    L1 = I.copy()
    w_box = L1.copy()
    gamma = 2.0
    beta = float(beta_init)

    while beta < beta_max:
        gx, gy = _grad_circular(L1)
        # Joint RGB gradient magnitude thresholding (long-tail sparse prior)
        grad_sq = np.sum(gx * gx + gy * gy, axis=2, keepdims=True)
        mask_zero = grad_sq < (1.0 / beta)

        hx = gx.copy()
        hy = gy.copy()
        hx[mask_zero.repeat(c, axis=2)] = 0.0
        hy[mask_zero.repeat(c, axis=2)] = 0.0

        normin1 = conj_fx * np.fft.fft2(hx, axes=(0, 1)) + conj_fy * np.fft.fft2(hy, axes=(0, 1))
        fft_w = np.fft.fft2(w_box, axes=(0, 1))
        denormin = lam * den2_3 + beta * den1_3 + gamma

        fft_L1 = (normin2 + beta * normin1 + gamma * fft_w) / denormin
        L1 = np.real(np.fft.ifft2(fft_L1, axes=(0, 1)))
        w_box = np.clip(L1, low, high)
        L1 = w_box

        beta *= beta_rate

    T = np.clip(L1, 0.0, 1.0).astype(np.float32)
    R = np.clip(I - L1, 0.0, 1.0).astype(np.float32)
    elapsed = time.perf_counter() - t0
    return T, R, elapsed


def match_luminance_to_input(T_rgb: np.ndarray, I_rgb: np.ndarray, blend: float = 0.7) -> np.ndarray:
    """
    Optional post-processing to mitigate global darkening/contrast drop common in
    Relative Smoothness by matching mean luminance partially back toward I.
    """
    t_mean = np.mean(T_rgb, axis=(0, 1), keepdims=True) + 1e-6
    i_mean = np.mean(I_rgb, axis=(0, 1), keepdims=True)
    scale = (1.0 - blend) + blend * (i_mean / t_mean)
    return np.clip(T_rgb * scale, 0.0, 1.0).astype(np.float32)


def _worker_rs_single(task: Tuple[str, str, str, float, float, float]) -> Tuple[str, float]:
    inp_path, out_t_path, out_r_path, lam, beta_init, beta_rate = task
    bgr = cv2.imread(inp_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {inp_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    T, R, elapsed = separate_relative_smoothness(
        rgb, lam=lam, beta_init=beta_init, beta_rate=beta_rate
    )
    Path(out_t_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_r_path).parent.mkdir(parents=True, exist_ok=True)
    t_u8 = np.round(np.clip(T, 0.0, 1.0) * 255.0).astype(np.uint8)
    r_u8 = np.round(np.clip(R, 0.0, 1.0) * 255.0).astype(np.uint8)
    cv2.imwrite(out_t_path, cv2.cvtColor(t_u8, cv2.COLOR_RGB2BGR))
    cv2.imwrite(out_r_path, cv2.cvtColor(r_u8, cv2.COLOR_RGB2BGR))
    return Path(inp_path).name, elapsed


def run_rs_batch_parallel(
    tasks: Sequence[Tuple[str, str, str]],
    lam: float = 50.0,
    beta_init: float = 2.0,
    beta_rate: float = 2.0,
    max_workers: Optional[int] = None,
) -> Dict[str, float]:
    """Run Relative Smoothness across multiple CPU workers; returns {filename: elapsed_sec}."""
    workers = max_workers or max(1, min(os.cpu_count() or 4, 12))
    full_tasks = [(a, b, c, lam, beta_init, beta_rate) for (a, b, c) in tasks]
    timings: Dict[str, float] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fname, elapsed in ex.map(_worker_rs_single, full_tasks, chunksize=4):
            timings[fname] = elapsed
    return timings
