"""
Smoke test for Step 3 verification gate:
- Verifies Relative Smoothness, DSRNet, DSIT, RDNet, and Adaptive Pipeline
- Runs on 5 SIR2-Wild images + 3 Real20 images (real20_420 & full-res real20 sample)
- Checks PSNR, SSIM, LPIPS, output validity (T and R), and Peak VRAM on RTX 5060 Ti
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.metrics import LPIPSCalculator, calculate_psnr_xreflection, calculate_ssim_xreflection
from src.methods.adaptive_pipeline import AdaptiveConfig, run_adaptive_pipeline
from src.methods.relative_smoothness import separate_relative_smoothness
from src.methods.xreflection_wrapper import XReflectionModelWrapper


def load_rgb01(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def collect_samples(ds_dir: Path, n: int) -> List[tuple[Path, Path]]:
    blended = ds_dir / "blended"
    gt = ds_dir / "transmission_layer"
    files = sorted([f for f in blended.iterdir() if f.is_file()])[:n]
    return [(f, gt / f.name) for f in files]


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    lpips_calc = LPIPSCalculator(device=device)

    samples = []
    for f, g in collect_samples(ROOT / "data" / "sirs" / "test" / "SIR2" / "WildSceneDataset", 5):
        samples.append(("SIR2-Wild", f, g))
    for f, g in collect_samples(ROOT / "data" / "sirs" / "test" / "real20_420", 3):
        samples.append(("Real20-420", f, g))
    # Also test 1 full-resolution Real20 image via Adaptive Pipeline tiling
    full_real20 = collect_samples(ROOT / "data" / "sirs" / "test" / "real20", 1)
    for f, g in full_real20:
        samples.append(("Real20-FullRes", f, g))

    print(f"[INFO] Loaded {len(samples)} smoke test samples.")

    # 1. Relative Smoothness check (on SIR2-Wild + Real20-420)
    print("\n=== [1] Relative Smoothness (CPU) ===")
    rs_psnrs, rs_ssims = [], []
    for ds_name, inp_p, gt_p in samples:
        if ds_name == "Real20-FullRes":
            continue
        I = load_rgb01(inp_p)
        GT = load_rgb01(gt_p)
        T, R, sec = separate_relative_smoothness(I)
        p = calculate_psnr_xreflection(T, GT)
        s = calculate_ssim_xreflection(T, GT)
        rs_psnrs.append(p)
        rs_ssims.append(s)
        print(
            f"  {ds_name:11s} | {inp_p.name:18s} | {I.shape[1]}x{I.shape[0]} | "
            f"PSNR={p:5.2f} SSIM={s:.4f} | mean(I)={I.mean():.3f} mean(T)={T.mean():.3f} mean(R)={R.mean():.3f} | {sec:.3f}s"
        )
    print(f"  -> Avg RS: PSNR={np.mean(rs_psnrs):.2f} dB, SSIM={np.mean(rs_ssims):.4f}")

    # 2. DL Models + Adaptive Pipeline
    wrappers: Dict[str, XReflectionModelWrapper] = {}
    for mkey in ["dsrnet", "dsit", "rdnet"]:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        w = XReflectionModelWrapper(mkey, device=device)
        wrappers[mkey] = w
        print(f"\n=== [{w.display_name}] (load={w.load_time_sec:.2f}s) ===")
        psnrs, ssims, lpipss = [], [], []
        for ds_name, inp_p, gt_p in samples:
            if ds_name == "Real20-FullRes":
                continue
            I = load_rgb01(inp_p)
            GT = load_rgb01(gt_p)
            T, R = w.infer(I)
            p = calculate_psnr_xreflection(T, GT)
            s = calculate_ssim_xreflection(T, GT)
            lp = lpips_calc.compute(T, GT)
            psnrs.append(p)
            ssims.append(s)
            lpipss.append(lp)
            print(
                f"  {ds_name:11s} | {inp_p.name:18s} | {I.shape[1]}x{I.shape[0]} | "
                f"PSNR={p:5.2f} SSIM={s:.4f} LPIPS={lp:.4f} | mean(T)={T.mean():.3f} mean(R)={R.mean():.3f}"
            )
        peak_mb = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
        print(f"  -> Avg {w.display_name}: PSNR={np.mean(psnrs):.2f} dB, SSIM={np.mean(ssims):.4f}, LPIPS={np.mean(lpipss):.4f} | Peak VRAM={peak_mb:.1f} MB")

    # 3. Adaptive Pipeline check including Real20-FullRes!
    best_key = "dsit"
    print(f"\n=== [Adaptive Pipeline on {wrappers[best_key].display_name}] ===")
    cfg = AdaptiveConfig(tile_size=512, overlap=64, tta_mode="hflip", use_guided_mask=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for ds_name, inp_p, gt_p in samples:
        I = load_rgb01(inp_p)
        GT = load_rgb01(gt_p)
        res = run_adaptive_pipeline(I, wrappers[best_key].infer, cfg=cfg)
        T = res["T_final"]
        mask_M = res["mask_M"]
        p = calculate_psnr_xreflection(T, GT)
        s = calculate_ssim_xreflection(T, GT)
        lp = lpips_calc.compute(T, GT)
        print(
            f"  {ds_name:14s} | {inp_p.name:18s} | {I.shape[1]}x{I.shape[0]} | "
            f"PSNR={p:5.2f} SSIM={s:.4f} LPIPS={lp:.4f} | mask_mean={mask_M.mean():.3f} | {res['timings']['total_sec']:.3f}s"
        )
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
    print(f"  -> Adaptive Peak VRAM (incl. full-res tiling): {peak_mb:.1f} MB")


if __name__ == "__main__":
    main()
