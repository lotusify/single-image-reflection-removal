"""
Run all SIRR methods on user-supplied custom glass-reflection photos in data/custom/.
Saves T, R, Guided Mask M, and a side-by-side comparison image into outputs/custom/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.metrics import to_uint8_rgb
from src.methods.adaptive_pipeline import AdaptiveConfig, run_adaptive_pipeline
from src.methods.relative_smoothness import separate_relative_smoothness
from src.methods.xreflection_wrapper import XReflectionModelWrapper


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_rgb01(path: Path, max_side: int = 0) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if max_side > 0 and max(rgb.shape[:2]) > max_side:
        h, w = rgb.shape[:2]
        sc = max_side / float(max(h, w))
        rgb = cv2.resize(rgb, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
    return rgb


def save_rgb01(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(to_uint8_rgb(img), cv2.COLOR_RGB2BGR))


def build_strip(panels: List[tuple[str, np.ndarray]]) -> np.ndarray:
    """Create labeled horizontal comparison strip for quick visual inspection."""
    target_h = 360
    rendered = []
    for label, img in panels:
        u8 = to_uint8_rgb(img)
        h, w = u8.shape[:2]
        nw = max(1, int(round(w * target_h / float(h))))
        resized = cv2.resize(u8, (nw, target_h), interpolation=cv2.INTER_AREA)
        header = np.full((34, nw, 3), 24, dtype=np.uint8)
        cv2.putText(header, label, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        rendered.append(np.vstack([header, resized]))
    sep = np.full((target_h + 34, 6, 3), 230, dtype=np.uint8)
    out_parts = []
    for i, p in enumerate(rendered):
        if i > 0:
            out_parts.append(sep)
        out_parts.append(p)
    return np.hstack(out_parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SIRR methods on custom photos in data/custom/.")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "custom")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "custom")
    parser.add_argument("--backbone", type=str, default="dsit", choices=["dsrnet", "dsit", "rdnet"])
    parser.add_argument("--max-side", type=int, default=1600, help="Optional max side for fast RS/visual strip; 0 keeps original.")
    parser.add_argument("--dry-run", action="store_true", help="List detected images without running inference.")
    args = parser.parse_args()

    args.input_dir.mkdir(parents=True, exist_ok=True)
    files = sorted([f for f in args.input_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS])
    print(f"[INFO] Found {len(files)} custom image(s) in {args.input_dir}")
    for f in files:
        print(f"  - {f.name}")

    if args.dry_run or not files:
        if not files:
            print("[INFO] Drop 5-10 personal glass-reflection photos into data/custom/ and re-run this script.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wrappers = {
        m: XReflectionModelWrapper(m, device=device)
        for m in ["dsrnet", "dsit", "rdnet"]
    }
    cfg = AdaptiveConfig(tile_size=640, overlap=64, tta_mode="hflip", use_guided_mask=True, tau_low=0.01, tau_high=0.06)

    for f in files:
        stem = f.stem
        I = load_rgb01(f, max_side=args.max_side)
        print(f"\n[RUN] {f.name} ({I.shape[1]}x{I.shape[0]})")

        T_rs, R_rs, t_rs = separate_relative_smoothness(I)
        save_rgb01(args.output_dir / "relative_smoothness" / "T" / f"{stem}.png", T_rs)
        save_rgb01(args.output_dir / "relative_smoothness" / "R" / f"{stem}.png", R_rs)
        print(f"  Relative Smoothness: {t_rs:.2f}s")

        panels = [("Input", I), ("RelSmooth", T_rs)]
        for mkey, w in wrappers.items():
            if max(I.shape[:2]) <= 800:
                T_m, R_m = w.infer(I)
            else:
                res_tmp = run_adaptive_pipeline(
                    I, w.infer, AdaptiveConfig(tile_size=640, overlap=64, tta_mode="none", use_guided_mask=False)
                )
                T_m, R_m = res_tmp["T_final"], res_tmp["R"]
            save_rgb01(args.output_dir / mkey / "T" / f"{stem}.png", T_m)
            save_rgb01(args.output_dir / mkey / "R" / f"{stem}.png", R_m)
            panels.append((w.display_name, T_m))

        res_ours = run_adaptive_pipeline(I, wrappers[args.backbone].infer, cfg=cfg)
        save_rgb01(args.output_dir / "adaptive_ours" / "T" / f"{stem}.png", res_ours["T_final"])
        save_rgb01(args.output_dir / "adaptive_ours" / "R" / f"{stem}.png", res_ours["R"])
        save_rgb01(
            args.output_dir / "adaptive_ours" / "mask_M" / f"{stem}.png",
            np.repeat(res_ours["mask_M"][:, :, None], 3, axis=2),
        )
        panels.append(("Adaptive (Ours)", res_ours["T_final"]))

        strip = build_strip(panels)
        save_rgb01(args.output_dir / "comparisons" / f"compare_{stem}.png", strip)
        print(f"  Saved outputs & comparison strip to {args.output_dir / 'comparisons' / f'compare_{stem}.png'}")


if __name__ == "__main__":
    main()
