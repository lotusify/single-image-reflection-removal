"""
Generate all 7 publication-quality report figures in `figures/` using saved
benchmark CSV/JSON results and output images (no GPU re-inference needed).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.visualize import (
    make_comparison_grid,
    make_decomposition_and_mask_grid,
    make_failure_cases_zoom_grid,
    plot_ablation_study,
    plot_benchmark_psnr_ssim,
    plot_lpips_and_speed,
    plot_rs_lambda_study,
)


DATASET_DIRS = {
    "Real20": ROOT / "data" / "sirs" / "test" / "real20_420",
    "SIR2-Objects": ROOT / "data" / "sirs" / "test" / "SIR2" / "SolidObjectDataset",
    "SIR2-PostCard": ROOT / "data" / "sirs" / "test" / "SIR2" / "PostcardDataset",
    "SIR2-Wild": ROOT / "data" / "sirs" / "test" / "SIR2" / "WildSceneDataset",
    "Nature": ROOT / "data" / "sirs" / "test" / "Nature",
}

OUT_ROOT = ROOT / "outputs"
FIG_ROOT = ROOT / "figures"


def load_rgb01(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def find_peak_error_roi(
    pred: np.ndarray,
    gt: np.ndarray,
    frac: float = 0.34,
) -> Tuple[int, int, int, int]:
    """Locate bounding box (x1, y1, x2, y2) covering highest spatial L1 error window."""
    h, w, _ = gt.shape
    bw = max(64, int(round(w * frac)))
    bh = max(64, int(round(h * frac)))
    err = np.mean(np.abs(pred.astype(np.float32) - gt.astype(np.float32)), axis=2)
    # Sum error over sliding box using integral/boxFilter
    avg_err = cv2.boxFilter(err, ddepth=-1, ksize=(bw, bh), borderType=cv2.BORDER_REFLECT)
    cy, cx = np.unravel_index(np.argmax(avg_err), avg_err.shape)
    x1 = max(0, min(w - bw, int(cx - bw // 2)))
    y1 = max(0, min(h - bh, int(cy - bh // 2)))
    return x1, y1, x1 + bw, y1 + bh


def pick_showcase_samples(per_img: pd.DataFrame) -> List[Tuple[str, str]]:
    """Select 4 representative strong samples across SIR2-Wild, SIR2-PostCard, Real20, Nature."""
    piv = per_img.pivot(index=["dataset", "filename"], columns="method", values="psnr").reset_index()
    selected = []
    for ds in ["SIR2-Wild", "SIR2-PostCard", "Real20", "Nature"]:
        sub = piv[piv["dataset"] == ds].copy()
        sub["gain_over_rs"] = sub["Adaptive Pipeline (Ours)"] - sub["Relative Smoothness"]
        sub["score"] = sub["Adaptive Pipeline (Ours)"] + 0.4 * sub["gain_over_rs"]
        best = sub.sort_values("score", ascending=False).iloc[0]
        selected.append((ds, str(best["filename"])))
    return selected


def pick_failure_samples(per_img: pd.DataFrame) -> List[Tuple[str, str, str]]:
    """
    Pick 4 illustrative failure cases across Real20, SIR2-Wild, SIR2-PostCard, Nature:
    - Real20 lowest Ours PSNR (severe real-world glare / complex scene)
    - SIR2-Wild lowest RS PSNR or largest RS breakdown on sharp reflections
    - SIR2-PostCard lowest Ours PSNR (strong high-frequency ghosting)
    - Nature lowest Ours PSNR (outdoor glass saturation/color cast)
    """
    piv = per_img.pivot(index=["dataset", "filename"], columns="method", values="psnr").reset_index()
    cases = []

    # 1. Real20 hardest for DL/Ours
    r20 = piv[piv["dataset"] == "Real20"].sort_values("Adaptive Pipeline (Ours)", ascending=True).iloc[0]
    cases.append(("Real20", str(r20["filename"]), "Strong glare / complex scene"))

    # 2. SIR2-Wild where RS breaks sharply compared to DL (sharp reflection edges)
    wild = piv[piv["dataset"] == "SIR2-Wild"].copy()
    wild["rs_gap"] = wild["Adaptive Pipeline (Ours)"] - wild["Relative Smoothness"]
    w_row = wild.sort_values("rs_gap", ascending=False).iloc[0]
    cases.append(("SIR2-Wild", str(w_row["filename"]), "Sharp reflections break RS prior"))

    # 3. SIR2-PostCard hardest for Ours
    pc = piv[piv["dataset"] == "SIR2-PostCard"].sort_values("Adaptive Pipeline (Ours)", ascending=True).iloc[0]
    cases.append(("SIR2-PostCard", str(pc["filename"]), "Dense high-frequency reflection"))

    # 4. Nature hardest for Ours
    nat = piv[piv["dataset"] == "Nature"].sort_values("Adaptive Pipeline (Ours)", ascending=True).iloc[0]
    cases.append(("Nature", str(nat["filename"]), "Bright outdoor reflection / saturation"))

    return cases


def build_metric_lookup(per_img: pd.DataFrame) -> Dict[Tuple[str, str, str], Tuple[float, float]]:
    lookup = {}
    for row in per_img.itertuples(index=False):
        lookup[(row.dataset, row.filename, row.method)] = (float(row.psnr), float(row.ssim))
    return lookup


def main() -> None:
    FIG_ROOT.mkdir(parents=True, exist_ok=True)

    summary_df = pd.read_csv(OUT_ROOT / "benchmark_summary.csv")
    per_img_df = pd.read_csv(OUT_ROOT / "metrics_per_image.csv")
    ablation_df = pd.read_csv(OUT_ROOT / "ablation_summary.csv")
    tiling_df = pd.read_csv(OUT_ROOT / "tiling_stress.csv")
    rs_sens_df = pd.read_csv(OUT_ROOT / "rs_sensitivity.csv")
    with open(OUT_ROOT / "benchmark_summary.json", "r", encoding="utf-8") as f:
        bench_meta = json.load(f)["meta"]

    best_backbone = bench_meta.get("best_backbone", "dsit")
    st_cpu_ms = float(bench_meta["relative_smoothness"]["single_thread_cpu_ms"])

    # 1. Benchmark PSNR & SSIM grouped bar chart
    plot_benchmark_psnr_ssim(summary_df, FIG_ROOT / "benchmark_psnr_ssim_by_dataset.png")
    print(f"[OK] Saved {FIG_ROOT / 'benchmark_psnr_ssim_by_dataset.png'}")

    # 2. LPIPS & Speed (override RS time_ms with standardized single-thread CPU ms for fair chart)
    speed_df = summary_df.copy()
    mask_rs_overall = (speed_df["method"] == "Relative Smoothness") & (speed_df["dataset"] == "Overall")
    speed_df.loc[mask_rs_overall, "time_ms"] = st_cpu_ms
    plot_lpips_and_speed(speed_df, FIG_ROOT / "benchmark_lpips_and_speed.png")
    print(f"[OK] Saved {FIG_ROOT / 'benchmark_lpips_and_speed.png'} (RS 1-thread CPU={st_cpu_ms:.1f} ms)")

    # 3. Ablation Study + High-Res Tiling
    plot_ablation_study(ablation_df, tiling_df, FIG_ROOT / "ablation_study.png")
    print(f"[OK] Saved {FIG_ROOT / 'ablation_study.png'}")

    # 4. Qualitative Comparison Grid (Good / Showcase samples)
    lookup = build_metric_lookup(per_img_df)
    showcase = pick_showcase_samples(per_img_df)
    cols = [
        ("I", "Input (I)"),
        ("rs", "Rel. Smoothness"),
        ("dsrnet", "DSRNet"),
        ("dsit", "DSIT"),
        ("rdnet", "RDNet"),
        ("ours", "Adaptive (Ours)"),
        ("gt", "Ground Truth (T)"),
    ]
    method_col_to_name = {
        "rs": "Relative Smoothness",
        "dsrnet": "DSRNet",
        "dsit": "DSIT",
        "rdnet": "RDNet",
        "ours": "Adaptive Pipeline (Ours)",
    }

    good_rows = []
    print("\n=== Showcase Samples ===")
    for ds, fn in showcase:
        stem = Path(fn).stem
        ds_dir = DATASET_DIRS[ds]
        row = {
            "row_label": f"{ds}\n({fn})",
            "I": load_rgb01(ds_dir / "blended" / fn),
            "rs": load_rgb01(OUT_ROOT / "relative_smoothness" / ds / "T" / f"{stem}.png"),
            "dsrnet": load_rgb01(OUT_ROOT / "dsrnet" / ds / "T" / f"{stem}.png"),
            "dsit": load_rgb01(OUT_ROOT / "dsit" / ds / "T" / f"{stem}.png"),
            "rdnet": load_rgb01(OUT_ROOT / "rdnet" / ds / "T" / f"{stem}.png"),
            "ours": load_rgb01(OUT_ROOT / "adaptive_ours" / ds / "T" / f"{stem}.png"),
            "gt": load_rgb01(ds_dir / "transmission_layer" / fn),
            "subtitles": {},
        }
        for ckey, mname in method_col_to_name.items():
            p, s = lookup[(ds, fn, mname)]
            row["subtitles"][ckey] = f"{p:.2f} dB / {s:.3f}"
        good_rows.append(row)
        print(f"  {ds} / {fn}: " + ", ".join(f"{k}={row['subtitles'][k]}" for k in method_col_to_name))

    make_comparison_grid(good_rows, cols, FIG_ROOT / "comparison_grid_good.png")
    print(f"[OK] Saved {FIG_ROOT / 'comparison_grid_good.png'}")

    # 5. Decomposition & Guided Soft Mask Grid (3 rows)
    decomp_rows = []
    for ds, fn in showcase[:3]:
        stem = Path(fn).stem
        ds_dir = DATASET_DIRS[ds]
        I = load_rgb01(ds_dir / "blended" / fn)
        T_raw = load_rgb01(OUT_ROOT / best_backbone / ds / "T" / f"{stem}.png")
        R_hat = load_rgb01(OUT_ROOT / "adaptive_ours" / ds / "R" / f"{stem}.png")
        T_fin = load_rgb01(OUT_ROOT / "adaptive_ours" / ds / "T" / f"{stem}.png")
        mask_M = load_rgb01(OUT_ROOT / "adaptive_ours" / ds / "mask_M" / f"{stem}.png")[:, :, 0]
        diff_map = np.max(np.abs(I - T_raw), axis=2)
        refl_map = np.max(np.abs(R_hat), axis=2)
        S_raw = np.clip(0.5 * refl_map + 0.5 * diff_map, 0.0, 1.0)
        decomp_rows.append({
            "row_label": f"{ds}\n({fn})",
            "I": I,
            "T_raw": T_raw,
            "R_vis": np.clip(R_hat * 2.0, 0.0, 1.0),
            "S_raw": S_raw,
            "mask_M": mask_M,
            "T_final": T_fin,
        })
    make_decomposition_and_mask_grid(decomp_rows, FIG_ROOT / "decomposition_and_mask.png")
    print(f"[OK] Saved {FIG_ROOT / 'decomposition_and_mask.png'}")

    # 6. Failure Cases with Red ROI Bounding Boxes & Zoomed Crops
    failures = pick_failure_samples(per_img_df)
    fail_rows = []
    print("\n=== Failure Cases Selected ===")
    for ds, fn, reason in failures:
        stem = Path(fn).stem
        ds_dir = DATASET_DIRS[ds]
        I = load_rgb01(ds_dir / "blended" / fn)
        GT = load_rgb01(ds_dir / "transmission_layer" / fn)
        T_ours = load_rgb01(OUT_ROOT / "adaptive_ours" / ds / "T" / f"{stem}.png")
        T_rs = load_rgb01(OUT_ROOT / "relative_smoothness" / ds / "T" / f"{stem}.png")

        # For SIR2-Wild sharp reflection failure, center ROI on RS vs GT peak error; otherwise Ours vs GT
        roi_ref = T_rs if ds == "SIR2-Wild" else T_ours
        roi = find_peak_error_roi(roi_ref, GT, frac=0.35)

        row = {
            "row_label": f"{ds}\n({fn})\n{reason}",
            "reason": reason,
            "roi": roi,
            "I": I,
            "rs": T_rs,
            "dsrnet": load_rgb01(OUT_ROOT / "dsrnet" / ds / "T" / f"{stem}.png"),
            "dsit": load_rgb01(OUT_ROOT / "dsit" / ds / "T" / f"{stem}.png"),
            "rdnet": load_rgb01(OUT_ROOT / "rdnet" / ds / "T" / f"{stem}.png"),
            "ours": T_ours,
            "gt": GT,
            "subtitles": {},
        }
        for ckey, mname in method_col_to_name.items():
            p, s = lookup[(ds, fn, mname)]
            row["subtitles"][ckey] = f"{p:.2f} dB / {s:.3f}"
        fail_rows.append(row)
        print(f"  {ds} / {fn} | ROI={roi} | {reason} | " + ", ".join(f"{k}={row['subtitles'][k]}" for k in method_col_to_name))

    make_failure_cases_zoom_grid(fail_rows, cols, FIG_ROOT / "failure_cases_zoom.png")
    print(f"[OK] Saved {FIG_ROOT / 'failure_cases_zoom.png'}")

    # 7. Relative Smoothness Sensitivity Study
    wild_dir = DATASET_DIRS["SIR2-Wild"]
    sample_fn = "001.jpg"
    stem0 = Path(sample_fn).stem
    rs_sens_dir = OUT_ROOT / "rs_sensitivity"
    sample_row = {
        "I": load_rgb01(wild_dir / "blended" / sample_fn),
        "lam10": load_rgb01(rs_sens_dir / f"lam10_{stem0}.png"),
        "lam50": load_rgb01(rs_sens_dir / f"lam50_(default)_{stem0}.png"),
        "lam50_lum": load_rgb01(rs_sens_dir / f"lam50_+_LumMatch_{stem0}.png"),
    }
    plot_rs_lambda_study(rs_sens_df, sample_row, FIG_ROOT / "rs_lambda_and_brightness.png")
    print(f"[OK] Saved {FIG_ROOT / 'rs_lambda_and_brightness.png'}")


if __name__ == "__main__":
    main()
