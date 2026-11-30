"""
Publication-quality visualization helpers for SIRR benchmark, ablation study,
decomposition masks, and zoomed failure-case comparisons.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd


plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 180,
})


METHOD_COLORS = {
    "Relative Smoothness": "#64748b",
    "DSRNet": "#2563eb",
    "DSIT": "#0891b2",
    "RDNet": "#059669",
    "Adaptive Pipeline (Ours)": "#dc2626",
}


def _to_u8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    return np.round(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


def plot_benchmark_psnr_ssim(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Grouped bar chart of PSNR and SSIM across datasets & methods."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    datasets = [d for d in summary_df["dataset"].unique() if d != "Overall"]
    if "Overall" in summary_df["dataset"].unique():
        datasets.append("Overall")
    methods = list(summary_df["method"].unique())

    fig, axes = plt.subplots(2, 1, figsize=(12, 8.2), sharex=True)
    x = np.arange(len(datasets))
    width = 0.8 / max(1, len(methods))

    for idx, m in enumerate(methods):
        sub = summary_df[summary_df["method"] == m].set_index("dataset")
        psnr_vals = [float(sub.loc[d, "psnr"]) if d in sub.index else 0.0 for d in datasets]
        ssim_vals = [float(sub.loc[d, "ssim"]) if d in sub.index else 0.0 for d in datasets]
        offset = (idx - (len(methods) - 1) / 2.0) * width
        color = METHOD_COLORS.get(m, None)

        b1 = axes[0].bar(x + offset, psnr_vals, width, label=m, color=color, edgecolor="white", linewidth=0.5)
        b2 = axes[1].bar(x + offset, ssim_vals, width, label=m, color=color, edgecolor="white", linewidth=0.5)

        for rect in b1:
            h = rect.get_height()
            axes[0].text(rect.get_x() + rect.get_width() / 2.0, h + 0.25, f"{h:.2f}", ha="center", va="bottom", fontsize=7, rotation=90)
        for rect in b2:
            h = rect.get_height()
            axes[1].text(rect.get_x() + rect.get_width() / 2.0, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)

    axes[0].set_ylabel("PSNR (dB) ↑")
    axes[0].set_title("Benchmark Comparison across SIRR Datasets (PSNR & SSIM)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(ncol=len(methods), loc="upper center", bbox_to_anchor=(0.5, 1.15), frameon=False)
    axes[0].set_ylim(0, max(32.0, summary_df["psnr"].max() + 4.5))

    axes[1].set_ylabel("SSIM ↑")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].set_ylim(0.4, 1.08)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(datasets, rotation=15, ha="right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_lpips_and_speed(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Two-panel figure: Overall LPIPS (lower better) and Inference Time vs PSNR."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    overall = summary_df[summary_df["dataset"] == "Overall"].copy()
    if overall.empty:
        overall = summary_df.groupby("method", as_index=False).mean(numeric_only=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    methods = list(overall["method"])
    colors = [METHOD_COLORS.get(m, "#475569") for m in methods]
    y_pos = np.arange(len(methods))

    bars = ax1.barh(y_pos, overall["lpips"], color=colors, height=0.55)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(methods)
    ax1.invert_yaxis()
    ax1.set_xlabel("LPIPS (AlexNet) ↓ (Lower is Better)")
    ax1.set_title("Perceptual Quality (Overall LPIPS)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    for b in bars:
        w = b.get_width()
        ax1.text(w + 0.005, b.get_y() + b.get_height() / 2.0, f"{w:.4f}", va="center", fontsize=8.5)
    ax1.set_xlim(0, max(0.35, overall["lpips"].max() * 1.2))

    # Right panel: Speed vs PSNR
    times_ms = overall["time_ms"].astype(float)
    psnrs = overall["psnr"].astype(float)
    for m, t_ms, p, col in zip(methods, times_ms, psnrs, colors):
        hw_tag = "CPU" if "Relative" in m else "GPU"
        ax2.scatter(t_ms, p, s=130, color=col, edgecolors="black", linewidths=0.8, zorder=3)
        ax2.annotate(
            f"{m}\n({hw_tag}: {t_ms:.0f} ms, {p:.2f} dB)",
            (t_ms, p),
            textcoords="offset points",
            xytext=(6, -12 if p > psnrs.mean() else 8),
            fontsize=8,
        )
    ax2.set_xscale("log")
    ax2.set_xlabel("Avg Inference Time per Image (ms, log scale)")
    ax2.set_ylabel("Overall PSNR (dB) ↑")
    ax2.set_title("Accuracy vs. Runtime (CPU Baseline vs. RTX 5060 Ti GPU)")
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_study(
    ablation_df: pd.DataFrame,
    tiling_df: Optional[pd.DataFrame],
    out_path: Path,
) -> None:
    """Plot Ablation Study deltas and High-Res Tiling comparison."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    overall = ablation_df[ablation_df["dataset"] == "Overall"].copy()
    if overall.empty:
        overall = ablation_df.groupby("variant", as_index=False).mean(numeric_only=True)

    ncols = 2 if tiling_df is not None and not tiling_df.empty else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 4.8))
    if ncols == 1:
        axes = [axes]

    ax = axes[0]
    variants = list(overall["variant"])
    x = np.arange(len(variants))
    base_psnr = float(overall.iloc[0]["psnr"])
    deltas = overall["psnr"].astype(float) - base_psnr
    colors = ["#64748b" if i == 0 else ("#dc2626" if i == len(variants) - 1 else "#2563eb") for i in range(len(variants))]
    bars = ax.bar(x, overall["psnr"], color=colors, width=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels(variants, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("Overall PSNR (dB) ↑")
    ax.set_title("Ablation Study on Best Backbone (Overall 494 pairs)")
    ymin = max(0.0, float(overall["psnr"].min()) - 0.8)
    ymax = float(overall["psnr"].max()) + 0.8
    ax.set_ylim(ymin, ymax)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for b, d, lp in zip(bars, deltas, overall["lpips"]):
        h = b.get_height()
        sign = "+" if d >= 0 else ""
        ax.text(b.get_x() + b.get_width() / 2.0, h + 0.04, f"{h:.2f} dB\n({sign}{d:.2f})\nLPIPS:{lp:.3f}", ha="center", va="bottom", fontsize=7.5)

    if ncols == 2 and tiling_df is not None:
        ax2 = axes[1]
        modes = list(tiling_df["mode"])
        x2 = np.arange(len(modes))
        b2 = ax2.bar(x2, tiling_df["psnr"], color=["#94a3b8", "#f59e0b", "#10b981"], width=0.5)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(modes, rotation=15, ha="right", fontsize=8.5)
        ax2.set_ylabel("PSNR (dB) ↑")
        ax2.set_title("High-Resolution Strategy Stress Test (Real20)")
        ymin2 = max(0.0, float(tiling_df["psnr"].min()) - 1.5)
        ymax2 = float(tiling_df["psnr"].max()) + 1.5
        ax2.set_ylim(ymin2, ymax2)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        for b, vram, lp in zip(b2, tiling_df["peak_vram_mb"], tiling_df["lpips"]):
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2.0, h + 0.1, f"{h:.2f} dB\nLPIPS:{lp:.3f}\n{vram:.0f} MB", ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_comparison_grid(
    rows: Sequence[Dict[str, object]],
    columns: Sequence[Tuple[str, str]],
    out_path: Path,
    title: str = "Qualitative Comparison on Real-World SIRR Benchmarks",
) -> None:
    """
    Create visual comparison grid.
    Each row dict contains image arrays keyed by column keys, plus optional `row_label`
    and `subtitles` dict `{col_key: subtitle_str}`.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nrows = len(rows)
    ncols = len(columns)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.3 * nrows + 0.7))
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, row in enumerate(rows):
        subtitles = row.get("subtitles", {})
        for c_idx, (key, col_title) in enumerate(columns):
            ax = axes[r_idx, c_idx]
            img = _to_u8(row[key])
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_title, fontsize=10, fontweight="bold", pad=6)
            if c_idx == 0 and row.get("row_label"):
                ax.set_ylabel(row["row_label"], fontsize=8.5, fontweight="bold")
            if key in subtitles:
                ax.set_xlabel(subtitles[key], fontsize=8, labelpad=3)

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_decomposition_and_mask_grid(
    rows: Sequence[Dict[str, object]],
    out_path: Path,
) -> None:
    """
    Show Input I | Pred T | Pred R (boosted if dim) | Strength S | Guided Mask M | Final T_final.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        ("I", "Input (I)"),
        ("T_raw", "Backbone T"),
        ("R_vis", "Reflection R (x2)"),
        ("S_raw", "Strength S_raw"),
        ("mask_M", "Guided Mask M"),
        ("T_final", "Adaptive T_final"),
    ]
    nrows = len(rows)
    ncols = len(cols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.3 * nrows + 0.6))
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, row in enumerate(rows):
        for c_idx, (key, col_title) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            val = row[key]
            if key in ("S_raw", "mask_M"):
                ax.imshow(np.clip(val, 0.0, 1.0), cmap="inferno", vmin=0.0, vmax=1.0)
            else:
                ax.imshow(_to_u8(val))
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_title, fontsize=9.5, fontweight="bold", pad=6)
            if c_idx == 0 and row.get("row_label"):
                ax.set_ylabel(row["row_label"], fontsize=8.5, fontweight="bold")

    fig.suptitle("Layer Decomposition & Guided-Filter Soft Mask Blending", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_failure_cases_zoom_grid(
    cases: Sequence[Dict[str, object]],
    columns: Sequence[Tuple[str, str]],
    out_path: Path,
) -> None:
    """
    For each failure case, render full image with red ROI box in top sub-row
    and 2x-3x zoomed ROI crop immediately beneath it.
    `case` requires `roi`: (x1, y1, x2, y2), `row_label`, `reason`, and images per col key.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ncases = len(cases)
    ncols = len(columns)
    fig, axes = plt.subplots(ncases * 2, ncols, figsize=(2.5 * ncols, 4.1 * ncases + 0.6))
    if ncases == 1:
        axes = np.reshape(axes, (2, ncols))

    for i, case in enumerate(cases):
        x1, y1, x2, y2 = case["roi"]
        subtitles = case.get("subtitles", {})
        r_full = 2 * i
        r_crop = 2 * i + 1

        for c_idx, (key, col_title) in enumerate(columns):
            img = _to_u8(case[key])
            ax_f = axes[r_full, c_idx]
            ax_f.imshow(img)
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.6, edgecolor="red", facecolor="none")
            ax_f.add_patch(rect)
            ax_f.set_xticks([])
            ax_f.set_yticks([])
            if i == 0:
                ax_f.set_title(col_title, fontsize=9.5, fontweight="bold", pad=5)
            if c_idx == 0:
                ax_f.set_ylabel(case["row_label"], fontsize=8, fontweight="bold")

            crop = img[y1:y2, x1:x2]
            ax_c = axes[r_crop, c_idx]
            ax_c.imshow(crop)
            for spine in ax_c.spines.values():
                spine.set_edgecolor("red")
                spine.set_linewidth(1.2)
            ax_c.set_xticks([])
            ax_c.set_yticks([])
            if c_idx == 0:
                ax_c.set_ylabel("Zoom ROI", fontsize=8, color="red", fontweight="bold")
            if key in subtitles:
                ax_c.set_xlabel(subtitles[key], fontsize=7.8, labelpad=2)

    fig.suptitle("Failure Cases with Red ROI Bounding Boxes & Zoomed Crops", fontsize=12.5, fontweight="bold", y=1.005)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_rs_lambda_study(
    df: pd.DataFrame,
    sample_row: Optional[Dict[str, object]],
    out_path: Path,
) -> None:
    """Visualize Relative Smoothness lambda sensitivity & luminance-matching effect."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if sample_row is not None:
        fig = plt.figure(figsize=(12, 5.2))
        gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1.0])
        ax_bar = fig.add_subplot(gs[0, :2])
        ax_lp = fig.add_subplot(gs[0, 2:])
    else:
        fig, (ax_bar, ax_lp) = plt.subplots(1, 2, figsize=(10.5, 4.2))

    x = np.arange(len(df))
    b1 = ax_bar.bar(x, df["psnr"], color="#475569", width=0.5)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(df["setting"], rotation=12, ha="right", fontsize=8)
    ax_bar.set_ylabel("PSNR (dB) ↑")
    ax_bar.set_title("Relative Smoothness Sensitivity on SIR2-Wild (55 pairs)")
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    for b in b1:
        h = b.get_height()
        ax_bar.text(b.get_x() + b.get_width() / 2.0, h + 0.15, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    ax_bar.set_ylim(0, max(25.0, df["psnr"].max() + 2.5))

    b2 = ax_lp.bar(x, df["ssim"], color="#0284c7", width=0.5)
    ax_lp.set_xticks(x)
    ax_lp.set_xticklabels(df["setting"], rotation=12, ha="right", fontsize=8)
    ax_lp.set_ylabel("SSIM ↑")
    ax_lp.set_title("SSIM across Lambda & Luminance Matching")
    ax_lp.grid(axis="y", linestyle="--", alpha=0.35)
    for b in b2:
        h = b.get_height()
        ax_lp.text(b.get_x() + b.get_width() / 2.0, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    ax_lp.set_ylim(0.5, 1.02)

    if sample_row is not None:
        vis_keys = [
            ("I", "Input"),
            ("lam10", "lam=10"),
            ("lam50", "lam=50 (default)"),
            ("lam50_lum", "lam=50 + LumMatch"),
        ]
        for idx, (k, title) in enumerate(vis_keys):
            ax = fig.add_subplot(gs[1, idx])
            ax.imshow(_to_u8(sample_row[k]))
            ax.set_title(title, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
