"""
Interactive Local Gradio Demo for Single Image Reflection Removal (SIRR) on RTX 5060 Ti.

Tab 1: Single Image Removal (Relative Smoothness / DSRNet / DSIT / RDNet / Adaptive Pipeline)
       with Before-After ImageSlider, Transmission T, Reflection R, and Guided Mask M.
Tab 2: Side-by-Side Comparison across all 5 methods + runtime summary.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.metrics import to_uint8_rgb
from src.methods.adaptive_pipeline import AdaptiveConfig, run_adaptive_pipeline
from src.methods.relative_smoothness import separate_relative_smoothness
from src.methods.xreflection_wrapper import XReflectionModelWrapper


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL_CACHE: Dict[str, XReflectionModelWrapper] = {}


def get_wrapper(model_key: str) -> XReflectionModelWrapper:
    key = model_key.lower().strip()
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = XReflectionModelWrapper(key, device=DEVICE)
    return _MODEL_CACHE[key]


def _normalize_input_image(img: Optional[np.ndarray]) -> np.ndarray:
    if img is None:
        raise gr.Error("Vui lòng tải lên hoặc chọn một ảnh mẫu.")
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    elif img.shape[2] == 4:
        img = img[:, :, :3]
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    return np.clip(img.astype(np.float32), 0.0, 1.0)


def _mask_to_colormap_rgb(mask_m: np.ndarray) -> np.ndarray:
    u8 = np.round(np.clip(mask_m, 0.0, 1.0) * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _curated_examples() -> List[List[str]]:
    candidates = [
        ROOT / "data" / "sirs" / "test" / "SIR2" / "WildSceneDataset" / "blended" / "001.jpg",
        ROOT / "data" / "sirs" / "test" / "SIR2" / "WildSceneDataset" / "blended" / "002.jpg",
        ROOT / "data" / "sirs" / "test" / "SIR2" / "PostcardDataset" / "blended" / "1.png",
        ROOT / "data" / "sirs" / "test" / "real20_420" / "blended" / "103.jpg",
        ROOT / "data" / "sirs" / "test" / "real20_420" / "blended" / "107.jpg",
    ]
    return [[str(p)] for p in candidates if p.exists()]


def run_single_method(
    img: Optional[np.ndarray],
    method: str,
    backbone: str,
    tta_mode: str,
    use_guided_mask: bool,
    tau_low: float,
    tau_high: float,
    tile_size: int,
    boost_reflection: bool,
) -> Tuple[Tuple[np.ndarray, np.ndarray], np.ndarray, np.ndarray, Optional[np.ndarray], str]:
    I = _normalize_input_image(img)
    h, w, _ = I.shape
    t0 = time.perf_counter()

    mask_vis: Optional[np.ndarray] = None
    extra_note = ""

    if method == "Relative Smoothness (CPU)":
        T, R, elapsed = separate_relative_smoothness(I)
        hw_label = "CPU (2D-FFT HQS)"
    elif method in ("DSRNet (ICCV 2023)", "DSIT (NeurIPS 2024)", "RDNet (CVPR 2025)"):
        mkey = method.split()[0].lower()
        wrapper = get_wrapper(mkey)
        if max(h, w) > int(tile_size):
            res = run_adaptive_pipeline(
                I,
                wrapper.infer,
                AdaptiveConfig(tile_size=int(tile_size), overlap=64, tta_mode="none", use_guided_mask=False),
            )
            T, R = res["T_final"], res["R"]
            extra_note = f" | Tự động chia tile ({tile_size}px)"
        else:
            T, R = wrapper.infer(I)
        elapsed = time.perf_counter() - t0
        hw_label = f"GPU ({torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'})"
    else:
        wrapper = get_wrapper(backbone)
        if tau_high <= tau_low:
            tau_high = tau_low + 0.01
        cfg = AdaptiveConfig(
            tile_size=int(tile_size),
            overlap=64,
            tta_mode=tta_mode,
            use_guided_mask=use_guided_mask,
            tau_low=float(tau_low),
            tau_high=float(tau_high),
        )
        res = run_adaptive_pipeline(I, wrapper.infer, cfg=cfg)
        T = res["T_final"]
        R = res["R"]
        mask_M = res["mask_M"]
        mask_vis = _mask_to_colormap_rgb(mask_M)
        elapsed = time.perf_counter() - t0
        hw_label = f"GPU + Guided Filter ({wrapper.display_name})"
        extra_note = f" | mean(Mask M)={mask_M.mean():.3f}"

    I_u8 = to_uint8_rgb(I)
    T_u8 = to_uint8_rgb(T)
    R_disp = np.clip(R * (2.0 if boost_reflection else 1.0), 0.0, 1.0)
    R_u8 = to_uint8_rgb(R_disp)

    info = (
        f"**Phương pháp:** {method} ({hw_label})  \n"
        f"**Kích thước ảnh:** {w} × {h} px  \n"
        f"**Thời gian xử lý:** {elapsed * 1000:.1f} ms ({elapsed:.2f} s){extra_note}"
    )
    return (I_u8, T_u8), T_u8, R_u8, mask_vis, info


def run_compare_all(
    img: Optional[np.ndarray],
    adaptive_backbone: str,
    tau_low: float,
    tau_high: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    I = _normalize_input_image(img)
    h, w, _ = I.shape
    timings = []

    T_rs, _, dt_rs = separate_relative_smoothness(I)
    timings.append({"Phương pháp": "Relative Smoothness", "Thiết bị": "CPU", "Thời gian (ms)": round(dt_rs * 1000, 1)})

    dl_outputs = {}
    for mkey in ("dsrnet", "dsit", "rdnet"):
        wrapper = get_wrapper(mkey)
        t0 = time.perf_counter()
        if max(h, w) > 768:
            res_t = run_adaptive_pipeline(
                I,
                wrapper.infer,
                AdaptiveConfig(tile_size=640, overlap=64, tta_mode="none", use_guided_mask=False),
            )
            T_m = res_t["T_final"]
        else:
            T_m, _ = wrapper.infer(I)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        dl_outputs[mkey] = T_m
        timings.append({
            "Phương pháp": wrapper.display_name,
            "Thiết bị": "GPU",
            "Thời gian (ms)": round(dt_ms, 1),
        })

    if tau_high <= tau_low:
        tau_high = tau_low + 0.01
    best_w = get_wrapper(adaptive_backbone)
    cfg = AdaptiveConfig(
        tile_size=640,
        overlap=64,
        tta_mode="hflip",
        use_guided_mask=True,
        tau_low=float(tau_low),
        tau_high=float(tau_high),
    )
    t0 = time.perf_counter()
    res_ours = run_adaptive_pipeline(I, best_w.infer, cfg=cfg)
    dt_ours = (time.perf_counter() - t0) * 1000.0
    timings.append({
        "Phương pháp": f"Adaptive Pipeline ({best_w.display_name})",
        "Thiết bị": "GPU + CPU Post",
        "Thời gian (ms)": round(dt_ours, 1),
    })

    return (
        to_uint8_rgb(T_rs),
        to_uint8_rgb(dl_outputs["dsrnet"]),
        to_uint8_rgb(dl_outputs["dsit"]),
        to_uint8_rgb(dl_outputs["rdnet"]),
        to_uint8_rgb(res_ours["T_final"]),
        pd.DataFrame(timings),
    )


def build_demo() -> gr.Blocks:
    gpu_name = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"
    examples = _curated_examples()

    with gr.Blocks(title="Khử Phản Xạ Kính (SIRR) - Demo Chuyên Đề Xử Lý Ảnh") as demo:
        gr.Markdown(
            f"# Khử Phản Xạ Kính Từ Ảnh Đơn (Single Image Reflection Removal)\n"
            f"Thiết bị chạy: **{gpu_name}** | Mô hình: `Relative Smoothness` (CVPR 2014), "
            f"`DSRNet` (ICCV 2023), `DSIT` (NeurIPS 2024), `RDNet` (CVPR 2025) & **Adaptive Pipeline (Ours)**."
        )

        with gr.Tab("1. Khử phản xạ đơn ảnh"):
            with gr.Row():
                with gr.Column(scale=1):
                    in_img = gr.Image(label="Ảnh đầu vào (chụp qua kính)", type="numpy")
                    method = gr.Dropdown(
                        label="Phương pháp",
                        choices=[
                            "Adaptive Pipeline (Ours)",
                            "RDNet (CVPR 2025)",
                            "DSIT (NeurIPS 2024)",
                            "DSRNet (ICCV 2023)",
                            "Relative Smoothness (CPU)",
                        ],
                        value="Adaptive Pipeline (Ours)",
                    )
                    with gr.Accordion("Cấu hình Adaptive Pipeline (Ours)", open=True):
                        backbone = gr.Dropdown(
                            label="Backbone DL",
                            choices=["dsit", "rdnet", "dsrnet"],
                            value="dsit",
                        )
                        tta_mode = gr.Radio(
                            label="Test-Time Augmentation (TTA)",
                            choices=["none", "hflip", "dihedral4"],
                            value="hflip",
                        )
                        use_guided_mask = gr.Checkbox(label="Bật Guided-Filter Soft Mask Blending", value=True)
                        tau_low = gr.Slider(0.0, 0.05, value=0.01, step=0.005, label="Ngưỡng dưới tau_low (vùng sạch)")
                        tau_high = gr.Slider(0.01, 0.20, value=0.06, step=0.005, label="Ngưỡng trên tau_high (vùng phản xạ)")
                        tile_size = gr.Slider(384, 1024, value=640, step=64, label="Max Tile Size (Overlapping Hann)")
                    boost_refl = gr.Checkbox(label="Tăng sáng x2 cho lớp phản xạ R để dễ nhìn", value=True)
                    run_btn = gr.Button("Chạy khử phản xạ", variant="primary")

                    if examples:
                        gr.Examples(examples=examples, inputs=[in_img], label="Ảnh mẫu từ SIR² & Real20")

                with gr.Column(scale=2):
                    if hasattr(gr, "ImageSlider"):
                        slider_out = gr.ImageSlider(label="So sánh Trước / Sau (Kéo thanh trượt)", type="numpy")
                    else:
                        slider_out = gr.Image(label="Ảnh kết quả (Transmission T)", type="numpy")
                    info_md = gr.Markdown("Chọn ảnh và bấm **Chạy khử phản xạ**.")
                    with gr.Row():
                        out_t = gr.Image(label="Lớp truyền qua (Transmission T)", type="numpy")
                        out_r = gr.Image(label="Lớp phản xạ (Reflection R)", type="numpy")
                        out_mask = gr.Image(label="Mặt nạ mềm Guided Filter (Mask M)", type="numpy")

            def _wrapped_single(*args):
                pair, t_u8, r_u8, m_vis, info = run_single_method(*args)
                slider_val = pair if hasattr(gr, "ImageSlider") else t_u8
                return slider_val, t_u8, r_u8, m_vis, info

            run_btn.click(
                fn=_wrapped_single,
                inputs=[in_img, method, backbone, tta_mode, use_guided_mask, tau_low, tau_high, tile_size, boost_refl],
                outputs=[slider_out, out_t, out_r, out_mask, info_md],
            )

        with gr.Tab("2. So sánh cả 5 phương pháp"):
            with gr.Row():
                with gr.Column(scale=1):
                    cmp_in = gr.Image(label="Ảnh đầu vào", type="numpy")
                    cmp_backbone = gr.Dropdown(label="Backbone cho Adaptive Pipeline", choices=["dsit", "rdnet", "dsrnet"], value="dsit")
                    cmp_tau_lo = gr.Slider(0.0, 0.05, value=0.01, step=0.005, label="tau_low")
                    cmp_tau_hi = gr.Slider(0.01, 0.20, value=0.06, step=0.005, label="tau_high")
                    cmp_btn = gr.Button("So sánh tất cả", variant="primary")
                    if examples:
                        gr.Examples(examples=examples, inputs=[cmp_in], label="Ảnh mẫu")
                with gr.Column(scale=2):
                    with gr.Row():
                        c_rs = gr.Image(label="Relative Smoothness (CPU)", type="numpy")
                        c_dsr = gr.Image(label="DSRNet (ICCV 2023)", type="numpy")
                        c_dsit = gr.Image(label="DSIT (NeurIPS 2024)", type="numpy")
                    with gr.Row():
                        c_rd = gr.Image(label="RDNet (CVPR 2025)", type="numpy")
                        c_ours = gr.Image(label="Adaptive Pipeline (Ours)", type="numpy")
                    c_table = gr.Dataframe(label="Thời gian xử lý từng phương pháp", interactive=False)

            cmp_btn.click(
                fn=run_compare_all,
                inputs=[cmp_in, cmp_backbone, cmp_tau_lo, cmp_tau_hi],
                outputs=[c_rs, c_dsr, c_dsit, c_rd, c_ours, c_table],
            )

    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
