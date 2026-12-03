"""
FastAPI backend for the Single Image Reflection Removal (SIRR) Studio.
Exposes single-image decomposition, 5-method comparison, curated/custom samples,
benchmark summaries, and serves the built React + shadcn/ui SPA when present.
"""

from __future__ import annotations

import base64
import csv
import gc
import io
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageGrab

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.metrics import to_uint8_rgb
from src.methods.adaptive_pipeline import AdaptiveConfig, run_adaptive_pipeline
from src.methods.gensirr_backend import (
    clear_hf_token,
    get_gensirr_status,
    run_gensirr_hf_space,
    run_gensirr_local,
    save_hf_token,
    unload_local_gensirr,
)
from src.methods.relative_smoothness import separate_relative_smoothness
from src.methods.xreflection_wrapper import XReflectionModelWrapper

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL_CACHE: Dict[str, XReflectionModelWrapper] = {}
_INFER_LOCK = threading.Lock()

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

METHOD_META = {
    "adaptive": {"label": "Adaptive Pipeline", "tag": "Ours"},
    "rdnet": {"label": "RDNet", "tag": "CVPR 2025"},
    "dsit": {"label": "DSIT", "tag": "NeurIPS 2024"},
    "dsrnet": {"label": "DSRNet", "tag": "ICCV 2023"},
    "relative_smoothness": {"label": "Relative Smoothness", "tag": "CVPR 2014"},
    "gensirr": {"label": "GenSIRR", "tag": "CVPR 2026"},
}


def _evict_xreflection_models(keep_key: Optional[str] = None) -> None:
    """Keep at most one DL model resident on GPU to prevent 16 GB VRAM oversubscription."""
    removed = False
    for k in list(_MODEL_CACHE.keys()):
        if k != keep_key:
            del _MODEL_CACHE[k]
            removed = True
    if removed:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def get_wrapper(model_key: str) -> XReflectionModelWrapper:
    key = model_key.lower().strip()
    if key not in ("dsrnet", "dsit", "rdnet"):
        raise HTTPException(status_code=400, detail=f"Model không hợp lệ: {model_key}")
    unload_local_gensirr()
    _evict_xreflection_models(keep_key=key)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = XReflectionModelWrapper(key, device=DEVICE)
    return _MODEL_CACHE[key]


def _encode_png_data_url(rgb_u8: np.ndarray) -> str:
    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Không thể mã hóa ảnh PNG.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _mask_to_colormap_rgb(mask_m: np.ndarray) -> np.ndarray:
    u8 = np.round(np.clip(mask_m, 0.0, 1.0) * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _decode_bytes_to_rgb01(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Không đọc được định dạng ảnh tải lên.")
    if bgr.ndim == 2:
        rgb = np.repeat(bgr[:, :, None], 3, axis=2)
    elif bgr.shape[2] == 4:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGRA2RGB)
    else:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0


def _collect_examples() -> Dict[str, Dict[str, Any]]:
    catalog: Dict[str, Dict[str, Any]] = {}
    curated = [
        ("wild-001", "Wild 001", "SIR² Wild", ROOT / "data" / "sirs" / "test" / "SIR2" / "WildSceneDataset" / "blended" / "001.jpg"),
        ("wild-002", "Wild 002", "SIR² Wild", ROOT / "data" / "sirs" / "test" / "SIR2" / "WildSceneDataset" / "blended" / "002.jpg"),
        ("postcard-1", "Postcard 01", "SIR² Postcard", ROOT / "data" / "sirs" / "test" / "SIR2" / "PostcardDataset" / "blended" / "1.png"),
        ("real20-103", "Real 103", "Real20", ROOT / "data" / "sirs" / "test" / "real20_420" / "blended" / "103.jpg"),
        ("real20-107", "Real 107", "Real20", ROOT / "data" / "sirs" / "test" / "real20_420" / "blended" / "107.jpg"),
    ]
    for ex_id, label, dataset, path in curated:
        if path.exists():
            catalog[ex_id] = {"id": ex_id, "label": label, "dataset": dataset, "path": path}

    custom_dir = ROOT / "data" / "custom"
    if custom_dir.exists():
        for p in sorted(custom_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                ex_id = f"custom-{p.stem}"
                catalog[ex_id] = {"id": ex_id, "label": p.stem, "dataset": "Custom", "path": p}
    return catalog


async def _load_input_rgb01(file: Optional[UploadFile], example_id: Optional[str]) -> np.ndarray:
    if file is not None:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Tệp ảnh rỗng.")
        return _decode_bytes_to_rgb01(raw)
    if example_id:
        catalog = _collect_examples()
        entry = catalog.get(example_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy ảnh mẫu: {example_id}")
        return _decode_bytes_to_rgb01(entry["path"].read_bytes())
    raise HTTPException(status_code=400, detail="Thiếu ảnh đầu vào.")


def _run_dl_or_tiled(
    wrapper: XReflectionModelWrapper,
    I: np.ndarray,
    tile_size: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    h, w, _ = I.shape
    if max(h, w) > tile_size:
        res = run_adaptive_pipeline(
            I,
            wrapper.infer,
            AdaptiveConfig(tile_size=tile_size, overlap=64, tta_mode="none", use_guided_mask=False),
        )
        return res["T_final"], res["R"], True
    T, R = wrapper.infer(I)
    return T, R, False


def create_app() -> FastAPI:
    app = FastAPI(title="GlareOff API", version="2.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        gpu_name = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"
        return {
            "status": "ok",
            "device": DEVICE.type,
            "gpu_name": gpu_name,
            "loaded_models": sorted(_MODEL_CACHE.keys()),
        }

    @app.get("/api/examples")
    def list_examples() -> Dict[str, Any]:
        items = []
        for ex in _collect_examples().values():
            items.append({
                "id": ex["id"],
                "label": ex["label"],
                "dataset": ex["dataset"],
                "thumb_url": f"/api/examples/{ex['id']}/image?thumb=1",
                "image_url": f"/api/examples/{ex['id']}/image",
            })
        return {"items": items}

    @app.get("/api/examples/{example_id}/image")
    def get_example_image(example_id: str, thumb: int = Query(0)) -> Response:
        entry = _collect_examples().get(example_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy ảnh mẫu.")
        path: Path = entry["path"]
        if not thumb:
            return FileResponse(path)
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise HTTPException(status_code=500, detail="Không đọc được ảnh mẫu.")
        h, w = bgr.shape[:2]
        max_side = 240
        if max(h, w) > max_side:
            sc = max_side / float(max(h, w))
            bgr = cv2.resize(bgr, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 86])
        if not ok:
            raise HTTPException(status_code=500, detail="Không tạo được thumbnail.")
        return Response(content=buf.tobytes(), media_type="image/jpeg")

    @app.get("/api/benchmark")
    def get_benchmark() -> Dict[str, Any]:
        summary_csv = ROOT / "outputs" / "benchmark_summary.csv"
        ablation_csv = ROOT / "outputs" / "ablation_summary.csv"

        overall: List[Dict[str, Any]] = []
        by_dataset: List[Dict[str, Any]] = []
        ablation: List[Dict[str, Any]] = []

        device_map = {
            "Relative Smoothness": "CPU",
            "DSRNet": "GPU",
            "DSIT": "GPU",
            "RDNet": "GPU",
            "Adaptive Pipeline (Ours)": "GPU + GF",
        }

        if summary_csv.exists():
            with summary_csv.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    item = {
                        "dataset": row["dataset"],
                        "method": row["method"],
                        "device": device_map.get(row["method"], "GPU"),
                        "num_images": int(float(row["count"])),
                        "psnr": round(float(row["psnr"]), 2),
                        "ssim": round(float(row["ssim"]), 4),
                        "lpips": round(float(row["lpips"]), 4),
                        "time_ms": round(float(row["time_ms"]), 1),
                    }
                    if row["dataset"] == "Overall":
                        overall.append(item)
                    else:
                        by_dataset.append(item)

        if ablation_csv.exists():
            with ablation_csv.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    if row["dataset"] == "Overall":
                        ablation.append({
                            "variant": row["variant"],
                            "num_images": int(float(row["count"])),
                            "psnr": round(float(row["psnr"]), 2),
                            "ssim": round(float(row["ssim"]), 4),
                            "lpips": round(float(row["lpips"]), 4),
                            "time_ms": round(float(row["time_ms"]), 1),
                        })

        return {"overall": overall, "by_dataset": by_dataset, "ablation": ablation}

    @app.get("/api/gensirr/status")
    def gensirr_status() -> Dict[str, Any]:
        return get_gensirr_status()

    @app.post("/api/gensirr/token")
    def set_gensirr_token(token: str = Form(default="")) -> Dict[str, Any]:
        if token.strip():
            save_hf_token(token)
        else:
            clear_hf_token()
        return get_gensirr_status()

    @app.post("/api/separate")
    async def separate(
        file: Optional[UploadFile] = File(default=None),
        example_id: Optional[str] = Form(default=None),
        method: str = Form(default="adaptive"),
        backbone: str = Form(default="rdnet"),
        passes: int = Form(default=2),
        tta_mode: str = Form(default="hflip"),
        use_guided_mask: bool = Form(default=False),
        tau_low: float = Form(default=0.01),
        tau_high: float = Form(default=0.06),
        tile_size: int = Form(default=1280),
        boost_reflection: bool = Form(default=True),
        use_gensirr: bool = Form(default=False),
        gensirr_backend: str = Form(default="hf_space"),
        gensirr_steps: int = Form(default=28),
        gensirr_seed: int = Form(default=42),
        gensirr_quant: str = Form(default="int4"),
        hf_token: Optional[str] = Form(default=None),
    ) -> Dict[str, Any]:
        I = await _load_input_rgb01(file, example_id)
        h, w, _ = I.shape
        mkey = "gensirr" if use_gensirr else method.lower().strip()
        if mkey not in METHOD_META:
            raise HTTPException(status_code=400, detail=f"Phương pháp không hợp lệ: {method}")

        if tau_high <= tau_low:
            tau_high = tau_low + 0.01

        n_passes = max(1, min(3, int(passes)))
        mask_url: Optional[str] = None
        mask_mean: Optional[float] = None
        tiled = False

        with _INFER_LOCK:
            t0 = time.perf_counter()
            if mkey == "gensirr":
                backend_key = gensirr_backend.lower().strip()
                try:
                    if backend_key == "hf_space":
                        T, R, gmeta = run_gensirr_hf_space(
                            I,
                            steps=int(gensirr_steps),
                            seed=int(gensirr_seed),
                            hf_token=hf_token,
                        )
                        hw_label = f"HF Space · {gmeta['steps']} steps"
                    elif backend_key == "local_quantized":
                        _evict_xreflection_models(keep_key=None)
                        T, R, gmeta = run_gensirr_local(
                            I,
                            steps=int(gensirr_steps),
                            seed=int(gensirr_seed),
                            quant=gensirr_quant,
                            device=DEVICE,
                        )
                        hw_label = f"Local {gensirr_quant.upper()} · {gmeta['steps']} steps"
                    else:
                        raise HTTPException(status_code=400, detail=f"Backend GenSIRR không hợp lệ: {gensirr_backend}")
                except FileNotFoundError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                except RuntimeError as exc:
                    raise HTTPException(status_code=502, detail=str(exc)) from exc
                elapsed = time.perf_counter() - t0
            elif mkey == "relative_smoothness":
                T, R, elapsed = separate_relative_smoothness(I)
                hw_label = "CPU · 2D-FFT"
            elif mkey in ("dsrnet", "dsit", "rdnet"):
                wrapper = get_wrapper(mkey)
                T, R, tiled = _run_dl_or_tiled(wrapper, I, int(tile_size))
                elapsed = time.perf_counter() - t0
                hw_label = "GPU" if DEVICE.type == "cuda" else "CPU"
            else:
                wrapper = get_wrapper(backbone)
                cfg = AdaptiveConfig(
                    tile_size=int(tile_size),
                    overlap=64,
                    tta_mode=tta_mode,
                    passes=n_passes,
                    use_guided_mask=use_guided_mask,
                    tau_low=float(tau_low),
                    tau_high=float(tau_high),
                )
                res = run_adaptive_pipeline(I, wrapper.infer, cfg=cfg)
                T = res["T_final"]
                R = res["R"]
                mask_M = res["mask_M"]
                if use_guided_mask:
                    mask_mean = round(float(mask_M.mean()), 4)
                    mask_url = _encode_png_data_url(_mask_to_colormap_rgb(mask_M))
                tiled = max(h, w) > int(tile_size)
                elapsed = time.perf_counter() - t0
                pass_tag = f" · {n_passes}p" if n_passes > 1 else ""
                gf_tag = " + GF" if use_guided_mask else ""
                hw_label = f"GPU{gf_tag} · {wrapper.display_name}{pass_tag}"

        I_u8 = to_uint8_rgb(I)
        T_u8 = to_uint8_rgb(T)
        R_disp = np.clip(R * (2.0 if boost_reflection else 1.0), 0.0, 1.0)
        R_u8 = to_uint8_rgb(R_disp)

        return {
            "width": int(w),
            "height": int(h),
            "method": mkey,
            "method_label": METHOD_META[mkey]["label"],
            "method_tag": METHOD_META[mkey]["tag"],
            "hardware": hw_label,
            "elapsed_ms": round(elapsed * 1000.0, 1),
            "tiled": tiled,
            "passes": n_passes if mkey == "adaptive" else 1,
            "mask_mean": mask_mean,
            "reflection_mean": round(float(R.mean()), 4),
            "input_url": _encode_png_data_url(I_u8),
            "t_url": _encode_png_data_url(T_u8),
            "r_url": _encode_png_data_url(R_u8),
            "mask_url": mask_url,
        }

    @app.post("/api/compare")
    async def compare_all(
        file: Optional[UploadFile] = File(default=None),
        example_id: Optional[str] = Form(default=None),
        adaptive_backbone: str = Form(default="rdnet"),
        passes: int = Form(default=2),
        use_guided_mask: bool = Form(default=False),
        tau_low: float = Form(default=0.01),
        tau_high: float = Form(default=0.06),
        tile_size: int = Form(default=1280),
        boost_reflection: bool = Form(default=True),
    ) -> Dict[str, Any]:
        I = await _load_input_rgb01(file, example_id)
        h, w, _ = I.shape
        if tau_high <= tau_low:
            tau_high = tau_low + 0.01
        n_passes = max(1, min(3, int(passes)))

        results: List[Dict[str, Any]] = []
        with _INFER_LOCK:
            T_rs, R_rs, dt_rs = separate_relative_smoothness(I)
            results.append({
                "key": "relative_smoothness",
                "label": "Relative Smoothness",
                "tag": "CVPR 2014",
                "device": "CPU",
                "elapsed_ms": round(dt_rs * 1000.0, 1),
                "t_url": _encode_png_data_url(to_uint8_rgb(T_rs)),
                "r_url": _encode_png_data_url(to_uint8_rgb(np.clip(R_rs * (2.0 if boost_reflection else 1.0), 0.0, 1.0))),
            })

            for mkey in ("dsrnet", "dsit", "rdnet"):
                wrapper = get_wrapper(mkey)
                t0 = time.perf_counter()
                T_m, R_m, _ = _run_dl_or_tiled(wrapper, I, int(tile_size))
                dt_ms = (time.perf_counter() - t0) * 1000.0
                results.append({
                    "key": mkey,
                    "label": METHOD_META[mkey]["label"],
                    "tag": METHOD_META[mkey]["tag"],
                    "device": "GPU" if DEVICE.type == "cuda" else "CPU",
                    "elapsed_ms": round(dt_ms, 1),
                    "t_url": _encode_png_data_url(to_uint8_rgb(T_m)),
                    "r_url": _encode_png_data_url(to_uint8_rgb(np.clip(R_m * (2.0 if boost_reflection else 1.0), 0.0, 1.0))),
                })

            best_w = get_wrapper(adaptive_backbone)
            cfg = AdaptiveConfig(
                tile_size=int(tile_size),
                overlap=64,
                tta_mode="hflip",
                passes=n_passes,
                use_guided_mask=use_guided_mask,
                tau_low=float(tau_low),
                tau_high=float(tau_high),
            )
            t0 = time.perf_counter()
            res_ours = run_adaptive_pipeline(I, best_w.infer, cfg=cfg)
            dt_ours = (time.perf_counter() - t0) * 1000.0
            results.append({
                "key": "adaptive",
                "label": f"Adaptive ({best_w.display_name} · {n_passes}p)",
                "tag": "Ours",
                "device": "GPU + GF" if use_guided_mask else "GPU",
                "elapsed_ms": round(dt_ours, 1),
                "t_url": _encode_png_data_url(to_uint8_rgb(res_ours["T_final"])),
                "r_url": _encode_png_data_url(to_uint8_rgb(np.clip(res_ours["R"] * (2.0 if boost_reflection else 1.0), 0.0, 1.0))),
            })

        return {
            "width": int(w),
            "height": int(h),
            "input_url": _encode_png_data_url(to_uint8_rgb(I)),
            "results": results,
        }

    @app.post("/api/clipboard-image")
    def grab_clipboard_image() -> Response:
        try:
            grabbed = ImageGrab.grabclipboard()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Không đọc được clipboard hệ thống: {exc}") from exc

        pil_img: Optional[Image.Image] = None
        filename = f"clipboard-{time.strftime('%H%M%S')}.png"

        if isinstance(grabbed, Image.Image):
            pil_img = grabbed
        elif isinstance(grabbed, list):
            for entry in grabbed:
                p = Path(str(entry))
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    try:
                        with Image.open(p) as opened:
                            pil_img = opened.copy()
                        filename = p.name
                        break
                    except Exception:
                        continue

        if pil_img is None:
            raise HTTPException(status_code=404, detail="Clipboard chưa có ảnh.")

        if pil_img.mode not in ("RGB", "RGBA"):
            pil_img = pil_img.convert("RGB")
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return Response(
            content=buf.getvalue(),
            media_type="image/png",
            headers={
                "X-Clipboard-Filename": quote(filename),
                "Cache-Control": "no-store",
            },
        )

    dist_dir = ROOT / "web" / "dist"
    if dist_dir.exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> Response:
            candidate = dist_dir / full_path
            if full_path and candidate.is_file():
                return FileResponse(candidate)
            index_file = dist_dir / "index.html"
            if index_file.exists():
                return HTMLResponse(
                    index_file.read_text(encoding="utf-8"),
                    headers={"Cache-Control": "no-store"},
                )
            raise HTTPException(status_code=404, detail="Không tìm thấy bản build UI.")

    return app
