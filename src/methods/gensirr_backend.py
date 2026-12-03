"""
Optional Generative SIRR Backend: GenSIRR (CVPR 2026, FLUX.1-Kontext-dev).

Supports two selectable execution modes:
1. `hf_space`: Calls official Hugging Face Space `lime-j/GenSIRR` via `gradio_client`
   (zero local model download; optional user `HF_TOKEN` for reliable quota/access).
2. `local_quantized`: Runs GenSIRR locally on 16 GB VRAM (RTX 5060 Ti) using
   `diffusers` + `optimum-quanto` (INT4 ~6.5 GB VRAM or FP8 ~12 GB VRAM) with
   precomputed prompt embeddings (no T5/CLIP text encoders required).
"""

from __future__ import annotations

import gc
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from dotenv import dotenv_values, set_key, unset_key
from PIL import Image

from src.eval.metrics import to_uint8_rgb

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / ".env"
GENSIRR_DIR = ROOT / "checkpoints" / "gensirr"
GENSIRR_CKPT = GENSIRR_DIR / "GenSIRR.pt"
GENSIRR_CONFIG_DIR = GENSIRR_DIR / "configs"
HF_SPACE_REPO = "lime-j/GenSIRR"


def get_hf_token(override: Optional[str] = None) -> Optional[str]:
    """Resolve HF token from explicit override -> process env -> gitignored .env."""
    if override and override.strip():
        return override.strip()
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if env_tok and env_tok.strip():
        return env_tok.strip()
    if ENV_FILE.exists():
        vals = dotenv_values(ENV_FILE)
        tok = vals.get("HF_TOKEN") or vals.get("HUGGINGFACE_HUB_TOKEN")
        if tok and tok.strip():
            return tok.strip()
    return None


def _mask_token(tok: Optional[str]) -> Optional[str]:
    if not tok:
        return None
    if len(tok) <= 8:
        return "*" * len(tok)
    return f"{tok[:4]}...{tok[-4:]}"


def save_hf_token(token: str) -> None:
    clean = token.strip()
    if not clean:
        clear_hf_token()
        return
    if not ENV_FILE.exists():
        ENV_FILE.write_text("", encoding="utf-8")
    set_key(str(ENV_FILE), "HF_TOKEN", clean)
    os.environ["HF_TOKEN"] = clean


def clear_hf_token() -> None:
    if ENV_FILE.exists():
        unset_key(str(ENV_FILE), "HF_TOKEN")
    os.environ.pop("HF_TOKEN", None)


def _check_local_deps() -> bool:
    try:
        import diffusers  # noqa: F401
        import optimum.quanto  # noqa: F401
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


def get_gensirr_status() -> Dict[str, Any]:
    tok = get_hf_token()
    ckpt_exists = GENSIRR_CKPT.is_file() and GENSIRR_CKPT.stat().st_size > 1_000_000_000
    configs_ready = all(
        (GENSIRR_CONFIG_DIR / fn).is_file()
        for fn in ("transformer_config.json", "vae_config.json", "scheduler_config.json")
    )
    embeds_ready = all(
        (GENSIRR_DIR / fn).is_file()
        for fn in ("prompt_embeds.pth", "pooled_prompt_embeds.pth", "text_ids.pth")
    )
    return {
        "hf_token_configured": bool(tok),
        "hf_token_masked": _mask_token(tok),
        "hf_space_repo": HF_SPACE_REPO,
        "local_deps_installed": _check_local_deps(),
        "local_ckpt_path": str(GENSIRR_CKPT.relative_to(ROOT)),
        "local_ckpt_exists": ckpt_exists,
        "local_configs_ready": configs_ready,
        "local_embeds_ready": embeds_ready,
        "local_ready": ckpt_exists and configs_ready and embeds_ready,
        "estimated_download_gb": 22.6,
        "download_command": r".\.venv\Scripts\python.exe scripts\download_gensirr.py",
    }


def run_gensirr_hf_space(
    img_rgb: np.ndarray,
    steps: int = 28,
    seed: int = 42,
    hf_token: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Call official Hugging Face Space `lime-j/GenSIRR` via gradio_client."""
    from gradio_client import Client, handle_file

    I = np.clip(img_rgb.astype(np.float32), 0.0, 1.0)
    h, w, _ = I.shape
    token = get_hf_token(hf_token)

    tmp_in = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp_in = Path(tf.name)
        Image.fromarray(to_uint8_rgb(I)).save(tmp_in, format="PNG")

        t0 = time.perf_counter()
        try:
            client = Client(HF_SPACE_REPO, token=token, verbose=False)
        except Exception as exc:
            raise RuntimeError(
                f"Không kết nối được Hugging Face Space '{HF_SPACE_REPO}' "
                f"(có thể Space đang sleep hoặc quá thời gian chờ). Chi tiết: {exc}"
            ) from exc

        result = None
        last_err: Optional[Exception] = None
        # Official demo/app.py exposes infer(input_image, seed, randomize_seed, steps)
        for call_kwargs in (
            {"api_name": "/infer"},
            {"fn_index": 0},
        ):
            try:
                result = client.predict(
                    handle_file(str(tmp_in)),
                    int(seed),
                    False,
                    int(max(1, min(30, steps))),
                    **call_kwargs,
                )
                break
            except Exception as exc:
                last_err = exc

        if result is None:
            raise RuntimeError(
                f"Gọi API Hugging Face Space '{HF_SPACE_REPO}' thất bại "
                f"(kiểm tra HF Token quyền Read hoặc hạn mức ZeroGPU). Chi tiết: {last_err}"
            )

        out_path = result[0] if isinstance(result, (list, tuple)) else result
        if isinstance(out_path, dict):
            out_path = out_path.get("path") or out_path.get("url")
        if not out_path or not Path(str(out_path)).exists():
            raise RuntimeError(f"HF Space trả về định dạng ảnh không hợp lệ: {result}")

        out_bgr = cv2.imread(str(out_path), cv2.IMREAD_COLOR)
        if out_bgr is None:
            raise RuntimeError("Không đọc được ảnh kết quả từ HF Space.")
        out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if out_rgb.shape[:2] != (h, w):
            out_rgb = cv2.resize(out_rgb, (w, h), interpolation=cv2.INTER_LANCZOS4)
        T = np.clip(out_rgb, 0.0, 1.0).astype(np.float32)
        R = np.clip(I - T, 0.0, 1.0).astype(np.float32)
        elapsed = time.perf_counter() - t0
        return T, R, {"backend": "hf_space", "elapsed_sec": elapsed, "steps": int(steps)}
    finally:
        if tmp_in is not None:
            tmp_in.unlink(missing_ok=True)


def _calculate_shift(
    image_seq_len: int,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
) -> float:
    return base_shift + (max_shift - base_shift) * (image_seq_len - base_seq_len) / (
        max_seq_len - base_seq_len
    )


def _prepare_latent_image_ids(height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    ids = torch.zeros(height, width, 3, device=device, dtype=dtype)
    ids[..., 1] = ids[..., 1] + torch.arange(height, device=device, dtype=dtype)[:, None]
    ids[..., 2] = ids[..., 2] + torch.arange(width, device=device, dtype=dtype)[None, :]
    return ids.reshape(height * width, 3)


def _pack_latents(latents: torch.Tensor, batch_size: int, channels: int, height: int, width: int) -> torch.Tensor:
    latents = latents.view(batch_size, channels, height // 2, 2, width // 2, 2)
    latents = latents.permute(0, 2, 4, 1, 3, 5)
    return latents.reshape(batch_size, (height // 2) * (width // 2), channels * 4)


def _unpack_latents(latents: torch.Tensor, height: int, width: int, vae_scale_factor: int) -> torch.Tensor:
    h = 2 * (int(height) // (vae_scale_factor * 2))
    w = 2 * (int(width) // (vae_scale_factor * 2))
    b, _, c = latents.shape
    latents = latents.view(b, h // 2, w // 2, c // 4, 2, 2)
    latents = latents.permute(0, 3, 1, 4, 2, 5)
    return latents.reshape(b, c // 4, h, w)


class GenSIRRLocalQuantized:
    """
    Quantized local runner for GenSIRR (FLUX.1-Kontext-dev) fitting comfortably
    within 16 GB VRAM via optimum-quanto INT4 (~6.5 GB) or FP8 (~12 GB).
    """

    def __init__(self, quant: str = "int4", device: Optional[torch.device] = None) -> None:
        self.quant = quant.lower().strip()
        if self.quant not in ("int4", "fp8"):
            raise ValueError(f"Unsupported quantization '{quant}'. Use 'int4' or 'fp8'.")
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        status = get_gensirr_status()
        if not status["local_ready"]:
            raise FileNotFoundError(
                "Chưa tải đủ checkpoint/config cho GenSIRR Local (~22.6 GB). "
                "Hãy chạy lệnh: .\\.venv\\Scripts\\python.exe scripts\\download_gensirr.py "
                "(hoặc chuyển sang chế độ 'HF Space API')."
            )

        from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, FluxTransformer2DModel
        from optimum.quanto import freeze, qfloat8, qint4, quantize

        t_cfg = json.loads((GENSIRR_CONFIG_DIR / "transformer_config.json").read_text(encoding="utf-8"))
        v_cfg = json.loads((GENSIRR_CONFIG_DIR / "vae_config.json").read_text(encoding="utf-8"))
        s_cfg = json.loads((GENSIRR_CONFIG_DIR / "scheduler_config.json").read_text(encoding="utf-8"))

        self.transformer = FluxTransformer2DModel.from_config(t_cfg).to(dtype=torch.bfloat16)
        self.vae = AutoencoderKL.from_config(v_cfg).to(dtype=torch.bfloat16)
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_config(s_cfg)
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)

        raw = torch.load(GENSIRR_CKPT, map_location="cpu", mmap=True, weights_only=False)
        module_sd = raw.get("module", raw)

        trans_sd = {}
        vae_sd = {}
        for k, v in module_sd.items():
            clean_k = k[len("net_g."):] if k.startswith("net_g.") else k
            if clean_k.startswith("transformer."):
                trans_sd[clean_k[len("transformer."):]] = v
            elif clean_k.startswith("vae."):
                vae_sd[clean_k[len("vae."):]] = v

        self.transformer.load_state_dict(trans_sd, strict=True, assign=True)
        self.vae.load_state_dict(vae_sd, strict=True, assign=True)

        self.prompt_embeds = torch.load(GENSIRR_DIR / "prompt_embeds.pth", map_location="cpu", weights_only=False)
        self.pooled_prompt_embeds = torch.load(
            GENSIRR_DIR / "pooled_prompt_embeds.pth", map_location="cpu", weights_only=False
        )
        self.text_ids = torch.load(GENSIRR_DIR / "text_ids.pth", map_location="cpu", weights_only=False)

        del raw, module_sd, trans_sd, vae_sd
        gc.collect()

        qweight = qint4 if self.quant == "int4" else qfloat8
        quantize(self.transformer, weights=qweight)
        freeze(self.transformer)

        self.transformer.eval().to(self.device)
        self.vae.eval().to(self.device)
        self.prompt_embeds = self.prompt_embeds.to(device=self.device, dtype=torch.bfloat16)
        self.pooled_prompt_embeds = self.pooled_prompt_embeds.to(device=self.device, dtype=torch.bfloat16)
        self.text_ids = self.text_ids.to(device=self.device, dtype=torch.bfloat16)

    def unload(self) -> None:
        del self.transformer
        del self.vae
        del self.prompt_embeds
        del self.pooled_prompt_embeds
        del self.text_ids
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def infer(
        self,
        img_rgb: np.ndarray,
        steps: int = 20,
        seed: int = 42,
        short_side: int = 512,
        guidance_scale: float = 3.5,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        t0 = time.perf_counter()
        I = np.clip(img_rgb.astype(np.float32), 0.0, 1.0)
        orig_h, orig_w, _ = I.shape

        # Match GenSIRR demo scaling (short side = 512, divisible by 16)
        if orig_w < orig_h:
            nw = short_side
            nh = int(round(short_side * orig_h / float(orig_w)))
        else:
            nh = short_side
            nw = int(round(short_side * orig_w / float(orig_h)))

        img_rs = cv2.resize(I, (nw, nh), interpolation=cv2.INTER_AREA)
        ten = torch.from_numpy(img_rs).permute(2, 0, 1).unsqueeze(0)  # [1, 3, nh, nw] in [0, 1]
        pad_h = (16 - nh % 16) % 16
        pad_w = (16 - nw % 16) % 16
        if pad_h > 0 or pad_w > 0:
            ten = F.pad(ten, (0, pad_w, 0, pad_h), mode="reflect")
        _, _, ph, pw = ten.shape

        # Preprocess [0, 1] -> [-1, 1]
        x_in = (ten.to(self.device, dtype=torch.bfloat16) * 2.0) - 1.0
        img_lat = self.vae.encode(x_in).latent_dist.mode()
        img_lat = (img_lat - self.vae.config.shift_factor) * self.vae.config.scaling_factor

        num_channels = self.transformer.config.in_channels // 4
        lh, lw = img_lat.shape[2], img_lat.shape[3]
        image_latents = _pack_latents(img_lat, 1, num_channels, lh, lw)
        image_ids = _prepare_latent_image_ids(lh // 2, lw // 2, self.device, torch.bfloat16)
        image_ids[..., 0] = 1

        latent_ids = _prepare_latent_image_ids(lh // 2, lw // 2, self.device, torch.bfloat16)
        all_ids = torch.cat([latent_ids, image_ids], dim=0)

        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        latents = torch.randn((1, num_channels, lh, lw), generator=gen, device=self.device, dtype=torch.bfloat16)
        latents = _pack_latents(latents, 1, num_channels, lh, lw)

        mu = _calculate_shift(
            latents.shape[1],
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 1.15),
        )
        self.scheduler.set_timesteps(num_inference_steps=int(max(1, min(30, steps))), device=self.device, mu=mu)
        timesteps = self.scheduler.timesteps

        guidance = (
            torch.full((1,), float(guidance_scale), device=self.device, dtype=torch.bfloat16)
            if self.transformer.config.guidance_embeds
            else None
        )

        for t in timesteps:
            latent_model_input = torch.cat([latents, image_latents], dim=1)
            noise_pred = self.transformer(
                hidden_states=latent_model_input,
                timestep=t.expand(1).to(torch.bfloat16) / 1000.0,
                guidance=guidance,
                pooled_projections=self.pooled_prompt_embeds,
                encoder_hidden_states=self.prompt_embeds,
                txt_ids=self.text_ids,
                img_ids=all_ids,
                return_dict=False,
            )[0][:, : latents.size(1)]
            latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

        latents = _unpack_latents(latents, ph, pw, self.vae_scale_factor)
        latents = (latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
        decoded = self.vae.decode(latents, return_dict=False)[0]
        decoded = ((decoded + 1.0) / 2.0).clamp(0.0, 1.0)[..., :nh, :nw]

        out_np = decoded.squeeze(0).permute(1, 2, 0).float().cpu().numpy()
        if out_np.shape[:2] != (orig_h, orig_w):
            out_np = cv2.resize(out_np, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
        T = np.clip(out_np, 0.0, 1.0).astype(np.float32)
        R = np.clip(I - T, 0.0, 1.0).astype(np.float32)
        elapsed = time.perf_counter() - t0
        return T, R, {"backend": f"local_{self.quant}", "elapsed_sec": elapsed, "steps": int(steps)}


_LOCAL_GENSIRR: Optional[GenSIRRLocalQuantized] = None


def unload_local_gensirr() -> None:
    global _LOCAL_GENSIRR
    if _LOCAL_GENSIRR is not None:
        _LOCAL_GENSIRR.unload()
        _LOCAL_GENSIRR = None


def run_gensirr_local(
    img_rgb: np.ndarray,
    steps: int = 20,
    seed: int = 42,
    quant: str = "int4",
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    global _LOCAL_GENSIRR
    q = quant.lower().strip()
    if _LOCAL_GENSIRR is None or _LOCAL_GENSIRR.quant != q:
        unload_local_gensirr()
        _LOCAL_GENSIRR = GenSIRRLocalQuantized(quant=q, device=device)
    return _LOCAL_GENSIRR.infer(img_rgb, steps=steps, seed=seed)
