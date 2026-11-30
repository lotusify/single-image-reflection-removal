"""
Unified single-image inference wrapper for XReflection models:
- DSRNet (ICCV 2023)
- DSIT   (NeurIPS 2024)
- RDNet  (CVPR 2025 / NTIRE 2025 Winner)
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from torchvision import models

# Ensure xreflection archs register into ARCH_REGISTRY
import xreflection.archs.dsrnet_arch  # noqa: F401
import xreflection.archs.dsit_arch as dsit_arch_mod
import xreflection.archs.rdnet_arch  # noqa: F401
from xreflection.archs.swin_det import SwinTransformer
from xreflection.losses.vgg import Vgg19
from xreflection.utils.registry import ARCH_REGISTRY


ROOT = Path(__file__).resolve().parents[2]
XREF_ROOT = ROOT / "third_party" / "XReflection"

MODEL_REGISTRY_MAP = {
    "dsrnet": {
        "display_name": "DSRNet",
        "config": XREF_ROOT / "options" / "train_dsrnet.yml",
        "checkpoint": ROOT / "checkpoints" / "dsr-25.8915.ckpt",
        "pad_multiple": 32,
    },
    "dsit": {
        "display_name": "DSIT",
        "config": XREF_ROOT / "options" / "train_dsit_w_nature.yml",
        "checkpoint": ROOT / "checkpoints" / "dsit-26.6959.ckpt",
        "pad_multiple": 32,
    },
    "rdnet": {
        "display_name": "RDNet",
        "config": XREF_ROOT / "options" / "train_rdnet.yml",
        "checkpoint": ROOT / "checkpoints" / "rdnet-26.4849.ckpt",
        "pad_multiple": 32,
    },
}


class _OfflineVgg19(nn.Module):
    """Exact structural twin of xreflection.losses.vgg.Vgg19 without downloading weights."""

    def __init__(self) -> None:
        super().__init__()
        self.vgg_pretrained_features = models.vgg19(weights=None).features
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, X: torch.Tensor, indices=None):
        if indices is None:
            indices = [2, 7, 12, 21, 30]
        out = []
        for i in range(indices[-1]):
            X = self.vgg_pretrained_features[i](X)
            if (i + 1) in indices:
                out.append(X)
        return out


def _build_dsit_without_aux_download(net_cfg: Dict) -> nn.Module:
    """Instantiate DSIT without requiring external swin_large_o365_finetune.pth when ckpt provides all weights."""
    orig_fn = dsit_arch_mod.swin_large_384_det

    def _no_load_swin(ckpt_path=None):
        if ckpt_path is not None:
            return orig_fn(ckpt_path)
        return SwinTransformer(
            pretrain_img_size=384,
            embed_dim=192,
            depths=[2, 2, 18, 2],
            num_heads=[6, 12, 24, 48],
            window_size=12,
            out_indices=[1, 2, 3],
            pretrained=None,
        )

    dsit_arch_mod.swin_large_384_det = _no_load_swin
    try:
        cfg = copy.deepcopy(net_cfg)
        cfg["pretrained_models"] = {}
        arch_type = cfg.pop("type")
        return ARCH_REGISTRY.get(arch_type)(**cfg)
    finally:
        dsit_arch_mod.swin_large_384_det = orig_fn


def _extract_sub_state_dict(state_dict: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
    plen = len(prefix)
    return {k[plen:]: v for k, v in state_dict.items() if k.startswith(prefix)}


class XReflectionModelWrapper:
    """Loads a pretrained XReflection model and provides clean single-image RGB inference."""

    def __init__(
        self,
        model_name: str,
        device: Optional[torch.device] = None,
        checkpoint_path: Optional[Path] = None,
        config_path: Optional[Path] = None,
    ) -> None:
        key = model_name.lower().strip()
        if key not in MODEL_REGISTRY_MAP:
            raise ValueError(f"Unknown model '{model_name}'. Expected one of {list(MODEL_REGISTRY_MAP.keys())}")

        self.model_key = key
        meta = MODEL_REGISTRY_MAP[key]
        self.display_name: str = meta["display_name"]
        self.pad_multiple: int = int(meta["pad_multiple"])
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        cfg_path = Path(config_path) if config_path else Path(meta["config"])
        ckpt_path = Path(checkpoint_path) if checkpoint_path else Path(meta["checkpoint"])

        t0 = time.perf_counter()
        with open(cfg_path, "r", encoding="utf-8") as f:
            opt = yaml.safe_load(f)

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        net_g_sd = _extract_sub_state_dict(state_dict, "net_g.")
        if not net_g_sd:
            net_g_sd = state_dict

        net_cfg = copy.deepcopy(opt["network_g"])
        if key == "dsit":
            self.net_g = _build_dsit_without_aux_download(net_cfg)
        else:
            if "pretrained_models" in net_cfg:
                net_cfg["pretrained_models"] = {}
            arch_type = net_cfg.pop("type")
            self.net_g = ARCH_REGISTRY.get(arch_type)(**net_cfg)

        self.net_g.load_state_dict(net_g_sd, strict=True)
        self.net_g.to(self.device)
        self.net_g.eval()

        self.vgg: Optional[nn.Module] = None
        if key == "dsrnet":
            vgg_sd = _extract_sub_state_dict(state_dict, "vgg.")
            if vgg_sd:
                self.vgg = _OfflineVgg19()
                self.vgg.load_state_dict(vgg_sd, strict=True)
            else:
                self.vgg = Vgg19()
            self.vgg.to(self.device)
            self.vgg.eval()

        self.load_time_sec = time.perf_counter() - t0

    def _pad_to_multiple(self, tensor: torch.Tensor, multiple: int) -> Tuple[torch.Tensor, int, int]:
        _, _, h, w = tensor.shape
        pad_h = (multiple - h % multiple) % multiple
        pad_w = (multiple - w % multiple) % multiple
        if pad_h == 0 and pad_w == 0:
            return tensor, h, w
        mode = "reflect" if (h > pad_h and w > pad_w) else "replicate"
        padded = F.pad(tensor, (0, pad_w, 0, pad_h), mode=mode)
        return padded, h, w

    def infer(
        self,
        img_rgb: np.ndarray,
        align_resize_eval: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run single-image reflection removal.

        Args:
            img_rgb: RGB float32 [0, 1] or uint8 [0, 255], shape (H, W, 3).
            align_resize_eval: If True, resize to floor multiple of 32 (matching DSRTestDataset
                for reference cross-check). Default False uses lossless reflect-padding and
                crops back to exact (H, W).

        Returns:
            (T_rgb, R_rgb) as float32 arrays in [0, 1], shape (H, W, 3).
        """
        if img_rgb.dtype == np.uint8:
            arr = img_rgb.astype(np.float32) / 255.0
        else:
            arr = np.clip(img_rgb.astype(np.float32), 0.0, 1.0)

        orig_h, orig_w, _ = arr.shape
        if align_resize_eval:
            ah = (orig_h // self.pad_multiple) * self.pad_multiple
            aw = (orig_w // self.pad_multiple) * self.pad_multiple
            pil_in = Image.fromarray(np.round(arr * 255.0).astype(np.uint8)).resize((aw, ah))
            arr_in = np.asarray(pil_in, dtype=np.float32) / 255.0
        else:
            arr_in = arr

        inp = torch.from_numpy(arr_in).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32)
        inp_pad, h_in, w_in = self._pad_to_multiple(inp, self.pad_multiple)

        with torch.no_grad():
            if self.model_key == "dsrnet":
                assert self.vgg is not None
                t_out, r_out, _ = self.net_g(inp_pad, self.vgg(inp_pad))
            elif self.model_key == "dsit":
                t_out, r_out, _ = self.net_g(inp_pad)
            elif self.model_key == "rdnet":
                _, x_img_out = self.net_g(inp_pad)
                last = x_img_out[-1]
                t_out, r_out = last[:, :3, ...], last[:, 3:, ...]
            else:
                raise RuntimeError(f"Unsupported model key: {self.model_key}")

        t_out = t_out[..., :h_in, :w_in].clamp(0.0, 1.0)
        r_out = r_out[..., :h_in, :w_in].clamp(0.0, 1.0)

        t_np = t_out.squeeze(0).permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
        r_np = r_out.squeeze(0).permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)

        if align_resize_eval and (h_in != orig_h or w_in != orig_w):
            t_np = np.asarray(
                Image.fromarray(np.round(t_np * 255.0).astype(np.uint8)).resize((orig_w, orig_h), Image.BILINEAR),
                dtype=np.float32,
            ) / 255.0
            r_np = np.asarray(
                Image.fromarray(np.round(r_np * 255.0).astype(np.uint8)).resize((orig_w, orig_h), Image.BILINEAR),
                dtype=np.float32,
            ) / 255.0

        return t_np, r_np
