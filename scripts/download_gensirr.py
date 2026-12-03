"""
On-demand resumable downloader for Local Quantized GenSIRR (CVPR 2026).

Downloads:
1. `checkpoints/gensirr/GenSIRR.pt` (~22.6 GB, public repo `lime-j/GenSIRR`)
2. Precomputed prompt embeddings from `lime-j/GenSIRR/demo/` (tiny KB files)
3. Model architecture config JSONs (`transformer_config.json`, `vae_config.json`,
   `scheduler_config.json`) from Hugging Face (needs `HF_TOKEN` with Read access
   and accepted license on `black-forest-labs/FLUX.1-Kontext-dev`).
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.methods.gensirr_backend import GENSIRR_CONFIG_DIR, GENSIRR_DIR, get_hf_token


DEMO_RAW_BASE = "https://raw.githubusercontent.com/lime-j/GenSIRR/main/demo"
EMBED_FILES = ["prompt_embeds.pth", "pooled_prompt_embeds.pth", "text_ids.pth"]


def download_embeds() -> None:
    GENSIRR_DIR.mkdir(parents=True, exist_ok=True)
    for fn in EMBED_FILES:
        dst = GENSIRR_DIR / fn
        if dst.is_file() and dst.stat().st_size > 0:
            print(f"[SKIP] {dst.relative_to(ROOT)} already exists")
            continue
        url = f"{DEMO_RAW_BASE}/{fn}"
        print(f"[GET] {url}")
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        dst.write_bytes(r.content)
        print(f"[OK] Saved {dst.relative_to(ROOT)} ({len(r.content) / 1024:.1f} KB)")


def download_configs(token: str | None) -> None:
    GENSIRR_CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    # VAE config is public in lime-j/GenSIRR-vae
    vae_cfg = hf_hub_download(repo_id="lime-j/GenSIRR-vae", filename="config.json", token=token)
    shutil.copy2(vae_cfg, GENSIRR_CONFIG_DIR / "vae_config.json")
    print(f"[OK] Saved {(GENSIRR_CONFIG_DIR / 'vae_config.json').relative_to(ROOT)}")

    # Transformer & scheduler config JSONs (~2 KB each) from FLUX.1-Kontext-dev
    try:
        t_cfg = hf_hub_download(
            repo_id="black-forest-labs/FLUX.1-Kontext-dev",
            filename="transformer/config.json",
            token=token,
        )
        s_cfg = hf_hub_download(
            repo_id="black-forest-labs/FLUX.1-Kontext-dev",
            filename="scheduler/scheduler_config.json",
            token=token,
        )
        shutil.copy2(t_cfg, GENSIRR_CONFIG_DIR / "transformer_config.json")
        shutil.copy2(s_cfg, GENSIRR_CONFIG_DIR / "scheduler_config.json")
        print("[OK] Saved transformer_config.json and scheduler_config.json")
    except Exception as exc:
        print(
            "[WARN] Could not fetch FLUX.1-Kontext-dev config JSONs (gated repo). "
            "Make sure you accepted access at https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev "
            f"and set HF_TOKEN (Read). Error: {exc}"
        )
        raise


def download_checkpoint(token: str | None) -> None:
    GENSIRR_DIR.mkdir(parents=True, exist_ok=True)
    dst = GENSIRR_DIR / "GenSIRR.pt"
    if dst.is_file() and dst.stat().st_size > 20_000_000_000:
        print(f"[SKIP] {dst.relative_to(ROOT)} already complete ({dst.stat().st_size / 1024**3:.2f} GB)")
        return
    print("[INFO] Downloading lime-j/GenSIRR GenSIRR.pt (~22.6 GB, resumable)...")
    local_path = hf_hub_download(
        repo_id="lime-j/GenSIRR",
        filename="GenSIRR.pt",
        local_dir=str(GENSIRR_DIR),
        token=token,
    )
    print(f"[OK] GenSIRR checkpoint ready at: {local_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download local GenSIRR (~22.6 GB) weights and configs.")
    parser.add_argument("--hf-token", type=str, default=None, help="Hugging Face token (Read).")
    parser.add_argument("--configs-only", action="store_true", help="Only download tiny configs & prompt embeds.")
    args = parser.parse_args()

    token = get_hf_token(args.hf_token)
    download_embeds()
    download_configs(token)
    if not args.configs_only:
        download_checkpoint(token)
    print("\n[DONE] GenSIRR local assets ready.")


if __name__ == "__main__":
    main()
