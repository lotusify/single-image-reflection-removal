from __future__ import annotations

import argparse
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import requests
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]

ASSETS: List[Tuple[str, Path]] = [
    ("https://checkpoints.mingjia.li/dsr-25.8915.ckpt", ROOT / "checkpoints" / "dsr-25.8915.ckpt"),
    ("https://checkpoints.mingjia.li/dsit-26.6959.ckpt", ROOT / "checkpoints" / "dsit-26.6959.ckpt"),
    ("https://checkpoints.mingjia.li/rdnet-26.4849.ckpt", ROOT / "checkpoints" / "rdnet-26.4849.ckpt"),
    ("https://checkpoints.mingjia.li/sirs.zip", ROOT / "data" / "downloads" / "sirs.zip"),
]


def download_file(url: str, dst: Path, max_retries: int = 5, chunk_size: int = 4 * 1024 * 1024) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")

    session = requests.Session()
    head_resp = session.head(url, allow_redirects=True, timeout=30)
    head_resp.raise_for_status()
    expected_size = int(head_resp.headers.get("Content-Length", "0") or "0")

    if dst.exists() and expected_size > 0 and dst.stat().st_size == expected_size:
        print(f"[SKIP] {dst.relative_to(ROOT)} already complete ({expected_size / (1024**3):.2f} GB)")
        return

    for attempt in range(1, max_retries + 1):
        downloaded = tmp.stat().st_size if tmp.exists() else 0
        if expected_size > 0 and downloaded > expected_size:
            tmp.unlink(missing_ok=True)
            downloaded = 0

        headers = {"Range": f"bytes={downloaded}-"} if downloaded > 0 else {}
        mode = "ab" if downloaded > 0 else "wb"

        try:
            with session.get(url, headers=headers, stream=True, timeout=(30, 120)) as r:
                if r.status_code == 416 and expected_size > 0 and downloaded == expected_size:
                    tmp.replace(dst)
                    return
                if r.status_code == 200 and downloaded > 0:
                    # Server ignored Range; restart cleanly
                    downloaded = 0
                    mode = "wb"
                elif r.status_code not in (200, 206):
                    r.raise_for_status()

                total = expected_size if expected_size > 0 else int(r.headers.get("Content-Length", "0") or "0") + downloaded
                desc = f"{dst.name}"
                with open(tmp, mode) as f, tqdm(
                    total=total if total > 0 else None,
                    initial=downloaded,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=desc,
                    mininterval=1.0,
                ) as pbar:
                    for chunk in r.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))

            final_size = tmp.stat().st_size
            if expected_size > 0 and final_size != expected_size:
                raise RuntimeError(f"Size mismatch for {dst.name}: got {final_size}, expected {expected_size}")
            tmp.replace(dst)
            print(f"[OK] Downloaded {dst.relative_to(ROOT)} ({final_size / (1024**2):.1f} MB)")
            return
        except Exception as exc:
            print(f"[WARN] Attempt {attempt}/{max_retries} failed for {dst.name}: {exc}")
            if attempt == max_retries:
                raise
            time.sleep(3 * attempt)


def extract_test_datasets(zip_path: Path, out_root: Path) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Inspecting {zip_path.relative_to(ROOT)} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        # Normalize leading folder if archive wraps everything inside `sirs/`
        test_members = []
        for m in members:
            norm = m.filename.replace("\\", "/")
            if m.is_dir():
                continue
            if norm.startswith("sirs/test/") or "/test/" in norm or norm.startswith("test/"):
                test_members.append((m, norm))

        if not test_members:
            sample_names = [m.filename for m in members[:30]]
            raise RuntimeError(f"No test/ entries found in {zip_path}. First 30 entries: {sample_names}")

        # Determine relative path starting from `test/...`
        extracted = 0
        skipped = 0
        for m, norm in tqdm(test_members, desc="Extracting test sets", mininterval=1.0):
            idx = norm.find("test/")
            rel = norm[idx:]  # e.g. test/real20_420/...
            target = out_root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.stat().st_size == m.file_size:
                skipped += 1
                continue
            with zf.open(m, "r") as src, open(target, "wb") as dst:
                while True:
                    buf = src.read(1024 * 1024)
                    if not buf:
                        break
                    dst.write(buf)
            extracted += 1
        print(f"[OK] Test datasets ready at {out_root.relative_to(ROOT)} (extracted={extracted}, skipped={skipped})")


def summarize_test_datasets(sirs_root: Path) -> None:
    test_root = sirs_root / "test"
    if not test_root.exists():
        print(f"[ERROR] Missing {test_root}")
        return

    print("\n=== Extracted Test Datasets Summary ===")
    # Inspect folders up to depth 2
    candidates: List[Path] = []
    for p in sorted(test_root.iterdir()):
        if not p.is_dir():
            continue
        if (p / "blended").is_dir() or (p / "transmission_layer").is_dir():
            candidates.append(p)
        else:
            subdirs = [sub for sub in sorted(p.iterdir()) if sub.is_dir()]
            matched = False
            for sub in subdirs:
                if (sub / "blended").is_dir() or (sub / "transmission_layer").is_dir():
                    candidates.append(sub)
                    matched = True
            if not matched:
                candidates.append(p)

    for ds in candidates:
        rel = ds.relative_to(test_root)
        blended_dir = ds / "blended"
        trans_dir = ds / "transmission_layer"
        refl_dir = ds / "reflection_layer"
        if blended_dir.is_dir() and trans_dir.is_dir():
            imgs = sorted([f for f in blended_dir.iterdir() if f.is_file()])
            gt_imgs = sorted([f for f in trans_dir.iterdir() if f.is_file()])
            sizes = []
            for f in imgs:
                with Image.open(f) as im:
                    sizes.append((im.width, im.height))
            min_wh = min(sizes, key=lambda x: x[0] * x[1]) if sizes else (0, 0)
            max_wh = max(sizes, key=lambda x: x[0] * x[1]) if sizes else (0, 0)
            print(
                f"  - {str(rel):28s} | blended={len(imgs):3d}, gt={len(gt_imgs):3d}, "
                f"refl={'yes' if refl_dir.is_dir() else 'no':3s} | "
                f"min={min_wh[0]}x{min_wh[1]}, max={max_wh[0]}x{max_wh[1]}"
            )
        else:
            all_files = [f for f in ds.rglob("*") if f.is_file()]
            print(f"  - {str(rel):28s} | files={len(all_files)} (no blended/transmission_layer pair layout)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download XReflection checkpoints and extract test datasets.")
    parser.add_argument("--skip-download", action="store_true", help="Skip downloading and only extract/verify.")
    args = parser.parse_args()

    if not args.skip_download:
        for url, dst in ASSETS:
            download_file(url, dst)

    zip_path = ROOT / "data" / "downloads" / "sirs.zip"
    sirs_root = ROOT / "data" / "sirs"
    extract_test_datasets(zip_path, sirs_root)
    summarize_test_datasets(sirs_root)


if __name__ == "__main__":
    main()
