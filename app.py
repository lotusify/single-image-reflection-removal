"""
Local Web Studio entrypoint for Single Image Reflection Removal (SIRR).
Serves the FastAPI inference backend and the built React + shadcn/ui interface.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.server import create_app

fastapi_app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch GlareOff web UI.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    dist_index = ROOT / "web" / "dist" / "index.html"
    if not dist_index.exists():
        print("[WARN] web/dist/ chưa được build. Chạy `npm run build` trong thư mục web/ trước.")
    print(f"[INFO] GlareOff đang chạy tại http://{args.host}:{args.port}")
    uvicorn.run(fastapi_app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
