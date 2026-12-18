"""Download official YuNet and SFace ONNX weights from opencv/opencv_zoo into models/."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from face_rec.config import (
    REPO_DIR,
    SFACE_MODEL,
    SFACE_URL,
    YUNET_2022_URL,
    YUNET_2023_URL,
    YUNET_MODEL_454,
    YUNET_MODEL_NEW,
    VisionConfig,
)
from face_rec.vision import _download_file, ensure_models

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("download_models")


def download_models(models_dir: Path, include_legacy_454: bool = False) -> None:
    cfg = VisionConfig(models_dir=models_dir, auto_download=True)
    yunet, sface = ensure_models(cfg)
    logger.info("Ready: %s, %s", yunet.name, sface.name)
    if include_legacy_454:
        for name, url in ((YUNET_MODEL_454, YUNET_2022_URL), (YUNET_MODEL_NEW, YUNET_2023_URL), (SFACE_MODEL, SFACE_URL)):
            dst = models_dir / name
            if not dst.exists():
                _download_file(url, dst)
        logger.info("All 2022mar + 2023mar + SFace models ready in %s", models_dir)


def main() -> None:
    p = argparse.ArgumentParser(description="Download YuNet + SFace ONNX weights")
    p.add_argument("--models-dir", type=Path, default=REPO_DIR / "models")
    p.add_argument("--all", action="store_true", help="Download both 2023mar and 2022mar (OpenCV 4.5.4 compat) YuNet")
    args = p.parse_args()
    download_models(args.models_dir, include_legacy_454=args.all)


if __name__ == "__main__":
    main()
