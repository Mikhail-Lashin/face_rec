"""Enroll known people from photos in data/known/ into data/faces_db.npz."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from face_rec.config import REPO_DIR, VisionConfig
from face_rec.vision import FaceDatabase, FaceVisionPipeline, l2_normalize

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("enroll")

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _imread_unicode(path: Path) -> np.ndarray | None:
    """Read an image safely on Windows even when the path contains non-ASCII characters."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size > 0 else None


def _collect_person_images(known_dir: Path) -> dict[str, list[Path]]:
    """Collect {person_name: [image_paths]} from subfolders or top-level image files."""
    people: dict[str, list[Path]] = {}
    if not known_dir.exists():
        return people

    for item in sorted(known_dir.iterdir()):
        if item.is_dir():
            imgs = sorted(p for p in item.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS)
            if imgs:
                people[item.name] = imgs
        elif item.is_file() and item.suffix.lower() in _IMAGE_EXTS:
            people.setdefault(item.stem, []).append(item)
    return people


def enroll_directory(known_dir: Path, output_db: Path, min_conf: float = 0.60, models_dir: Path | None = None) -> tuple[int, int]:
    """Extract SFace embeddings for all photos in known_dir and save to output_db (.npz)."""
    known_dir.mkdir(parents=True, exist_ok=True)
    people = _collect_person_images(known_dir)
    if not people:
        logger.warning("No photos found in %s. Add subfolders like %s/<Name>/*.jpg", known_dir, known_dir)
        return 0, 0

    cfg = VisionConfig(
        models_dir=models_dir or (REPO_DIR / "models"),
        faces_db_path=output_db,
        auto_download=True,
        detector_score_threshold=min_conf,
        min_confidence=min_conf,
        min_face_size_px=20.0,
    )
    vision = FaceVisionPipeline(cfg)

    names: list[str] = []
    embeddings: list[np.ndarray] = []

    for person, paths in people.items():
        person_count = 0
        for img_path in paths:
            img = _imread_unicode(img_path)
            if img is None:
                logger.warning("Failed to read image: %s", img_path)
                continue

            batch = vision.detect(img)
            if not batch.accepted:
                logger.warning("No face detected in %s (skipped)", img_path.name)
                continue
            if len(batch.accepted) > 1:
                logger.info("Multiple faces in %s; using the largest/most confident one.", img_path.name)

            best_det = max(batch.accepted, key=lambda d: d.bbox[2] * d.bbox[3] * d.confidence)
            emb = l2_normalize(vision.extract_embedding(img, best_det))
            names.append(person)
            embeddings.append(emb)
            person_count += 1

        logger.info("Enrolled %s: %d/%d photo(s)", person, person_count, len(paths))

    if not embeddings:
        logger.warning("No valid face embeddings extracted. %s was not updated.", output_db)
        return len(people), 0

    output_db.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_db,
        names=np.asarray(names, dtype=str),
        embeddings=np.vstack(embeddings).astype(np.float32),
    )
    db = FaceDatabase(output_db)
    logger.info("Saved %d embedding(s) for %d person(s) -> %s", len(db.names), len(set(db.names)), output_db)
    return len(set(db.names)), len(db.names)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build data/faces_db.npz from photos in data/known/")
    p.add_argument("--known-dir", type=Path, default=REPO_DIR / "data" / "known", help="Folder with <Name>/*.jpg")
    p.add_argument("--output", type=Path, default=REPO_DIR / "data" / "faces_db.npz", help="Output .npz database path")
    p.add_argument("--models-dir", type=Path, default=REPO_DIR / "models", help="Models directory")
    p.add_argument("--min-conf", type=float, default=0.60, help="Minimum face detection confidence (default: 0.60)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    enroll_directory(args.known_dir, args.output, args.min_conf, args.models_dir)


if __name__ == "__main__":
    main()
