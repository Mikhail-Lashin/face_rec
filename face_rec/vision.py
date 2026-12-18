"""Vision pipeline: model resolution/download, face detection, embedding extraction, and DB lookup.

YuNet + SFace are isolated behind FaceModelBackend so swapping to InsightFace
(SCRFD + MobileFaceNet) requires implementing only one backend class.
"""

from __future__ import annotations

import logging
import math
import shutil
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import SFACE_MODEL, SFACE_URL, YUNET_2022_URL, YUNET_2023_URL, YUNET_MODEL_454, YUNET_MODEL_NEW, VisionConfig

logger = logging.getLogger(__name__)
_MIN_MODEL_BYTES = 100_000


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return an L2-normalized float32 1D vector."""
    flat = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(flat))
    return flat / norm if norm > 1e-12 else flat


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return cosine similarity in [-1, 1] between two 1D vectors."""
    return float(np.dot(l2_normalize(a), l2_normalize(b)))


def _cv_version_tuple() -> tuple[int, int]:
    parts = cv2.__version__.split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return (4, 8)


def _download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    logger.info("Downloading %s", url)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "face-rec/0.2"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out)
        if tmp.stat().st_size < _MIN_MODEL_BYTES:
            raise RuntimeError(f"Downloaded {dst.name} is unexpectedly small.")
        tmp.replace(dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _resolve_model(models_dir: Path, candidates: tuple[tuple[str, str], ...], auto_download: bool) -> Path:
    for filename, _ in candidates:
        for candidate in (models_dir / filename, models_dir.parent / filename):
            if candidate.is_file() and candidate.stat().st_size >= _MIN_MODEL_BYTES:
                return candidate
    if auto_download:
        filename, url = candidates[0]
        dst = models_dir / filename
        _download_file(url, dst)
        return dst
    expected = ", ".join(name for name, _ in candidates)
    raise FileNotFoundError(
        f"Model ({expected}) not found in {models_dir}. "
        f"Run `python -m tools.download_models` or set VisionConfig(auto_download=True)."
    )


def ensure_models(config: VisionConfig) -> tuple[Path, Path]:
    """Resolve (and optionally download) YuNet and SFace ONNX weights compatible with installed OpenCV."""
    if _cv_version_tuple() < (4, 8):
        yunet_candidates: tuple[tuple[str, str], ...] = ((YUNET_MODEL_454, YUNET_2022_URL),)
    else:
        yunet_candidates = (
            (Path(config.yunet_url).name, config.yunet_url),
            (YUNET_MODEL_NEW, YUNET_2023_URL),
            (YUNET_MODEL_454, YUNET_2022_URL),
        )
    sface_candidates = ((Path(config.sface_url).name, config.sface_url), (SFACE_MODEL, SFACE_URL))
    yunet_path = _resolve_model(config.models_dir, yunet_candidates, config.auto_download)
    sface_path = _resolve_model(config.models_dir, sface_candidates, config.auto_download)
    return yunet_path, sface_path


@dataclass(slots=True)
class FaceDetection:
    bbox: tuple[float, float, float, float]
    confidence: float
    landmarks: np.ndarray  # (5, 2): right_eye, left_eye, nose, mouth_right, mouth_left
    face_center: tuple[float, float]
    distance_proxy_px: float
    is_frontal: bool
    backend_payload: np.ndarray | None = None


@dataclass(slots=True)
class RejectedDetection:
    bbox: tuple[float, float, float, float]
    confidence: float
    reason: str
    detection: FaceDetection | None = None


@dataclass(slots=True)
class DetectionBatch:
    accepted: list[FaceDetection]
    rejected: list[RejectedDetection]


class FaceModelBackend(ABC):
    """Swappable face detector + recognizer backend."""

    @abstractmethod
    def detect_raw(
        self, frame_bgr: np.ndarray
    ) -> list[tuple[tuple[float, float, float, float], float, np.ndarray, np.ndarray | None]]: ...

    @abstractmethod
    def extract_embedding(self, frame_bgr: np.ndarray, detection: FaceDetection) -> np.ndarray: ...


class YuNetSFaceBackend(FaceModelBackend):
    """OpenCV Zoo YuNet (cv2.FaceDetectorYN) + SFace (cv2.FaceRecognizerSF)."""

    def __init__(self, config: VisionConfig) -> None:
        if not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2, "FaceRecognizerSF"):
            raise RuntimeError("OpenCV >= 4.5.4 with FaceDetectorYN and FaceRecognizerSF is required.")
        yunet_path, sface_path = ensure_models(config)
        self._input_size = (320, 320)
        self._detector = cv2.FaceDetectorYN.create(
            str(yunet_path), "", self._input_size,
            config.detector_score_threshold, config.detector_nms_threshold, config.detector_top_k,
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")

    def detect_raw(
        self, frame_bgr: np.ndarray
    ) -> list[tuple[tuple[float, float, float, float], float, np.ndarray, np.ndarray | None]]:
        h, w = frame_bgr.shape[:2]
        if (w, h) != self._input_size:
            self._detector.setInputSize((w, h))
            self._input_size = (w, h)
        _, faces = self._detector.detect(frame_bgr)
        if faces is None or len(faces) == 0:
            return []
        return [
            (
                (float(r[0]), float(r[1]), float(r[2]), float(r[3])),
                float(r[14]),
                r[4:14].reshape(5, 2).astype(np.float32, copy=True),
                r.astype(np.float32, copy=True),
            )
            for r in faces
        ]

    def extract_embedding(self, frame_bgr: np.ndarray, detection: FaceDetection) -> np.ndarray:
        if detection.backend_payload is None:
            raise ValueError("YuNetSFaceBackend requires raw YuNet row in backend_payload.")
        aligned = self._recognizer.alignCrop(frame_bgr, detection.backend_payload)
        return l2_normalize(self._recognizer.feature(aligned))


class FaceDatabase:
    """In-memory known-face gallery loaded from faces_db.npz."""

    def __init__(self, db_path: Path | None) -> None:
        self._db_path = db_path
        self.names: list[str] = []
        self.embeddings = np.empty((0, 128), dtype=np.float32)
        self.reload()

    def reload(self) -> None:
        if self._db_path is None or not self._db_path.exists():
            self.names, self.embeddings = [], np.empty((0, 128), dtype=np.float32)
            return
        with np.load(self._db_path, allow_pickle=False) as data:
            if "names" in data and "embeddings" in data:
                names = [str(n) for n in data["names"].tolist()]
                embs = np.asarray(data["embeddings"], dtype=np.float32)
            else:
                names, rows = [], []
                for key in data.files:
                    arr = np.atleast_2d(np.asarray(data[key], dtype=np.float32))
                    names.extend([str(key)] * len(arr))
                    rows.append(arr)
                embs = np.vstack(rows) if rows else np.empty((0, 128), dtype=np.float32)
        if embs.size > 0:
            embs = np.atleast_2d(embs)
            embs = embs / np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-12)
        else:
            embs = np.empty((0, 128), dtype=np.float32)
        self.names, self.embeddings = names, embs
        logger.info("Loaded %d known embeddings from %s", len(self.names), self._db_path)

    def match(self, embedding: np.ndarray, threshold: float) -> tuple[str | None, float]:
        if not self.names or self.embeddings.shape[0] == 0:
            return None, -1.0
        scores = self.embeddings @ l2_normalize(embedding)
        idx = int(np.argmax(scores))
        score = float(scores[idx])
        return (self.names[idx], score) if score >= threshold else (None, score)

    def score_for(self, embedding: np.ndarray, target_name: str) -> float:
        if not self.names or self.embeddings.shape[0] == 0:
            return -1.0
        query = l2_normalize(embedding)
        best = -1.0
        for name, row in zip(self.names, self.embeddings):
            if name == target_name:
                best = max(best, float(np.dot(row, query)))
        return best


def _compute_face_center(bbox: tuple[float, float, float, float], lm: np.ndarray) -> tuple[float, float]:
    """Return eye midpoint, falling back to nose and then bbox center."""
    x, y, w, h = bbox
    mx, my = 0.25 * max(w, 1.0), 0.25 * max(h, 1.0)

    def _ok(p: np.ndarray) -> bool:
        return bool(np.all(np.isfinite(p)) and x - mx <= p[0] <= x + w + mx and y - my <= p[1] <= y + h + my)

    if lm.shape == (5, 2):
        if _ok(lm[0]) and _ok(lm[1]):
            mid = 0.5 * (lm[0] + lm[1])
            return float(mid[0]), float(mid[1])
        if _ok(lm[2]):
            return float(lm[2][0]), float(lm[2][1])
    return float(x + 0.5 * w), float(y + 0.5 * h)


def _is_face_frontal(bbox: tuple[float, float, float, float], lm: np.ndarray, cfg: VisionConfig) -> bool:
    """Estimate frontalness from eye span, roll, and nose-to-eyes symmetry."""
    w = bbox[2]
    if w <= 1.0 or lm.shape != (5, 2) or not np.all(np.isfinite(lm)):
        return False
    eye_dx = abs(float(lm[1][0] - lm[0][0]))
    eye_dy = abs(float(lm[1][1] - lm[0][1]))
    if eye_dx < 0.22 * w or (eye_dy / eye_dx) > cfg.max_eye_roll_ratio:
        return False
    nose_balance = (float(lm[2][0]) - min(float(lm[0][0]), float(lm[1][0]))) / eye_dx
    return cfg.min_nose_eye_balance <= nose_balance <= (1.0 - cfg.min_nose_eye_balance)


class FaceVisionPipeline:
    """Coordinates face detection, quality filtering, embedding extraction, and DB matching."""

    def __init__(
        self,
        config: VisionConfig,
        backend: FaceModelBackend | None = None,
        database: FaceDatabase | None = None,
    ) -> None:
        self._cfg = config
        self._backend = backend or YuNetSFaceBackend(config)
        self.database = database or FaceDatabase(config.faces_db_path)

    def detect(self, frame_bgr: np.ndarray) -> DetectionBatch:
        accepted: list[FaceDetection] = []
        rejected: list[RejectedDetection] = []
        for bbox, conf, lm, payload in self._backend.detect_raw(frame_bgr):
            w, h = bbox[2], bbox[3]
            det = FaceDetection(
                bbox, conf, lm, _compute_face_center(bbox, lm),
                math.hypot(w, h), _is_face_frontal(bbox, lm, self._cfg), payload,
            )
            if conf < self._cfg.min_confidence:
                rejected.append(RejectedDetection(bbox, conf, "low_conf", det))
            elif min(w, h) < self._cfg.min_face_size_px:
                rejected.append(RejectedDetection(bbox, conf, "too_small", det))
            else:
                accepted.append(det)
        return DetectionBatch(accepted, rejected)

    def extract_embedding(self, frame_bgr: np.ndarray, detection: FaceDetection) -> np.ndarray:
        return self._backend.extract_embedding(frame_bgr, detection)
