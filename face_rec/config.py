"""Configuration dataclasses and defaults for the face_rec library."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_DIR = PACKAGE_DIR.parent
_ZOO_RAW = "https://github.com/opencv/opencv_zoo/raw/main/models"

YUNET_MODEL_NEW = "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_454 = "face_detection_yunet_2022mar.onnx"
SFACE_MODEL = "face_recognition_sface_2021dec.onnx"
YUNET_2022_URL = (
    "https://github.com/opencv/opencv_zoo/raw/a85f1ea9ecf1c6293d37bd2679e8d01eb32f04fb"
    "/models/face_detection_yunet/face_detection_yunet_2022mar.onnx"
)
YUNET_2023_URL = f"{_ZOO_RAW}/face_detection_yunet/{YUNET_MODEL_NEW}"
SFACE_URL = f"{_ZOO_RAW}/face_recognition_sface/{SFACE_MODEL}"


@dataclass
class CameraConfig:
    source: int | str = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    hfov_deg: float = 65.0
    fx: float | None = None
    fy: float | None = None
    cx: float | None = None
    cy: float | None = None
    flip_horizontal: bool = False
    loop_video: bool = True

    def intrinsics(self, width: int, height: int) -> tuple[float, float, float, float]:
        """Return pinhole (fx, fy, cx, cy) in pixels for the given frame dimensions."""
        cx = width / 2.0 if self.cx is None else self.cx
        cy = height / 2.0 if self.cy is None else self.cy
        fx = self.fx if self.fx is not None else (width / 2.0) / max(math.tan(math.radians(self.hfov_deg) / 2.0), 1e-6)
        return fx, (fx if self.fy is None else self.fy), cx, cy


@dataclass
class VisionConfig:
    yunet_url: str = YUNET_2023_URL
    sface_url: str = SFACE_URL
    models_dir: Path = REPO_DIR / "models"
    faces_db_path: Path | None = REPO_DIR / "data" / "faces_db.npz"
    auto_download: bool = False

    # Lower than min_confidence so dropped candidates appear in gray on debug overlays.
    detector_score_threshold: float = 0.60
    detector_nms_threshold: float = 0.30
    detector_top_k: int = 5000

    min_confidence: float = 0.80
    min_face_size_px: float = 30.0
    max_eye_roll_ratio: float = 0.35
    min_nose_eye_balance: float = 0.25

    def __post_init__(self) -> None:
        self.models_dir = Path(self.models_dir)
        if self.faces_db_path is not None:
            self.faces_db_path = Path(self.faces_db_path)

    @property
    def yunet_path(self) -> Path:
        return self.models_dir / Path(self.yunet_url).name

    @property
    def sface_path(self) -> Path:
        return self.models_dir / Path(self.sface_url).name


@dataclass
class TrackerConfig:
    db_cosine_threshold: float = 0.50
    db_hold_cosine_threshold: float = 0.36

    one_euro_min_cutoff: float = 1.2
    one_euro_beta: float = 0.05
    one_euro_d_cutoff: float = 1.0


@dataclass
class FaceRecConfig:
    """Top-level configuration for FaceEngine (convenient for host-repo integration)."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)

    @classmethod
    def create(
        cls,
        *,
        models_dir: str | Path | None = None,
        faces_db_path: str | Path | None = REPO_DIR / "data" / "faces_db.npz",
        hfov_deg: float = 65.0,
        min_confidence: float = 0.80,
        min_face_size_px: float = 30.0,
        db_cosine_threshold: float = 0.50,
        db_hold_cosine_threshold: float = 0.36,
        auto_download: bool = False,
    ) -> FaceRecConfig:
        """Build a FaceRecConfig from flat keyword arguments."""
        return cls(
            camera=CameraConfig(hfov_deg=hfov_deg),
            vision=VisionConfig(
                models_dir=Path(models_dir) if models_dir is not None else (REPO_DIR / "models"),
                faces_db_path=Path(faces_db_path) if faces_db_path is not None else None,
                auto_download=auto_download,
                min_confidence=min_confidence,
                min_face_size_px=min_face_size_px,
            ),
            tracker=TrackerConfig(
                db_cosine_threshold=db_cosine_threshold,
                db_hold_cosine_threshold=db_hold_cosine_threshold,
            ),
        )


@dataclass
class AppConfig:
    """Standalone demo / viewer configuration."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    vision: VisionConfig = field(default_factory=lambda: VisionConfig(auto_download=True))
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    host: str = "127.0.0.1"
    port: int = 8000
    jpeg_quality: int = 82
    show_cv_window: bool = False
    minimal_overlay: bool = False
