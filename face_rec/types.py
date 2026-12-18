"""Pure data types returned by the face_rec engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class FaceObservation:
    """Tracked face observation with ROS/Unitree angular coordinates (+X fwd, +Y left, +Z up)."""

    track_id: int
    identity: str
    is_known: bool
    confidence: float
    similarity: float
    bbox: tuple[float, float, float, float]
    face_center: tuple[float, float]
    landmarks: np.ndarray
    distance_proxy_px: float
    is_frontal: bool
    raw_azimuth_rad: float
    raw_elevation_rad: float
    azimuth_rad: float
    elevation_rad: float
    guest_id: int | None = None

    @property
    def area_px(self) -> float:
        return max(self.bbox[2], 0.0) * max(self.bbox[3], 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "identity": self.identity,
            "is_known": self.is_known,
            "confidence": round(float(self.confidence), 4),
            "similarity": round(float(self.similarity), 4),
            "bbox": [round(float(v), 2) for v in self.bbox],
            "face_center": [round(float(self.face_center[0]), 2), round(float(self.face_center[1]), 2)],
            "distance_proxy_px": round(float(self.distance_proxy_px), 1),
            "is_frontal": self.is_frontal,
            "azimuth_rad": round(float(self.azimuth_rad), 5),
            "elevation_rad": round(float(self.elevation_rad), 5),
        }


@dataclass(slots=True)
class RejectedObservation:
    """Detection rejected by confidence or minimum size filters (useful for debug overlays)."""

    bbox: tuple[float, float, float, float]
    confidence: float
    reason: str
    landmarks: np.ndarray | None = None


@dataclass(slots=True)
class FrameResult:
    """Full per-frame output produced by FaceEngine.process()."""

    timestamp: float
    width: int
    height: int
    proc_ms: float
    faces: list[FaceObservation] = field(default_factory=list)
    rejected: list[RejectedObservation] = field(default_factory=list)
    db_names: list[str] = field(default_factory=list)

    def select_target(self, name: str | None = None, known_only: bool = False) -> FaceObservation | None:
        """Pick one target face: specific DB name, largest known face, or largest visible face."""
        if name is not None:
            matches = [f for f in self.faces if f.is_known and f.identity == name]
            return max(matches, key=lambda f: f.area_px) if matches else None

        known = [f for f in self.faces if f.is_known]
        if known:
            return max(known, key=lambda f: f.area_px)
        if known_only or not self.faces:
            return None
        return max(self.faces, key=lambda f: f.area_px)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "width": self.width,
            "height": self.height,
            "proc_ms": round(self.proc_ms, 2),
            "faces": [f.to_dict() for f in self.faces],
            "rejected_count": len(self.rejected),
        }
