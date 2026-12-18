"""High-level frame processing facade for embedding face_rec into any robotics repo."""

from __future__ import annotations

import time

import numpy as np

from .config import FaceRecConfig
from .tracker import HybridFaceTracker
from .types import FaceObservation, FrameResult, RejectedObservation
from .vision import FaceDatabase, FaceModelBackend, FaceVisionPipeline


class FaceEngine:
    """Stateless-loop / host-driven engine: feed BGR frames in, get tracked faces + ROS angles out."""

    def __init__(
        self,
        config: FaceRecConfig | None = None,
        backend: FaceModelBackend | None = None,
        database: FaceDatabase | None = None,
    ) -> None:
        self.config = config or FaceRecConfig()
        self.vision = FaceVisionPipeline(self.config.vision, backend=backend, database=database)
        self.tracker = HybridFaceTracker(self.config.tracker, self.vision)

    @property
    def db_names(self) -> list[str]:
        return sorted(set(self.vision.database.names))

    def reload_database(self) -> None:
        self.vision.database.reload()

    def reset(self) -> None:
        self.tracker = HybridFaceTracker(self.config.tracker, self.vision)

    def process(
        self,
        frame_bgr: np.ndarray,
        timestamp: float | None = None,
        intrinsics: tuple[float, float, float, float] | None = None,
    ) -> FrameResult:
        """Detect, recognize, track, and compute smoothed ROS angles for a single BGR frame."""
        t0 = time.perf_counter()
        now_ts = time.monotonic() if timestamp is None else float(timestamp)
        h, w = frame_bgr.shape[:2]
        fx, fy, cx, cy = intrinsics if intrinsics is not None else self.config.camera.intrinsics(w, h)

        batch = self.vision.detect(frame_bgr)
        tracks = self.tracker.update(frame_bgr, batch.accepted, fx, fy, cx, cy, now_ts, batch.rejected)
        proc_ms = (time.perf_counter() - t0) * 1000.0

        faces = [
            FaceObservation(
                track_id=tr.track_id,
                identity=tr.identity,
                is_known=tr.is_known,
                confidence=tr.confidence,
                similarity=tr.similarity,
                bbox=tr.bbox,
                face_center=tr.face_center,
                landmarks=tr.landmarks,
                distance_proxy_px=tr.distance_proxy_px,
                is_frontal=tr.is_frontal,
                raw_azimuth_rad=tr.raw_azimuth_rad,
                raw_elevation_rad=tr.raw_elevation_rad,
                azimuth_rad=tr.smooth_azimuth_rad,
                elevation_rad=tr.smooth_elevation_rad,
                guest_id=tr.guest_id,
            )
            for tr in tracks
        ]
        rejected = [
            RejectedObservation(
                bbox=rej.bbox,
                confidence=rej.confidence,
                reason=rej.reason,
                landmarks=rej.detection.landmarks if rej.detection is not None else None,
            )
            for rej in batch.rejected
        ]
        return FrameResult(
            timestamp=now_ts,
            width=w,
            height=h,
            proc_ms=proc_ms,
            faces=faces,
            rejected=rejected,
            db_names=self.db_names,
        )
