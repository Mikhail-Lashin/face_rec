"""Appearance-based face tracker with detection & recognition threshold hysteresis and One-Euro Filter."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import TrackerConfig
from .vision import FaceDetection, FaceVisionPipeline, RejectedDetection


class OneEuroFilter:
    """Adaptive low-pass filter minimizing jitter at rest and lag during fast motion."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float) -> None:
        self._min_cutoff, self._beta, self._d_cutoff = min_cutoff, beta, d_cutoff
        self._x_prev: float | None = None
        self._dx_prev = 0.0
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def filter(self, x: float, timestamp: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev, self._dx_prev, self._t_prev = x, 0.0, timestamp
            return x
        dt = timestamp - self._t_prev
        if dt <= 1e-6:
            return self._x_prev

        a_d = self._alpha(self._d_cutoff, dt)
        edx = a_d * ((x - self._x_prev) / dt) + (1.0 - a_d) * self._dx_prev
        a = self._alpha(self._min_cutoff + self._beta * abs(edx), dt)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev, self._dx_prev, self._t_prev = x_hat, edx, timestamp
        return x_hat


def compute_angles_ros(u: float, v: float, fx: float, fy: float, cx: float, cy: float) -> tuple[float, float]:
    """Compute (azimuth_rad, elevation_rad) in ROS/Unitree frame (+X forward, +Y left, +Z up)."""
    return math.atan2(cx - u, fx), math.atan2(cy - v, fy)


@dataclass
class FaceTrack:
    """Tracked face state with identity and One-Euro smoothed ROS angles."""

    track_id: int
    bbox: tuple[float, float, float, float]
    landmarks: np.ndarray
    face_center: tuple[float, float]
    confidence: float
    distance_proxy_px: float
    is_frontal: bool
    az_filter: OneEuroFilter
    el_filter: OneEuroFilter
    raw_azimuth_rad: float = 0.0
    raw_elevation_rad: float = 0.0
    smooth_azimuth_rad: float = 0.0
    smooth_elevation_rad: float = 0.0
    identity: str = "Unknown"
    is_known: bool = False
    guest_id: int | None = None
    similarity: float = 0.0

    @classmethod
    def create(
        cls, track_id: int, det: FaceDetection, cfg: TrackerConfig,
        fx: float, fy: float, cx: float, cy: float, now_ts: float,
    ) -> FaceTrack:
        track = cls(
            track_id=track_id,
            bbox=det.bbox,
            landmarks=det.landmarks,
            face_center=det.face_center,
            confidence=det.confidence,
            distance_proxy_px=det.distance_proxy_px,
            is_frontal=det.is_frontal,
            az_filter=OneEuroFilter(cfg.one_euro_min_cutoff, cfg.one_euro_beta, cfg.one_euro_d_cutoff),
            el_filter=OneEuroFilter(cfg.one_euro_min_cutoff, cfg.one_euro_beta, cfg.one_euro_d_cutoff),
        )
        track.update_observation(det, fx, fy, cx, cy, now_ts)
        return track

    def update_observation(
        self, det: FaceDetection, fx: float, fy: float, cx: float, cy: float, now_ts: float
    ) -> None:
        self.bbox, self.landmarks, self.face_center = det.bbox, det.landmarks, det.face_center
        self.confidence, self.distance_proxy_px, self.is_frontal = det.confidence, det.distance_proxy_px, det.is_frontal
        self.raw_azimuth_rad, self.raw_elevation_rad = compute_angles_ros(*det.face_center, fx, fy, cx, cy)
        self.smooth_azimuth_rad = self.az_filter.filter(self.raw_azimuth_rad, now_ts)
        self.smooth_elevation_rad = self.el_filter.filter(self.raw_elevation_rad, now_ts)


class HybridFaceTracker:
    """Direct DB recognizer with detection & recognition threshold hysteresis."""

    def __init__(self, config: TrackerConfig, vision: FaceVisionPipeline) -> None:
        self._cfg = config
        self._vision = vision
        self._known_tracks: dict[str, FaceTrack] = {}
        self._prev_active_known: set[str] = set()
        self._next_id = 1

    def _activate_known(
        self, name: str, score: float, det: FaceDetection,
        fx: float, fy: float, cx: float, cy: float, now_ts: float,
    ) -> FaceTrack:
        tr = self._known_tracks.get(name)
        if tr is None:
            tr = FaceTrack.create(self._next_id, det, self._cfg, fx, fy, cx, cy, now_ts)
            self._next_id += 1
            tr.identity, tr.is_known = name, True
            self._known_tracks[name] = tr
        else:
            tr.update_observation(det, fx, fy, cx, cy, now_ts)
        tr.similarity = score
        return tr

    def _match_db_with_hysteresis(self, frame_bgr: np.ndarray, det: FaceDetection) -> tuple[str | None, float]:
        emb = self._vision.extract_embedding(frame_bgr, det)
        name, score = self._vision.database.match(emb, self._cfg.db_hold_cosine_threshold)
        if name is None:
            return None, score
        if score >= self._cfg.db_cosine_threshold or name in self._prev_active_known:
            return name, score
        return None, score

    def update(
        self, frame_bgr: np.ndarray, detections: list[FaceDetection],
        fx: float, fy: float, cx: float, cy: float, now_ts: float,
        rejected: list[RejectedDetection] | None = None,
    ) -> list[FaceTrack]:
        """Match detections against faces_db.npz using both detection and recognition hysteresis."""
        active_known: dict[str, FaceTrack] = {}
        guests: list[FaceTrack] = []
        guest_idx = 1

        for det in detections:
            db_name, db_score = self._match_db_with_hysteresis(frame_bgr, det)
            if db_name is not None and db_name not in active_known:
                active_known[db_name] = self._activate_known(db_name, db_score, det, fx, fy, cx, cy, now_ts)
            else:
                tr = FaceTrack.create(guest_idx, det, self._cfg, fx, fy, cx, cy, now_ts)
                tr.identity, tr.is_known, tr.guest_id = f"Guest_{guest_idx}", False, guest_idx
                guests.append(tr)
                guest_idx += 1

        # Detection hysteresis: recover previously active known people from rejected (low-conf/small) boxes.
        missing_known = self._prev_active_known - set(active_known.keys())
        if missing_known and rejected:
            consumed: set[int] = set()
            for idx, rej in enumerate(rejected):
                if rej.detection is None:
                    continue
                emb = self._vision.extract_embedding(frame_bgr, rej.detection)
                db_name, db_score = self._vision.database.match(emb, self._cfg.db_hold_cosine_threshold)
                if db_name is not None and db_name in missing_known and db_name not in active_known:
                    active_known[db_name] = self._activate_known(
                        db_name, db_score, rej.detection, fx, fy, cx, cy, now_ts
                    )
                    consumed.add(idx)
                    missing_known.discard(db_name)
                    if not missing_known:
                        break
            if consumed:
                rejected[:] = [r for idx, r in enumerate(rejected) if idx not in consumed]

        self._prev_active_known = set(active_known.keys())
        return list(active_known.values()) + guests
