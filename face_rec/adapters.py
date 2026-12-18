"""Host-repo integration adapters built on top of FaceEngine."""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import FaceRecConfig
from .engine import FaceEngine
from .types import FaceObservation, FrameResult


class SingleTargetAdapter:
    """Drop-in single-target detector matching `detect(bgr) -> (dict | None, mask)` contracts."""

    def __init__(
        self,
        engine: FaceEngine | None = None,
        *,
        config: FaceRecConfig | None = None,
        target_name: str | None = None,
        known_only: bool = False,
    ) -> None:
        self.engine = engine or FaceEngine(config)
        self.target_name = target_name
        self.known_only = known_only or (target_name is not None)
        if target_name is not None and target_name not in self.engine.db_names:
            raise ValueError(f"Target '{target_name}' not found in DB. Available: {self.engine.db_names}")
        self.last_result: FrameResult | None = None
        self.last_target: FaceObservation | None = None

    def detect(
        self,
        frame_bgr: np.ndarray,
        timestamp: float | None = None,
    ) -> tuple[dict[str, Any] | None, np.ndarray]:
        """Return `(dict(cx, cy, area, bbox), zero_mask)` for single-target robot loops."""
        res = self.engine.process(frame_bgr, timestamp=timestamp)
        target = res.select_target(name=self.target_name, known_only=self.known_only)
        self.last_result = res
        self.last_target = target

        mask = np.zeros((res.height, res.height if res.width == 0 else res.width), dtype=np.uint8)
        if mask.shape != (res.height, res.width):
            mask = np.zeros((res.height, res.width), dtype=np.uint8)
        if target is None:
            return None, mask

        bx, by, bw, bh = target.bbox
        ix = max(0, int(round(bx)))
        iy = max(0, int(round(by)))
        iw = max(1, min(res.width - ix, int(round(bw))))
        ih = max(1, min(res.height - iy, int(round(bh))))
        area = target.area_px / float(max(res.width * res.height, 1))
        return {
            "cx": target.face_center[0],
            "cy": target.face_center[1],
            "area": area,
            "bbox": (ix, iy, iw, ih),
            "identity": target.identity,
            "azimuth_rad": target.azimuth_rad,
            "elevation_rad": target.elevation_rad,
        }, mask
