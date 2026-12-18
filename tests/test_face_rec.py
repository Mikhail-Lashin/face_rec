"""Unit tests for the face_rec library (no webcam, model files, or network required)."""

from __future__ import annotations

import json
import math
import time
import unittest
import urllib.request

import numpy as np

from face_rec import (
    FaceDatabase,
    FaceEngine,
    FaceRecConfig,
    SingleTargetAdapter,
    WebDashboard,
)
from face_rec.vision import FaceDetection, FaceModelBackend


class _FakeBackend(FaceModelBackend):
    def __init__(self, steps: list[list[tuple[tuple[float, float, float, float], float, np.ndarray, np.ndarray | None]]]) -> None:
        self._steps = list(steps)

    def detect_raw(self, frame_bgr: np.ndarray):
        return self._steps.pop(0) if self._steps else []

    def extract_embedding(self, frame_bgr: np.ndarray, detection: FaceDetection) -> np.ndarray:
        assert detection.backend_payload is not None
        return detection.backend_payload


def _landmarks_around(x: float, y: float, w: float, h: float) -> np.ndarray:
    return np.array(
        [
            [x + 0.32 * w, y + 0.38 * h],
            [x + 0.68 * w, y + 0.38 * h],
            [x + 0.50 * w, y + 0.56 * h],
            [x + 0.36 * w, y + 0.74 * h],
            [x + 0.64 * w, y + 0.74 * h],
        ],
        dtype=np.float32,
    )


class FaceRecTests(unittest.TestCase):
    def _make_db(self) -> tuple[FaceDatabase, np.ndarray, np.ndarray, np.ndarray]:
        e_neo = np.zeros(128, dtype=np.float32)
        e_neo[0] = 1.0
        e_hold = np.zeros(128, dtype=np.float32)
        e_hold[0], e_hold[2] = 0.40, math.sqrt(1.0 - 0.40**2)
        e_guest = np.zeros(128, dtype=np.float32)
        e_guest[1] = 1.0

        db = FaceDatabase(None)
        db.names = ["Neo"]
        db.embeddings = e_neo.reshape(1, 128)
        return db, e_neo, e_hold, e_guest

    def test_engine_angles_and_hysteresis(self) -> None:
        db, e_neo, e_hold, e_guest = self._make_db()
        step1 = [
            ((420.0, 160.0, 80.0, 90.0), 0.92, _landmarks_around(420.0, 160.0, 80.0, 90.0), e_neo),
            ((60.0, 140.0, 100.0, 110.0), 0.95, _landmarks_around(60.0, 140.0, 100.0, 110.0), e_guest),
        ]
        # Second frame drops Neo slightly below 0.80 conf & 30px size and lowers cos sim to 0.30 (>0.28 hold)
        step2 = [
            ((422.0, 162.0, 26.0, 28.0), 0.70, _landmarks_around(422.0, 162.0, 26.0, 28.0), e_hold),
        ]

        cfg = FaceRecConfig.create(faces_db_path=None, hfov_deg=75.0)
        engine = FaceEngine(cfg, backend=_FakeBackend([step1, step2]), database=db)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        r1 = engine.process(frame, timestamp=1.0)
        self.assertEqual(len(r1.faces), 2)
        neo1 = r1.select_target(name="Neo")
        self.assertIsNotNone(neo1)
        assert neo1 is not None
        # Neo is on the right half of the image -> ROS +Y left means negative azimuth_rad
        self.assertLess(neo1.azimuth_rad, 0.0)
        self.assertGreater(neo1.elevation_rad, 0.0)

        r2 = engine.process(frame, timestamp=1.05)
        neo2 = r2.select_target(name="Neo")
        self.assertIsNotNone(neo2)
        assert neo2 is not None
        self.assertEqual(neo2.track_id, neo1.track_id)

    def test_single_target_adapter_and_web_dashboard(self) -> None:
        db, e_neo, _, e_guest = self._make_db()
        step = [
            ((400.0, 150.0, 70.0, 80.0), 0.90, _landmarks_around(400.0, 150.0, 70.0, 80.0), e_neo),
            ((40.0, 50.0, 20.0, 22.0), 0.50, _landmarks_around(40.0, 50.0, 20.0, 22.0), e_guest),
        ]
        cfg = FaceRecConfig.create(faces_db_path=None, hfov_deg=75.0)
        engine = FaceEngine(cfg, backend=_FakeBackend([step]), database=db)
        adapter = SingleTargetAdapter(engine, target_name="Neo")

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        d, mask = adapter.detect(frame, timestamp=2.0)
        self.assertIsNotNone(d)
        assert d is not None
        self.assertEqual(d["identity"], "Neo")
        self.assertEqual(mask.shape, (480, 640))

        web = WebDashboard("127.0.0.1", 0).start()
        try:
            assert adapter.last_result is not None
            web.push(frame, adapter.last_result)
            with urllib.request.urlopen(web.url, timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("/stream", html)
                self.assertIn("Score", html)
            with urllib.request.urlopen(f"{web.url}api/telemetry", timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["rejected_count"], 1)
                self.assertEqual(data["targets"][0]["identity"], "Neo")
                self.assertAlmostEqual(data["targets"][0]["similarity"], 1.0, places=2)
            with urllib.request.urlopen(f"{web.url}stream", timeout=2.0) as resp:
                chunk = b""
                deadline = time.time() + 2.0
                while time.time() < deadline and b"\xff\xd9" not in chunk:
                    part = resp.read1(4096) if hasattr(resp, "read1") else resp.readline()
                    if not part:
                        break
                    chunk += part
                self.assertIn(b"--frame", chunk)
                self.assertIn(b"\xff\xd8", chunk)
                self.assertIn(b"\xff\xd9", chunk)
        finally:
            web.stop()


if __name__ == "__main__":
    unittest.main()
