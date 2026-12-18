"""Frame source helper for local webcam/video prototyping."""

from __future__ import annotations

import platform
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from face_rec.config import CameraConfig


@dataclass(slots=True)
class FramePacket:
    image: np.ndarray
    timestamp: float
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float


class CameraSource(ABC):
    @property
    def eof(self) -> bool:
        return False

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def read(self) -> FramePacket | None: ...

    @abstractmethod
    def close(self) -> None: ...

    def __enter__(self) -> CameraSource:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class WebcamCameraSource(CameraSource):
    """OpenCV VideoCapture source for webcam, RTSP stream, or real-time video file playback."""

    def __init__(self, config: CameraConfig) -> None:
        self._cfg = config
        self._cap: cv2.VideoCapture | None = None
        self._is_file = False
        self._video_fps = 30.0
        self._video_start_ts: float | None = None
        self._frame_idx = 0
        self._eof = False

    @property
    def eof(self) -> bool:
        return self._eof

    def open(self) -> None:
        if self._cap is not None and self._cap.isOpened():
            return
        src = self._cfg.source
        self._is_file = isinstance(src, str) and "://" not in src
        if self._is_file and not Path(str(src)).is_file():
            raise FileNotFoundError(f"Video file not found: {src}")

        backends = (cv2.CAP_DSHOW, cv2.CAP_ANY) if (isinstance(src, int) and platform.system() == "Windows") else (cv2.CAP_ANY,)
        for backend in backends:
            cap = cv2.VideoCapture(src, backend) if isinstance(src, int) else cv2.VideoCapture(src)
            if cap.isOpened():
                if isinstance(src, int):
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self._cfg.width))
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self._cfg.height))
                    cap.set(cv2.CAP_PROP_FPS, float(self._cfg.fps))
                elif self._is_file:
                    raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
                    self._video_fps = raw_fps if 1.0 <= raw_fps <= 240.0 else float(self._cfg.fps)
                    self._video_start_ts = None
                    self._frame_idx = 0
                self._eof = False
                self._cap = cap
                return
            cap.release()
        raise RuntimeError(f"Failed to open camera source={src!r}.")

    def read(self) -> FramePacket | None:
        if self._cap is None or not self._cap.isOpened() or self._eof:
            return None

        if self._is_file:
            if self._video_start_ts is None:
                self._video_start_ts = time.monotonic()
            else:
                now = time.monotonic()
                target_idx = int((now - self._video_start_ts) * self._video_fps)
                if target_idx < self._frame_idx:
                    wait = self._video_start_ts + (self._frame_idx / self._video_fps) - now
                    if wait > 0.001:
                        time.sleep(wait)
                elif target_idx > self._frame_idx:
                    for _ in range(target_idx - self._frame_idx):
                        if not self._cap.grab():
                            break
                        self._frame_idx += 1

        ok, frame = self._cap.read()
        if (not ok or frame is None) and self._is_file and self._cfg.loop_video:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._video_start_ts = time.monotonic()
            self._frame_idx = 0
            ok, frame = self._cap.read()

        if not ok or frame is None:
            if self._is_file:
                self._eof = True
            return None

        if self._is_file:
            self._frame_idx += 1
        if self._cfg.flip_horizontal:
            frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        if self._is_file and w > self._cfg.width > 0:
            new_h = max(1, int(round(h * (self._cfg.width / w))))
            frame = cv2.resize(frame, (self._cfg.width, new_h), interpolation=cv2.INTER_AREA)
            h, w = frame.shape[:2]
        return FramePacket(frame, time.monotonic(), w, h, *self._cfg.intrinsics(w, h))

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
