"""Lightweight modular face detection, recognition, tracking & ROS angle package."""

from .adapters import SingleTargetAdapter
from .config import AppConfig, CameraConfig, FaceRecConfig, TrackerConfig, VisionConfig
from .engine import FaceEngine
from .tracker import FaceTrack, HybridFaceTracker, OneEuroFilter, compute_angles_ros
from .types import FaceObservation, FrameResult, RejectedObservation
from .vision import FaceDatabase, FaceModelBackend, FaceVisionPipeline, YuNetSFaceBackend, ensure_models
from .web import WebDashboard, draw_overlay

__all__ = [
    "AppConfig",
    "CameraConfig",
    "FaceDatabase",
    "FaceEngine",
    "FaceModelBackend",
    "FaceObservation",
    "FaceRecConfig",
    "FaceTrack",
    "FaceVisionPipeline",
    "FrameResult",
    "HybridFaceTracker",
    "OneEuroFilter",
    "RejectedObservation",
    "SingleTargetAdapter",
    "TrackerConfig",
    "VisionConfig",
    "WebDashboard",
    "YuNetSFaceBackend",
    "compute_angles_ros",
    "draw_overlay",
    "ensure_models",
]
