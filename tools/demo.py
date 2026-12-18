"""Standalone demo runner with local webcam/video playback and VS Code Web UI."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2

from face_rec import AppConfig, FaceEngine, FaceRecConfig, WebDashboard, draw_overlay
from tools.camera import WebcamCameraSource

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("face_rec.demo")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="face_rec standalone webcam/video demo")
    p.add_argument("--camera", default="0", help="Webcam index (0, 1, ...) or RTSP/video URL")
    p.add_argument("--video", default=None, help="Path to a video file (overrides --camera, played in real time)")
    p.add_argument("--no-loop", action="store_true", help="Stop at end of video file instead of looping")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--det-score", type=float, default=None, help="Min detector score (gray debug boxes)")
    p.add_argument("--min-conf", type=float, default=None, help="Min confidence for active face tracking")
    p.add_argument("--db-thresh", type=float, default=None, help="Min cosine similarity for DB recognition (default: 0.50)")
    p.add_argument("--faces-db", type=Path, default=None, help="Path to faces_db.npz")
    p.add_argument("--models-dir", type=Path, default=None, help="Path to models dir")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--show-cv", action="store_true")
    p.add_argument("--minimal", action="store_true", help="Draw only bounding boxes and track IDs")
    p.add_argument("--download-only", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = AppConfig()
    raw_src = args.video if args.video is not None else args.camera
    cfg.camera.source = int(raw_src) if raw_src.isdigit() else raw_src
    cfg.camera.loop_video = not args.no_loop
    cfg.camera.width, cfg.camera.height, cfg.camera.fps = args.width, args.height, args.fps
    if args.det_score is not None:
        cfg.vision.detector_score_threshold = args.det_score
    if args.min_conf is not None:
        cfg.vision.min_confidence = args.min_conf
    if args.db_thresh is not None:
        cfg.tracker.db_cosine_threshold = args.db_thresh
    if args.faces_db is not None:
        cfg.vision.faces_db_path = args.faces_db
    if args.models_dir is not None:
        cfg.vision.models_dir = args.models_dir
    cfg.host, cfg.port, cfg.show_cv_window, cfg.minimal_overlay = args.host, args.port, args.show_cv, args.minimal

    engine = FaceEngine(FaceRecConfig(camera=cfg.camera, vision=cfg.vision, tracker=cfg.tracker))
    if args.download_only:
        logger.info("Pipeline ready. Models: %s | Known DB: %d", cfg.vision.models_dir, len(engine.vision.database.names))
        return

    web = WebDashboard(cfg.host, cfg.port, jpeg_quality=cfg.jpeg_quality, minimal=cfg.minimal_overlay).start()
    logger.info("Web UI: %s (open in VS Code Simple Browser)", web.url)

    try:
        with WebcamCameraSource(cfg.camera) as camera:
            while True:
                pkt = camera.read()
                if pkt is None:
                    if camera.eof:
                        logger.info("Reached end of video file.")
                        break
                    time.sleep(0.01)
                    continue

                res = engine.process(pkt.image, timestamp=pkt.timestamp, intrinsics=(pkt.fx, pkt.fy, pkt.cx, pkt.cy))
                annotated = web.push(pkt.image, res, cx=pkt.cx, cy=pkt.cy)

                if cfg.show_cv_window:
                    vis = annotated if annotated is not None else draw_overlay(
                        pkt.image, res, cx=pkt.cx, cy=pkt.cy, minimal=cfg.minimal_overlay
                    )
                    cv2.imshow("face_rec demo", vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
    except KeyboardInterrupt:
        logger.info("Stopping face tracking demo.")
    finally:
        web.stop()
        if cfg.show_cv_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
