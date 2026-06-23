from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from detector import VehicleDetector
from trackers import make_tracker
from zone_checker import PixelZoneChecker, Zone
from violations import ViolationTracker, Violation
from dedup_violations import dedup

OUTPUT_DIR = Path("output")
CROPS_DIR = OUTPUT_DIR / "crops"


def _draw_zones(frame: np.ndarray, checker: PixelZoneChecker):
    ZONE_COLORS = {
        "footpath": (0, 255, 128),
        "no_parking_zone": (0, 165, 255),
        "crossing": (255, 255, 0),
    }
    for zone in checker.zones:
        pts = np.array(list(zone.polygon.exterior.coords), dtype=np.int32)
        color = ZONE_COLORS.get(zone.label, (200, 200, 200))
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
        cx = int(pts[:, 0].mean())
        cy = int(pts[:, 1].mean())
        cv2.putText(frame, zone.label, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def _draw_tracks(frame: np.ndarray, tracks: list[dict], fired_ids: set[int]):
    for t in tracks:
        x1, y1, x2, y2 = [int(v) for v in t["bbox"]]
        tid = t["id"]
        color = (0, 0, 255) if tid in fired_ids else (0, 200, 50)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"ID:{tid}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def _save_crop(frame: np.ndarray, bbox: list[float], track_id: int, violation_type: str, frame_idx: int) -> str:
    x1, y1, x2, y2 = max(0, int(bbox[0])), max(0, int(bbox[1])), int(bbox[2]), int(bbox[3])
    crop = frame[y1:y2, x1:x2]
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    filename = CROPS_DIR / f"track{track_id}_{violation_type}_f{frame_idx}.jpg"
    cv2.imwrite(str(filename), crop)
    return str(filename)


def run_pipeline(
    video_path: str,
    checker: PixelZoneChecker,
    no_parking_dwell_sec: float = 5.0,
    footpath_dwell_sec: float = 3.0,
    velocity_threshold: float = 5.0,
    progress_callback: Optional[Callable[[float], None]] = None,
    tracker_backend: str = "sort",
    reid_threshold: float = 0.3,
    det_conf: float = 0.35,
) -> tuple[list[dict], list[dict], list[np.ndarray]]:
    """
    Run the full detection → tracking → zone → violation pipeline.

    Returns:
        raw_violations:    all violation dicts before deduplication
        deduped_violations: violations after collapsing SORT track-ID fragments
        annotated_frames:  annotated BGR frames (for display / video write)
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    detector = VehicleDetector(conf_threshold=det_conf)
    tracker = make_tracker(tracker_backend, reid_threshold=reid_threshold)
    vio_tracker = ViolationTracker(
        fps=fps,
        no_parking_dwell_sec=no_parking_dwell_sec,
        footpath_dwell_sec=footpath_dwell_sec,
        velocity_threshold=velocity_threshold,
    )

    violations_out: list[dict] = []
    annotated_frames: list[np.ndarray] = []
    fired_track_ids: set[int] = set()
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = detector.detect(frame)
        tracks = tracker.update(detections, frame)

        active_ids: set[int] = set()
        for t in tracks:
            active_ids.add(t["id"])
            new_viols = vio_tracker.update(
                t["id"], t["bbox"], frame_idx, checker,
                vcx=t.get("vcx", 0.0),
                vcy=t.get("vcy", 0.0),
            )
            for v in new_viols:
                crop_path = _save_crop(frame, v.bbox, v.track_id, v.violation_type, v.frame_index)
                violations_out.append({
                    "track_id": v.track_id,
                    "violation_type": v.violation_type,
                    "timestamp_sec": round(v.timestamp_sec, 3),
                    "bbox": [round(c, 1) for c in v.bbox],
                    "frame_index": v.frame_index,
                    "crop_path": crop_path,
                })
                fired_track_ids.add(v.track_id)

        vio_tracker.end_frame(active_ids, frame_idx)

        annotated = frame.copy()
        _draw_zones(annotated, checker)
        _draw_tracks(annotated, tracks, fired_track_ids)

        for vd in violations_out:
            if vd["frame_index"] == frame_idx:
                x1, y1 = int(vd["bbox"][0]), int(vd["bbox"][1])
                cv2.putText(
                    annotated, vd["violation_type"],
                    (x1, y1 - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2,
                )

        annotated_frames.append(annotated)
        frame_idx += 1

        if progress_callback and total_frames > 0:
            progress_callback(frame_idx / total_frames)

    cap.release()

    deduped = dedup(violations_out, str(CROPS_DIR))

    with open(OUTPUT_DIR / "violations_raw.json", "w") as f:
        json.dump(violations_out, f, indent=2)
    with open(OUTPUT_DIR / "violations.json", "w") as f:
        json.dump(deduped, f, indent=2)

    return violations_out, deduped, annotated_frames
