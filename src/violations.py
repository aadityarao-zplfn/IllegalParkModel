from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass
from zone_checker import PixelZoneChecker, Zone


@dataclass
class Violation:
    track_id: int
    violation_type: str
    timestamp_sec: float
    bbox: list[float]
    frame_index: int


STATIONARY_WINDOW_FRAMES    = 10
STATIONARY_MIN_THRESHOLD_PX = 8
STATIONARY_BBOX_RATIO       = 0.05
NP_ZONE_OVERLAP_THRESHOLD   = 0.25


class ViolationTracker:
    """
    Stateful per-track dwell counter and dedup registry.

    Motion check: dwell counters pause (not reset) when a track's centroid
    max-deviation from its median over the last STATIONARY_WINDOW_FRAMES
    exceeds an adaptive threshold (5% of bbox diagonal, floor 8px).

    Occlusion fix: when a track disappears and a new track re-appears nearby
    within occlusion_max_age frames, the new track inherits the old dwell count.
    """

    def __init__(
        self,
        fps: float,
        no_parking_dwell_sec: float = 5.0,
        footpath_dwell_sec: float = 3.0,
        crossing_overlap_threshold: float = 0.15,
        crossing_consecutive_frames: int = 2,
        velocity_threshold: float = STATIONARY_MIN_THRESHOLD_PX,
        stationary_window_frames: int = STATIONARY_WINDOW_FRAMES,
        occlusion_max_age: int = 30,
        occlusion_pixel_threshold: float = 80.0,
    ):
        self.fps = fps
        self.no_parking_dwell_sec = no_parking_dwell_sec
        self.footpath_dwell_sec = footpath_dwell_sec
        self.crossing_overlap_threshold = crossing_overlap_threshold
        self.crossing_consecutive_frames = crossing_consecutive_frames
        self.stationary_threshold_px = velocity_threshold
        self.stationary_window_frames = stationary_window_frames
        self.occlusion_max_age = occlusion_max_age
        self.occlusion_pixel_threshold = occlusion_pixel_threshold

        self._dwell: dict[int, dict[str, int]] = {}
        self._crossing_streak: dict[int, int] = {}
        self._fired: set[tuple[int, str]] = set()
        self._last_bbox: dict[int, list[float]] = {}
        self._recently_lost: dict[int, dict] = {}
        self._centroid_history: dict[int, deque] = {}

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _centroid(bbox: list[float]) -> tuple[float, float]:
        return (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2

    def _find_lost_track(self, bbox: list[float], frame_idx: int) -> tuple[int, dict] | None:
        cx, cy = self._centroid(bbox)
        best_tid: int | None = None
        best_dist = self.occlusion_pixel_threshold + 1.0
        for tid, info in self._recently_lost.items():
            if frame_idx - info["frame_lost"] > self.occlusion_max_age:
                continue
            lx, ly = info["centroid"]
            dist = math.sqrt((cx - lx) ** 2 + (cy - ly) ** 2)
            if dist < best_dist:
                best_dist = dist
                best_tid = tid
        if best_tid is None:
            return None
        return best_tid, self._recently_lost[best_tid]

    def _ensure_track(self, track_id: int, bbox: list[float], frame_idx: int):
        if track_id in self._dwell:
            return
        result = self._find_lost_track(bbox, frame_idx)
        if result:
            lost_tid, inherited = result
            del self._recently_lost[lost_tid]
            self._dwell[track_id] = dict(inherited["dwell"])
            self._crossing_streak[track_id] = inherited["crossing_streak"]
        else:
            self._dwell[track_id] = {"footpath_parking": 0, "no_parking_zone": 0}
            self._crossing_streak[track_id] = 0

    @staticmethod
    def _adaptive_threshold(bbox: list[float]) -> float:
        x1, y1, x2, y2 = bbox
        diagonal = math.hypot(x2 - x1, y2 - y1)
        return max(STATIONARY_MIN_THRESHOLD_PX, diagonal * STATIONARY_BBOX_RATIO)

    def _is_stationary(self, track_id: int, bbox: list[float]) -> bool:
        history = self._centroid_history.get(track_id)
        if history is None or len(history) < self.stationary_window_frames:
            return False
        xs = [c[0] for c in history]
        ys = [c[1] for c in history]
        median_cx = statistics.median(xs)
        median_cy = statistics.median(ys)
        max_deviation = max(
            math.hypot(cx - median_cx, cy - median_cy)
            for cx, cy in history
        )
        return max_deviation < self._adaptive_threshold(bbox)

    # ── public API ────────────────────────────────────────────────────────────

    def end_frame(self, active_ids: set[int], frame_idx: int):
        just_lost = set(self._dwell.keys()) - active_ids
        for tid in just_lost:
            if tid in self._last_bbox:
                self._recently_lost[tid] = {
                    "centroid": self._centroid(self._last_bbox[tid]),
                    "dwell": dict(self._dwell[tid]),
                    "crossing_streak": self._crossing_streak.get(tid, 0),
                    "frame_lost": frame_idx,
                }
            self._centroid_history.pop(tid, None)

        stale = [
            tid for tid, info in self._recently_lost.items()
            if frame_idx - info["frame_lost"] > self.occlusion_max_age
        ]
        for tid in stale:
            del self._recently_lost[tid]

    def update(
        self,
        track_id: int,
        bbox: list[float],
        frame_index: int,
        checker: PixelZoneChecker,
        vcx: float = 0.0,
        vcy: float = 0.0,
    ) -> list[Violation]:
        """
        Called once per active track per frame.
        vcx/vcy accepted but unused; motion is checked via centroid history.
        """
        self._ensure_track(track_id, bbox, frame_index)
        self._last_bbox[track_id] = bbox
        timestamp_sec = frame_index / self.fps
        new_violations: list[Violation] = []

        cx, cy = self._centroid(bbox)
        if track_id not in self._centroid_history:
            self._centroid_history[track_id] = deque(maxlen=self.stationary_window_frames)
        self._centroid_history[track_id].append((cx, cy))

        is_moving = (
            self.stationary_threshold_px > 0
            and not self._is_stationary(track_id, bbox)
        )

        # ── footpath_parking ─────────────────────────────────────────────
        footpath_zones = checker.zones_by_label("footpath")
        in_footpath = any(checker.centroid_in_zone(bbox, z) for z in footpath_zones)
        key_fp = (track_id, "footpath_parking")
        if in_footpath:
            if not is_moving:
                self._dwell[track_id]["footpath_parking"] += 1
            dwell_frames = int(self.footpath_dwell_sec * self.fps)
            if (
                self._dwell[track_id]["footpath_parking"] >= dwell_frames
                and key_fp not in self._fired
            ):
                self._fired.add(key_fp)
                new_violations.append(
                    Violation(track_id, "footpath_parking", timestamp_sec, bbox, frame_index)
                )
        else:
            self._dwell[track_id]["footpath_parking"] = 0

        # ── no_parking_zone ──────────────────────────────────────────────
        np_zones = checker.zones_by_label("no_parking_zone")
        in_np = any(checker.overlap_ratio(bbox, z) >= NP_ZONE_OVERLAP_THRESHOLD for z in np_zones)
        key_np = (track_id, "no_parking_zone")
        if in_np:
            if not is_moving:
                self._dwell[track_id]["no_parking_zone"] += 1
            dwell_frames = int(self.no_parking_dwell_sec * self.fps)
            if (
                self._dwell[track_id]["no_parking_zone"] >= dwell_frames
                and key_np not in self._fired
            ):
                self._fired.add(key_np)
                new_violations.append(
                    Violation(track_id, "no_parking_zone", timestamp_sec, bbox, frame_index)
                )
        else:
            self._dwell[track_id]["no_parking_zone"] = 0

        # ── blocking_crossing ────────────────────────────────────────────
        crossing_zones = checker.zones_by_label("crossing")
        max_overlap = max(
            (checker.overlap_ratio(bbox, z) for z in crossing_zones), default=0.0
        )
        key_cr = (track_id, "blocking_crossing")
        if max_overlap > self.crossing_overlap_threshold:
            self._crossing_streak[track_id] += 1
            if (
                self._crossing_streak[track_id] >= self.crossing_consecutive_frames
                and key_cr not in self._fired
            ):
                self._fired.add(key_cr)
                new_violations.append(
                    Violation(track_id, "blocking_crossing", timestamp_sec, bbox, frame_index)
                )
        else:
            self._crossing_streak[track_id] = 0

        return new_violations
