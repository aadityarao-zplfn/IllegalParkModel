from __future__ import annotations

from dataclasses import dataclass
from zone_checker import PixelZoneChecker, Zone


@dataclass
class Violation:
    track_id: int
    violation_type: str   # footpath_parking | no_parking_zone | blocking_crossing
    timestamp_sec: float
    bbox: list[float]
    frame_index: int


class ViolationTracker:
    """
    Stateful per-track dwell counter and dedup registry.
    One instance lives for the whole video.
    """

    def __init__(
        self,
        fps: float,
        no_parking_dwell_sec: float = 5.0,
        footpath_dwell_sec: float = 3.0,
        crossing_overlap_threshold: float = 0.15,
        crossing_consecutive_frames: int = 2,
    ):
        self.fps = fps
        self.no_parking_dwell_sec = no_parking_dwell_sec
        self.footpath_dwell_sec = footpath_dwell_sec
        self.crossing_overlap_threshold = crossing_overlap_threshold
        self.crossing_consecutive_frames = crossing_consecutive_frames

        # {track_id: {violation_type: frames_in_zone}}
        self._dwell: dict[int, dict[str, int]] = {}
        # {track_id: consecutive crossing frames}
        self._crossing_streak: dict[int, int] = {}
        # Already-fired violations — set of (track_id, violation_type)
        self._fired: set[tuple[int, str]] = set()

    def _ensure_track(self, track_id: int):
        if track_id not in self._dwell:
            self._dwell[track_id] = {
                "footpath_parking": 0,
                "no_parking_zone": 0,
            }
        if track_id not in self._crossing_streak:
            self._crossing_streak[track_id] = 0

    def update(
        self,
        track_id: int,
        bbox: list[float],
        frame_index: int,
        checker: PixelZoneChecker,
    ) -> list[Violation]:
        """
        Called once per active track per frame.
        Returns a list of newly-fired Violation objects (0 or more).
        """
        self._ensure_track(track_id)
        timestamp_sec = frame_index / self.fps
        new_violations: list[Violation] = []

        # ── footpath_parking ─────────────────────────────────────────────
        footpath_zones = checker.zones_by_label("footpath")
        in_footpath = any(checker.centroid_in_zone(bbox, z) for z in footpath_zones)
        key_fp = (track_id, "footpath_parking")
        if in_footpath:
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
        in_np = any(checker.centroid_in_zone(bbox, z) for z in np_zones)
        key_np = (track_id, "no_parking_zone")
        if in_np:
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
