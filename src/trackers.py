"""
Tracker backends with a common interface.

SortTracker  — wraps the from-scratch SORT implementation (default).
DeepSortTracker — wraps deep-sort-realtime; adds appearance embedding so the
                  same vehicle keeps one ID through occlusions instead of SORT's
                  purely motion-based re-ID.

Both return the same list[dict] format:
  {"id": int, "bbox": [x1,y1,x2,y2], "vcx": float, "vcy": float}
DeepSORT does not expose Kalman velocities, so vcx/vcy are always 0.0 there.
"""
from __future__ import annotations

import numpy as np
from sort_tracker import SORTTracker as _SORT


class BaseTracker:
    def update(
        self, detections: np.ndarray, frame: np.ndarray | None = None
    ) -> list[dict]:
        raise NotImplementedError


class SortTracker(BaseTracker):
    def __init__(self, max_age: int = 25, min_hits: int = 2, iou_threshold: float = 0.3):
        self._tracker = _SORT(max_age=max_age, min_hits=min_hits, iou_threshold=iou_threshold)

    def update(
        self, detections: np.ndarray, frame: np.ndarray | None = None
    ) -> list[dict]:
        return self._tracker.update(detections)


class DeepSortTracker(BaseTracker):
    def __init__(self, max_age: int = 30, n_init: int = 3, reid_threshold: float = 0.3):
        try:
            from deep_sort_realtime.deepsort_tracker import DeepSort
        except ImportError:
            raise ImportError(
                "deep-sort-realtime is required. Install with: pip install deep-sort-realtime"
            )
        self._tracker = DeepSort(max_age=max_age, n_init=n_init, max_cosine_distance=reid_threshold)

    def update(
        self, detections: np.ndarray, frame: np.ndarray | None = None
    ) -> list[dict]:
        if len(detections) == 0:
            raw = []
        else:
            # deep-sort-realtime expects ([x1,y1,w,h], conf, class_name)
            raw = [
                ([d[0], d[1], d[2] - d[0], d[3] - d[1]], float(d[4]), None)
                for d in detections
            ]

        tracks = self._tracker.update_tracks(raw, frame=frame)
        results = []
        for t in tracks:
            if not t.is_confirmed():
                continue
            x1, y1, x2, y2 = t.to_tlbr()
            results.append({
                "id": t.track_id,
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "vcx": 0.0,
                "vcy": 0.0,
            })
        return results


def make_tracker(backend: str, reid_threshold: float = 0.3) -> BaseTracker:
    """Factory: 'sort' or 'deepsort'."""
    if backend == "deepsort":
        return DeepSortTracker(reid_threshold=reid_threshold)
    return SortTracker()
