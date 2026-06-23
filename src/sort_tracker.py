"""
SORT tracker implemented from scratch.
State vector: [cx, cy, s, r, vcx, vcy, vs]
  cx, cy  = centroid x, y
  s       = scale (bbox area)
  r       = aspect ratio (width/height), treated as constant
  vcx,vcy = centroid velocity
  vs      = scale velocity
Measurement vector: [cx, cy, s, r]
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


# ── Kalman filter ────────────────────────────────────────────────────────────

class KalmanBoxTracker:
    _id_counter = 0

    def __init__(self, bbox: np.ndarray):
        # bbox: [x1, y1, x2, y2]
        KalmanBoxTracker._id_counter += 1
        self.id = KalmanBoxTracker._id_counter

        # State: [cx, cy, s, r, vcx, vcy, vs]
        z = self._bbox_to_z(bbox)
        self.x = np.array([z[0], z[1], z[2], z[3], 0., 0., 0.], dtype=float)

        # State transition (constant velocity)
        self.F = np.eye(7)
        self.F[0, 4] = 1.  # cx += vcx
        self.F[1, 5] = 1.  # cy += vcy
        self.F[2, 6] = 1.  # s  += vs

        # Measurement matrix: observe [cx, cy, s, r]
        self.H = np.zeros((4, 7))
        self.H[0, 0] = 1.
        self.H[1, 1] = 1.
        self.H[2, 2] = 1.
        self.H[3, 3] = 1.

        # Process noise
        self.Q = np.eye(7)
        self.Q[4, 4] = 0.01
        self.Q[5, 5] = 0.01
        self.Q[6, 6] = 0.0001

        # Measurement noise
        self.R = np.eye(4)
        self.R[2, 2] = 10.
        self.R[3, 3] = 10.

        # Initial covariance — high uncertainty on velocities
        self.P = np.eye(7)
        self.P[4, 4] = 1000.
        self.P[5, 5] = 1000.
        self.P[6, 6] = 1000.

        self.time_since_update = 0
        self.hit_streak = 0
        self.age = 0

    # -- Kalman predict step
    def predict(self):
        # Clamp scale to positive
        if self.x[2] + self.x[6] <= 0:
            self.x[6] = 0.
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.time_since_update += 1
        self.age += 1
        return self._z_to_bbox(self.x[:4])

    # -- Kalman update step
    def update(self, bbox: np.ndarray):
        z = self._bbox_to_z(bbox)
        y = z - self.H @ self.x                        # innovation
        S = self.H @ self.P @ self.H.T + self.R        # innovation cov
        K = self.P @ self.H.T @ np.linalg.inv(S)       # Kalman gain
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P
        self.time_since_update = 0
        self.hit_streak += 1

    def get_bbox(self) -> np.ndarray:
        return self._z_to_bbox(self.x[:4])

    @staticmethod
    def _bbox_to_z(bbox: np.ndarray) -> np.ndarray:
        """[x1,y1,x2,y2] -> [cx, cy, s, r]"""
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        cx = bbox[0] + w / 2.
        cy = bbox[1] + h / 2.
        s = w * h
        r = w / float(h) if h > 0 else 1.
        return np.array([cx, cy, s, r], dtype=float)

    @staticmethod
    def _z_to_bbox(z: np.ndarray) -> np.ndarray:
        """[cx, cy, s, r] -> [x1, y1, x2, y2]"""
        s = max(z[2], 1.)
        r = max(z[3], 0.1)
        w = np.sqrt(s * r)
        h = s / w
        x1 = z[0] - w / 2.
        y1 = z[1] - h / 2.
        return np.array([x1, y1, x1 + w, y1 + h], dtype=float)


# ── IoU helper ───────────────────────────────────────────────────────────────

def _iou_matrix(dets: np.ndarray, trks: np.ndarray) -> np.ndarray:
    """Compute IoU between all det/trk pairs. Returns (Ndet x Ntrk) matrix."""
    n, m = len(dets), len(trks)
    iou = np.zeros((n, m), dtype=float)
    for i, d in enumerate(dets):
        for j, t in enumerate(trks):
            xi1 = max(d[0], t[0])
            yi1 = max(d[1], t[1])
            xi2 = min(d[2], t[2])
            yi2 = min(d[3], t[3])
            inter = max(0., xi2 - xi1) * max(0., yi2 - yi1)
            area_d = (d[2] - d[0]) * (d[3] - d[1])
            area_t = (t[2] - t[0]) * (t[3] - t[1])
            union = area_d + area_t - inter
            iou[i, j] = inter / union if union > 0 else 0.
    return iou


# ── SORT tracker ─────────────────────────────────────────────────────────────

class SORTTracker:
    def __init__(self, max_age: int = 3, min_hits: int = 3, iou_threshold: float = 0.3):
        self.max_age = max_age          # frames before unmatched track is deleted
        self.min_hits = min_hits        # hits needed before a track is confirmed
        self.iou_threshold = iou_threshold
        self.trackers: list[KalmanBoxTracker] = []

    def update(self, detections: np.ndarray) -> list[dict]:
        """
        detections: Nx5 array [x1, y1, x2, y2, conf], or empty (0,5).
        Returns list of dicts: {id, bbox: [x1,y1,x2,y2]} for confirmed tracks.
        """
        # Predict existing trackers
        predicted_bboxes = []
        alive = []
        for t in self.trackers:
            pred = t.predict()
            if not np.any(np.isnan(pred)):
                predicted_bboxes.append(pred)
                alive.append(t)
        self.trackers = alive

        # Match detections to trackers
        matched, unmatched_dets = self._match(detections, predicted_bboxes)

        # Update matched trackers
        for det_idx, trk_idx in matched:
            self.trackers[trk_idx].update(detections[det_idx, :4])

        # Create new trackers for unmatched detections
        for det_idx in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(detections[det_idx, :4]))

        # Collect results and prune dead tracks
        results = []
        surviving = []
        for t in self.trackers:
            if t.time_since_update > self.max_age:
                continue
            surviving.append(t)
            if t.hit_streak >= self.min_hits or t.time_since_update == 0:
                bbox = t.get_bbox()
                results.append({
                    "id": t.id,
                    "bbox": bbox.tolist(),
                    "vcx": float(t.x[4]),
                    "vcy": float(t.x[5]),
                })
        self.trackers = surviving
        return results

    def _match(self, dets: np.ndarray, pred_bboxes: list) -> tuple:
        if len(pred_bboxes) == 0:
            return [], list(range(len(dets)))
        if len(dets) == 0:
            return [], []

        trks = np.array(pred_bboxes)
        iou = _iou_matrix(dets[:, :4], trks)
        cost = 1. - iou

        row_ind, col_ind = linear_sum_assignment(cost)

        matched = []
        unmatched_dets = list(range(len(dets)))
        for r, c in zip(row_ind, col_ind):
            if iou[r, c] >= self.iou_threshold:
                matched.append((r, c))
                if r in unmatched_dets:
                    unmatched_dets.remove(r)
        return matched, unmatched_dets
