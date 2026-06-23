from __future__ import annotations

import math
from pathlib import Path

from PIL import Image
import imagehash

PHASH_THRESHOLD = 8       # max hamming distance to call two crops "same vehicle"
CENTROID_THRESHOLD = 80   # pixels
TIME_THRESHOLD = 30       # seconds
IOU_THRESHOLD = 0.30      # min bbox IoU to merge (catches large vehicles where centroid shift > 80px)


def _centroid(bbox: list[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2, (y1 + y2) / 2


def _iou(b1: list[float], b2: list[float]) -> float:
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0.0:
        return 0.0
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (a1 + a2 - inter)


def _centroid_dist(b1: list[float], b2: list[float]) -> float:
    cx1, cy1 = _centroid(b1)
    cx2, cy2 = _centroid(b2)
    return math.hypot(cx1 - cx2, cy1 - cy2)


class _UnionFind:
    def __init__(self, n: int):
        self._parent = list(range(n))
        self._rank = [0] * n

    def find(self, x: int) -> int:
        while self._parent[x] != x:
            self._parent[x] = self._parent[self._parent[x]]
            x = self._parent[x]
        return x

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self._rank[rx] < self._rank[ry]:
            rx, ry = ry, rx
        self._parent[ry] = rx
        if self._rank[rx] == self._rank[ry]:
            self._rank[rx] += 1


def _load_hash(crop_path: str, crops_dir: Path) -> imagehash.ImageHash | None:
    p = Path(crop_path)
    if not p.exists():
        p = crops_dir / p.name
    try:
        return imagehash.phash(Image.open(p).convert("RGB"))
    except Exception:
        return None


def dedup(violations: list[dict], crops_dir: str) -> list[dict]:
    """
    Collapse duplicate violations produced by SORT track-ID fragmentation.

    Two violations are considered the same physical vehicle (within the same
    violation_type) when EITHER:
      - Their crop perceptual-hash distance is <= PHASH_THRESHOLD (primary), OR
      - Their bbox centroids are within CENTROID_THRESHOLD px AND their
        timestamps are within TIME_THRESHOLD seconds (fallback).

    Groups are built transitively via union-find so A-B-C chains are handled
    correctly even when A and C don't directly match.

    Returns a deduplicated list sorted by timestamp_sec.  Each entry gains:
      duplicate_count      — how many raw entries collapsed into this one
      merged_track_ids     — list of all original track_ids in the group
    """
    if not violations:
        return []

    crops_path = Path(crops_dir)
    n = len(violations)

    hashes = [_load_hash(v["crop_path"], crops_path) for v in violations]
    uf = _UnionFind(n)

    for i in range(n):
        for j in range(i + 1, n):
            if violations[i]["violation_type"] != violations[j]["violation_type"]:
                continue

            # Primary: visual similarity
            if hashes[i] is not None and hashes[j] is not None:
                if (hashes[i] - hashes[j]) <= PHASH_THRESHOLD:
                    uf.union(i, j)
                    continue

            # Secondary: bbox overlap (robust for large vehicles where centroid shift > threshold)
            if _iou(violations[i]["bbox"], violations[j]["bbox"]) >= IOU_THRESHOLD:
                uf.union(i, j)
                continue

            # Fallback: spatio-temporal proximity
            dist = _centroid_dist(violations[i]["bbox"], violations[j]["bbox"])
            dt = abs(violations[i]["timestamp_sec"] - violations[j]["timestamp_sec"])
            if dist <= CENTROID_THRESHOLD and dt <= TIME_THRESHOLD:
                uf.union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(i)

    result: list[dict] = []
    for indices in groups.values():
        indices.sort(key=lambda i: violations[i]["timestamp_sec"])
        rep = dict(violations[indices[0]])
        rep["duplicate_count"] = len(indices)
        rep["merged_track_ids"] = [violations[i]["track_id"] for i in indices]
        result.append(rep)

    result.sort(key=lambda v: v["timestamp_sec"])
    return result
