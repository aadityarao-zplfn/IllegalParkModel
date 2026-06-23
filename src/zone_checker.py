from __future__ import annotations

import numpy as np
from shapely.geometry import Point, Polygon, box as shapely_box
from dataclasses import dataclass, field


@dataclass
class Zone:
    label: str          # "footpath", "no_parking_zone", "crossing"
    polygon: Polygon


class PixelZoneChecker:
    """Checks vehicle bboxes against pixel-coordinate zone polygons."""

    def __init__(self, zones: list[Zone] | None = None):
        self.zones: list[Zone] = zones or []

    def add_zone(self, label: str, points: list[tuple[float, float]]):
        self.zones.append(Zone(label=label, polygon=Polygon(points)))

    def centroid_in_zone(self, bbox: list[float], zone: Zone) -> bool:
        """True if the bbox centroid falls inside the zone polygon."""
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        return zone.polygon.contains(Point(cx, cy))

    def overlap_ratio(self, bbox: list[float], zone: Zone) -> float:
        """Fraction of the bbox area that overlaps with the zone polygon."""
        x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
        if x2 <= x1 or y2 <= y1:
            return 0.0
        vehicle_box = shapely_box(x1, y1, x2, y2)
        bbox_area = vehicle_box.area
        if bbox_area <= 0:
            return 0.0
        intersection = vehicle_box.intersection(zone.polygon).area
        return intersection / bbox_area

    def zones_by_label(self, label: str) -> list[Zone]:
        return [z for z in self.zones if z.label == label]
