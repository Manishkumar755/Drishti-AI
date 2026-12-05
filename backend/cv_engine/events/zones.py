"""Polygon zone utilities for counting objects entering and leaving a region."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

Point = tuple[float, float]


def bbox_center(x1: float, y1: float, x2: float, y2: float) -> Point:
    """Center of a bounding box, used as the object's position in the frame."""
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def point_in_polygon(point: Point, polygon: Sequence[Point]) -> bool:
    """Ray casting test. Points exactly on an edge may fall either way."""
    if len(polygon) < 3:
        raise ValueError("polygon needs at least 3 points")
    x, y = point
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


@dataclass
class ZoneTracker:
    """Counts entries and exits per object ID. A state change counts only after
    `min_frames` consecutive frames on the new side. An exit is counted only for
    an ID whose entry was counted, so exits never exceed entries."""

    polygon: Sequence[Point]
    min_frames: int = 5
    entries: int = 0
    exits: int = 0
    _inside: dict[int, bool] = field(default_factory=dict)
    _streak: dict[int, int] = field(default_factory=dict)
    _entry_counted: dict[int, bool] = field(default_factory=dict)

    def update(self, track_id: int, center: Point) -> None:
        now_inside = point_in_polygon(center, self.polygon)
        if track_id not in self._inside:
            # First sighting: only record the state, no entry or exit yet
            self._inside[track_id] = now_inside
            self._streak[track_id] = 0
            self._entry_counted[track_id] = False
            return
        if now_inside == self._inside[track_id]:
            self._streak[track_id] = 0
            return
        self._streak[track_id] = self._streak.get(track_id, 0) + 1
        if self._streak[track_id] < self.min_frames:
            return
        if now_inside:
            self.entries += 1
            self._entry_counted[track_id] = True
        elif self._entry_counted.get(track_id, False):
            self.exits += 1
            self._entry_counted[track_id] = False
        self._inside[track_id] = now_inside
        self._streak[track_id] = 0