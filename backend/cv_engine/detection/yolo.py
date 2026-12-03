"""YOLO11n vehicle detection and ByteTrack tracking, restricted to road-relevant COCO classes.

COCO ids used: 0 person, 1 bicycle, 2 car, 3 motorcycle, 5 bus, 7 truck.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROAD_CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    track_id: int | None = None

    @property
    def class_name(self) -> str:
        return ROAD_CLASSES[self.class_id]

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


class VehicleDetector:
    """Wraps a pretrained Ultralytics model. detect() gives boxes, track() gives boxes with IDs."""

    def __init__(self, weights: Path, conf: float = 0.35, imgsz: int = 640) -> None:
        self.model = YOLO(str(weights))
        self.conf = conf
        self.imgsz = imgsz

    def _parse(self, result, with_ids: bool) -> list[Detection]:
        boxes = result.boxes
        if with_ids and boxes.id is not None:
            ids = boxes.id.int().tolist()
        else:
            ids = [None] * len(boxes)
        detections = []
        for box, cls, conf, tid in zip(boxes.xyxy.tolist(), boxes.cls.tolist(),
                                       boxes.conf.tolist(), ids):
            detections.append(Detection(*box, float(conf), int(cls), tid))
        return detections

    def detect(self, frame: np.ndarray) -> list[Detection]:
        result = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz,
                                    classes=list(ROAD_CLASSES), verbose=False)[0]
        return self._parse(result, with_ids=False)

    def track(self, frame: np.ndarray) -> list[Detection]:
        # persist=True keeps tracker state between calls, so IDs carry across frames.
        result = self.model.track(frame, persist=True, tracker="bytetrack.yaml",
                                  conf=self.conf, imgsz=self.imgsz,
                                  classes=list(ROAD_CLASSES), verbose=False)[0]
        return self._parse(result, with_ids=True)