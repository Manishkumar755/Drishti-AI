"""Run the polygon zone count on a video file and return a summary."""
from __future__ import annotations

import cv2
from ultralytics import YOLO

from cv_engine.events.zones import ZoneTracker, bbox_center

VEHICLE_IDS = [2, 3, 5, 7]  # COCO: car, motorcycle, bus, truck
CONF = 0.35
ZONE_REL = [(0.01, 0.80), (0.01, 0.42), (0.55, 0.22), (0.68, 0.22), (0.93, 0.80), (0.68, 0.80)]


def analyze_zone(video_path: str, model_path: str) -> dict:
    # Fresh model per request, so ByteTrack state never leaks between clips
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")
    try:
        w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        zone = ZoneTracker([(x * w, y * h) for x, y in ZONE_REL])
        frames = 0
        last_ids: set[int] = set()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames += 1
            last_ids = set()
            res = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=VEHICLE_IDS,
                conf=CONF,
                verbose=False,
            )[0]
            if res.boxes is None or res.boxes.id is None:
                continue
            for box, tid in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.id.cpu().numpy()):
                x1, y1, x2, y2 = box
                zone.update(int(tid), bbox_center(x1, y1, x2, y2))
                last_ids.add(int(tid))
    finally:
        cap.release()

    still_inside = sum(1 for t in last_ids if zone._inside.get(t, False))
    return {
        "frames": frames,
        "zone_entries": zone.entries,
        "zone_exits": zone.exits,
        "still_inside_at_end": still_inside,
    }