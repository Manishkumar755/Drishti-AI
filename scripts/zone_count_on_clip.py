"""Count vehicles entering and leaving a polygon zone on the traffic clip."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from cv_engine.events.zones import ZoneTracker, bbox_center  # noqa: E402

VIDEO = ROOT / "data" / "samples" / "traffic_clip.mp4"
MODEL = ROOT / "models" / "yolo11n.pt"
OUT_TXT = ROOT / "results" / "zone_summary.txt"

VEHICLE_IDS = [2, 3, 5, 7]  # COCO: car, motorcycle, bus, truck
CONF = 0.35
# Both lanes, as fractions of frame width and height
ZONE_REL = [(0.01, 0.80), (0.01, 0.42), (0.55, 0.22), (0.68, 0.22), (0.93, 0.80), (0.68, 0.80)]


def main() -> None:
    model = YOLO(str(MODEL))
    cap = cv2.VideoCapture(str(VIDEO))
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    polygon = [(x * w, y * h) for x, y in ZONE_REL]
    zone = ZoneTracker(polygon)

    frames = 0
    frame_ids: set[int] = set()  # IDs seen in the most recent frame
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
        frame_ids = set()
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
            ev_before = (zone.entries, zone.exits)
            zone.update(int(tid), bbox_center(x1, y1, x2, y2))
            frame_ids.add(int(tid))
            if (zone.entries, zone.exits) != ev_before:
                print(f"frame={frames} id={int(tid)} entries={zone.entries} exits={zone.exits}")

    still_inside = sum(1 for t in frame_ids if zone._inside.get(t, False))
    print(f"Objects still inside zone at end: {still_inside}")
    cap.release()

    summary = (
        f"Frames: {frames}\n"
        f"Zone entries: {zone.entries}\n"
        f"Zone exits: {zone.exits}\n"
        f"Still inside at end: {still_inside}\n"
    )
    OUT_TXT.parent.mkdir(exist_ok=True)
    OUT_TXT.write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()