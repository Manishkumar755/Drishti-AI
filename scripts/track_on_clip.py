"""Phase 4 part 2: ByteTrack tracking on a clip, unique vehicle IDs and line-crossing counts.

Outputs:
    results/tracked_clip.mp4    annotated video with track IDs and trails
    results/tracks.csv          one row per tracked detection
    results/track_summary.txt   unique IDs per class and line crossings

Usage:
    python scripts\\track_on_clip.py
    python scripts\\track_on_clip.py data\\samples\\traffic_clip.mp4 0.35
"""
import csv
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from cv_engine.detection.yolo import VehicleDetector  # noqa: E402

WEIGHTS = ROOT / "models" / "yolo11n.pt"
DEFAULT_CLIP = ROOT / "data" / "samples" / "traffic_clip.mp4"
OUT_VIDEO = ROOT / "results" / "tracked_clip.mp4"
OUT_CSV = ROOT / "results" / "tracks.csv"
OUT_SUMMARY = ROOT / "results" / "track_summary.txt"
MAX_WIDTH = 640
TRAIL_LEN = 1      # how many past centers to draw per vehicle
LINE_Y_RATIO = 0.6    # counting line at 60% of frame height
COLORS = {"person": (255, 200, 0), "bicycle": (0, 200, 255), "car": (0, 255, 0),
          "motorcycle": (0, 128, 255), "bus": (255, 0, 255), "truck": (0, 0, 255)}


def main() -> None:
    clip = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CLIP
    if not clip.is_absolute():
        clip = ROOT / clip
    conf = float(sys.argv[2]) if len(sys.argv) > 2 else 0.35
    if not clip.exists():
        raise SystemExit(f"Clip not found: {clip}")

    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise SystemExit(f"OpenCV could not open {clip}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, MAX_WIDTH / src_w)
    size = (int(src_w * scale), int(src_h * scale))
    line_y = int(size[1] * LINE_Y_RATIO)

    OUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(OUT_VIDEO), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    detector = VehicleDetector(WEIGHTS, conf=conf, imgsz=640)

    unique_ids: dict[str, set[int]] = defaultdict(set)
    trails: dict[int, list[tuple[int, int]]] = defaultdict(list)
    last_y: dict[int, float] = {}
    crossings_down: Counter = Counter()
    crossings_up: Counter = Counter()
    track_times: list[float] = []
    frame_index = 0

    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        csv_writer = csv.writer(fh)
        csv_writer.writerow(["frame", "track_id", "class", "confidence", "x1", "y1", "x2", "y2"])

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if scale < 1.0:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)

            start = time.perf_counter()
            detections = detector.track(frame)
            track_times.append((time.perf_counter() - start) * 1000)

            for d in detections:
                color = COLORS.get(d.class_name, (255, 255, 255))
                cx, cy = d.center
                if d.track_id is not None:
                    unique_ids[d.class_name].add(d.track_id)
                    trail = trails[d.track_id]
                    trail.append((int(cx), int(cy)))
                    del trail[:-TRAIL_LEN]

                    prev = last_y.get(d.track_id)
                    if prev is not None:
                        if prev < line_y <= cy:
                            crossings_down[d.class_name] += 1
                        elif prev >= line_y > cy:
                            crossings_up[d.class_name] += 1
                    last_y[d.track_id] = cy

                    if len(trail) > 1:
                        pts = np.array(trail, dtype=np.int32).reshape((-1, 1, 2))
                        cv2.polylines(frame, [pts], False, color, 2)

                csv_writer.writerow([frame_index, d.track_id, d.class_name, f"{d.confidence:.3f}",
                                     f"{d.x1:.1f}", f"{d.y1:.1f}", f"{d.x2:.1f}", f"{d.y2:.1f}"])
                cv2.rectangle(frame, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), color, 2)
                label = f"ID {d.track_id} {d.class_name}" if d.track_id is not None else d.class_name
                cv2.putText(frame, label, (int(d.x1), max(12, int(d.y1) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

            cv2.line(frame, (0, line_y), (size[0], line_y), (0, 255, 255), 1)
            total_unique = sum(len(s) for s in unique_ids.values())
            cv2.putText(frame, f"frame {frame_index}  active {len(detections)}  unique {total_unique}",
                        (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            writer.write(frame)
            frame_index += 1

    cap.release()
    writer.release()

    avg_ms = sum(track_times) / len(track_times) if track_times else 0.0
    summary_lines = [
        f"Clip: {clip.name}",
        f"Frames: {frame_index}",
        f"Confidence threshold: {conf}",
        f"Average tracking time per frame: {avg_ms:.1f} ms (CPU)",
        "Unique track IDs per class:",
    ]
    summary_lines += [f"  {name}: {len(ids)}" for name, ids in sorted(unique_ids.items())]
    summary_lines.append(f"Line crossings (line at {int(LINE_Y_RATIO * 100)}% height):")
    for name in sorted(set(crossings_down) | set(crossings_up)):
        summary_lines.append(f"  {name}: down {crossings_down[name]}, up {crossings_up[name]}")
    summary_lines.append("Note: ByteTrack can split one vehicle into two IDs when it is occluded, "
                         "so unique IDs are an upper bound, not an exact count.")
    OUT_SUMMARY.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("\n".join(summary_lines))
    print(f"\nTracked video: {OUT_VIDEO.relative_to(ROOT)}")
    print(f"Tracks CSV:    {OUT_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()