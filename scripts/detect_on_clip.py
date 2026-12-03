"""Phase 4: run pretrained YOLO11n on a clip, draw road-class boxes, and save per-frame detections.

Outputs:
    results/yolo_clip.mp4         annotated video
    results/yolo_detections.csv   one row per detection (frame, class, confidence, box)
    results/yolo_summary.txt      counts per class and timing

Usage:
    python scripts\\detect_on_clip.py
    python scripts\\detect_on_clip.py data\\samples\\traffic_clip.mp4 0.35
"""
import csv
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from cv_engine.detection.yolo import VehicleDetector  # noqa: E402  # type: ignore[reportMissingImports]

WEIGHTS = ROOT / "models" / "yolo11n.pt"
DEFAULT_CLIP = ROOT / "data" / "samples" / "traffic_clip.mp4"
OUT_VIDEO = ROOT / "results" / "yolo_clip.mp4"
OUT_CSV = ROOT / "results" / "yolo_detections.csv"
OUT_SUMMARY = ROOT / "results" / "yolo_summary.txt"
MAX_WIDTH = 640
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
    scale = min(1.0, MAX_WIDTH / src_w)
    size = (int(src_w * scale), int(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) * scale))

    OUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(OUT_VIDEO), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    detector = VehicleDetector(WEIGHTS, conf=conf, imgsz=640)

    class_counts: Counter = Counter()
    per_frame_counts: list[int] = []
    inference_ms: list[float] = []
    frame_index = 0

    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        csv_writer = csv.writer(fh)
        csv_writer.writerow(["frame", "class", "confidence", "x1", "y1", "x2", "y2"])

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if scale < 1.0:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)

            start = time.perf_counter()
            detections = detector.detect(frame)
            inference_ms.append((time.perf_counter() - start) * 1000)

            per_frame_counts.append(len(detections))
            for d in detections:
                class_counts[d.class_name] += 1
                csv_writer.writerow([frame_index, d.class_name, f"{d.confidence:.3f}",
                                     f"{d.x1:.1f}", f"{d.y1:.1f}", f"{d.x2:.1f}", f"{d.y2:.1f}"])
                color = COLORS.get(d.class_name, (255, 255, 255))
                cv2.rectangle(frame, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), color, 2)
                cv2.putText(frame, f"{d.class_name} {d.confidence:.2f}",
                            (int(d.x1), max(12, int(d.y1) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

            cv2.putText(frame, f"frame {frame_index}  objects {len(detections)}", (6, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            writer.write(frame)
            frame_index += 1

    cap.release()
    writer.release()

    avg_ms = sum(inference_ms) / len(inference_ms) if inference_ms else 0.0
    avg_objects = sum(per_frame_counts) / len(per_frame_counts) if per_frame_counts else 0.0
    summary_lines = [
        f"Clip: {clip.name}",
        f"Frames: {frame_index}",
        f"Confidence threshold: {conf}",
        f"Average inference time per frame: {avg_ms:.1f} ms (CPU)",
        f"Average detections per frame: {avg_objects:.2f}",
        "Detections per class (all frames):",
    ]
    summary_lines += [f"  {name}: {count}" for name, count in class_counts.most_common()]
    OUT_SUMMARY.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("\n".join(summary_lines))
    print(f"\nAnnotated video: {OUT_VIDEO.relative_to(ROOT)}")
    print(f"Detections CSV:  {OUT_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()