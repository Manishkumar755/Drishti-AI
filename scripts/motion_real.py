"""Phase 3 real-footage check: MOG2 + contours on a clip from a stationary camera.

Usage (from project root):
    python scripts\motion_real.py
    python scripts\motion_real.py data\samples\my_clip.mp4 800

Second argument is min_area: the smallest blob kept, in pixels at the processed size.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from cv_engine.detection import classical as c  # noqa: E402

DEFAULT_CLIP = ROOT / "data" / "samples" / "traffic_clip.mp4"
OUTPUT_VIDEO = ROOT / "results" / "real_motion.mp4"
PANEL = ROOT / "results" / "real_motion_panel.png"
WARMUP = 60       # MOG2 learns the background during these frames
MAX_WIDTH = 640   # resize wide videos so CPU processing stays fast


def main() -> None:
    clip = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CLIP
    if not clip.is_absolute():
        clip = ROOT / clip
    min_area = int(sys.argv[2]) if len(sys.argv) > 2 else 800
    if not clip.exists():
        raise SystemExit(f"Clip not found: {clip}")

    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise SystemExit(f"OpenCV could not open {clip}. Try converting it to .mp4 (H.264).")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, MAX_WIDTH / src_w)
    size = (int(src_w * scale), int(src_h * scale))

    OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(OUTPUT_VIDEO), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    subtractor = c.make_background_subtractor(history=300, var_threshold=16)
    panel_index = max(WARMUP, total // 2)

    frame_index = 0
    counted = 0
    with_objects = 0
    total_boxes = 0
    panel_saved = False

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if scale < 1.0:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)

        mask = c.clean_mask(c.motion_mask(subtractor, frame), kernel_size=5)
        boxes = c.find_objects(mask, min_area=min_area)

        annotated = frame.copy()
        for x, y, w, h in boxes:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(annotated, f"frame {frame_index}  boxes {len(boxes)}", (6, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        writer.write(annotated)

        if not panel_saved and frame_index == panel_index:
            side_by_side = np.hstack([annotated, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
            cv2.imwrite(str(PANEL), side_by_side)
            panel_saved = True

        if frame_index >= WARMUP:
            counted += 1
            total_boxes += len(boxes)
            if boxes:
                with_objects += 1
        frame_index += 1

    cap.release()
    writer.release()

    print(f"Clip: {clip.name}  ({frame_index} frames, min_area={min_area})")
    print(f"Counted after warm-up: {counted}")
    print(f"Frames with at least one blob: {with_objects}")
    if counted:
        print(f"Average boxes per counted frame: {total_boxes / counted:.2f}")
    print(f"Annotated video: {OUTPUT_VIDEO.relative_to(ROOT)}")
    print(f"Panel (left: boxes, right: mask): {PANEL.relative_to(ROOT)}")


if __name__ == "__main__":
    main()