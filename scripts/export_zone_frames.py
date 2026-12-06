"""Save snapshots of the clip with the zone polygon drawn, for manual counting."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "data" / "samples" / "traffic_clip.mp4"
OUT_DIR = ROOT / "results" / "zone_frames"
EVERY = 30

# Same polygon as clip_analysis.py
ZONE_REL = [(0.01, 0.80), (0.01, 0.42), (0.55, 0.22), (0.68, 0.22), (0.93, 0.80), (0.68, 0.80)]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(VIDEO))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    polygon = np.array([(int(x * w), int(y * h)) for x, y in ZONE_REL], dtype=np.int32)

    idx = 0
    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % EVERY == 0:
            overlay = frame.copy()
            cv2.polylines(overlay, [polygon], isClosed=True, color=(0, 255, 255), thickness=3)
            cv2.putText(overlay, f"frame {idx}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.imwrite(str(OUT_DIR / f"frame_{idx:05d}.jpg"), overlay)
            saved += 1
        idx += 1
    cap.release()
    print(f"Saved {saved} frames to {OUT_DIR}")


if __name__ == "__main__":
    main()