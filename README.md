# Drishti-AI

Free, open-source road monitoring and traffic analytics with computer vision.
Detects vehicles in traffic video, tracks them, and counts zone occupancy and line crossings.

## Features

- Vehicle detection with YOLO11n (COCO classes: car, motorcycle, bus, truck, person)
- Multi-object tracking with ByteTrack (built into Ultralytics)
- Line-crossing counts with per-class totals and track IDs
- Polygon zone entry/exit counting with ID-safe logic
- Classical CV: preprocessing, MOG2 background subtraction, contours, optical flow
- FastAPI endpoints: health check, zone analysis on sample clip, video upload analysis

## Known limitations

- COCO has no auto-rickshaw class. Auto-rickshaws are detected as truck or car.
- Counts are approximate. ByteTrack can split one vehicle into two IDs, and zone state depends on track continuity.
- No ground-truth evaluation for traffic counts yet. The Kaggle cars-detection evaluation uses custom precision and recall at IoU 0.5, not mAP.
- The zone polygon was hand-picked on one clip.
- Analysis runs synchronously. A 20 second clip takes about 30 seconds on CPU.

## Setup (Windows, PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt