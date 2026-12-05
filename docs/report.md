# Drishti-AI: Road Traffic Monitoring with Computer Vision

## 1. Abstract

Drishti-AI is an open-source traffic monitoring prototype. It detects vehicles in road video using YOLO11n, tracks them with ByteTrack, counts line crossings and polygon-zone occupancy, and exposes the zone analysis through a FastAPI service. The project uses only free tools and sources. The main results are a working detection and tracking pipeline, approximate traffic counts on one 20-second clip, and an API that runs the same analysis on an uploaded video. Counts are approximate and are not validated against ground truth.

## 2. Scope and phases

| Phase | Work | Output |
|---|---|---|
| 1 | Environment, dependencies, project scaffold | Python 3.11 venv, PyTorch CPU, Ultralytics 8.4 |
| 2 | Preprocessing module, Kaggle dataset evaluation | 7 unit tests, class-mapped COCO evaluation |
| 3 | Classical CV: MOG2, contours, optical flow | 8 unit tests, motion demo |
| 4 | YOLO detection, ByteTrack tracking, line counting | Tracked video, per-class counts |
| 5 | Polygon zone entry/exit with ID-safe logic | 10 zone unit tests, zone summary |
| 6 | FastAPI: health, zone count, video upload | 3 endpoints, verified on the sample clip |

## 3. Data

- **Kaggle `rahmasleam/cars-detection`** (static images): 878 train, 250 valid, 126 test. Classes: Ambulance, Bus, Car, Motorcycle, Truck. License to be verified on the dataset page.
- **Traffic clip** (`traffic_clip.mp4`): 20 seconds, 606 frames, recorded from a public-road source. Source and license should be recorded before publication.

## 4. Methods

**Detection.** YOLO11n (COCO pretrained) is used with the vehicle classes car (2), motorcycle (3), bus (5), and truck (7). Auto-rickshaws are not a COCO class and are detected as truck or car.

**Tracking.** ByteTrack, built into Ultralytics, assigns IDs across frames.

**Line counting.** A horizontal line at 60% of frame height counts each track ID when its center crosses the line, separately for up and down.

**Zone counting.** A hand-picked polygon covers both lanes. Each track's bounding-box center is tested with ray casting. Three rules make the count robust:
1. The first sighting of an ID only records its state.
2. A state change counts only after 5 consecutive frames on the new side.
3. An exit is counted only if that ID's entry was counted.

**Classical CV.** Preprocessing (grayscale, blur, CLAHE, thresholds), MOG2 background subtraction, contours, and Farneback optical flow. MOG2 is used only as a motion helper, not as a vehicle detector.

## 5. Results

### 5.1 Detection on Kaggle test split (custom metric)

Precision and recall at IoU 0.5 and confidence 0.25, after mapping COCO classes to dataset classes. This is not mAP.

| Class | GT | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|---|
| Bus | 38 | 34 | 18 | 4 | 0.654 | 0.895 |
| Car | 150 | 100 | 50 | 50 | 0.667 | 0.667 |
| Motorcycle | 32 | 22 | 6 | 10 | 0.786 | 0.688 |
| Truck | 20 | 16 | 52 | 4 | 0.235 | 0.800 |
| **Mean (4 classes)** | | | | | **0.585** | **0.762** |

Ambulance is not evaluated, because COCO has no equivalent class.

### 5.2 Speed (CPU)

- YOLO11n inference: about 38.6 ms per frame (one run on the traffic clip).

### 5.3 Tracking and line counts (one run on traffic clip)

| Class | Down | Up |
|---|---|---|
| Car | 6 | 0 |
| Motorcycle | 27 | 2 |
| Person | 15 | 1 |
| Truck | 6 | 0 |
| Bus | 0 | 0 |

These are upper bounds. ByteTrack can split one vehicle into two IDs.

### 5.4 Zone occupancy (final version, same clip)

| Metric | Value |
|---|---|
| Frames | 606 |
| Zone entries | 11 |
| Zone exits | 1 |
| Still inside at last frame | 6 |

The same numbers come from the script (`zone_summary.txt`) and from the API (`/zones/count` and `/zones/upload`). Ground truth was not counted by hand, so the accuracy of these numbers is unknown.

### 5.5 Tests

25 unit tests cover preprocessing, classical CV, and zone logic (`python -m pytest -q`). Tests check geometry and counting rules, not detection accuracy.

## 6. Limitations

- **Auto-rickshaws** are not a separate class. They are detected as truck or car, which hurts counts in the Indian traffic context this project targets.
- **Counts are approximate.** ByteTrack ID switches and a hand-chosen zone polygon affect entries and exits. Ground truth is not available for the clip.
- **Detection metric** is custom precision and recall, not mAP, and it is measured on a dataset whose domain differs from the clip.
- **Single clip** was used for zone tuning. The polygon may not transfer to other cameras.
- **Synchronous API.** A 20-second clip takes about 30 seconds on CPU. The API blocks during processing.
- **License.** Ultralytics YOLO is AGPL-3.0. Commercial use needs a license review or a permissive alternative (for example YOLOX, Apache-2.0).

## 7. Future work

- Build a small hand-labelled ground-truth set from the clip, and report counting accuracy (MAE per frame, entry/exit error).
- Train or fine-tune a custom auto-rickshaw class on a dataset with a clear license.
- Add direction (in/out) and stationary-vehicle timers.
- Move analysis to a background job with a progress endpoint.
- Frontend upload page and deployment on a free tier.

## 8. Reproduce

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python scripts\zone_count_on_clip.py
python -m uvicorn app.main:app --app-dir backend --reload
```

Model weights are downloaded by Ultralytics. The sample clip is not tracked in git.