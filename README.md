# Illegal Parking Detector

A Streamlit app that detects illegal parking violations in traffic footage using YOLOv8 object detection, SORT tracking, and user-defined zone polygons.

## What it does

1. **Upload** a `.mp4` or `.mov` video clip
2. **Draw zones** on the first frame — footpath, no-parking zone, or pedestrian crossing
3. **Run** the detection pipeline — vehicles are tracked across frames and flagged if they dwell in a violation zone too long
4. **Review results** — violation table, crop thumbnails, an annotated frame viewer, and an exportable annotated video

Violations are deduplicated across SORT track-ID re-assignments so the same vehicle isn't counted multiple times.

## Setup

**Requirements:** Python 3.10+

```bash
git clone https://github.com/aadityarao-zplfn/IllegalParkModel.git
cd IllegalParkModel
pip install -r requirements.txt
```

## Running

```bash
py -m streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

## Violation types

| Type | Trigger |
|---|---|
| `footpath_parking` | Vehicle in footpath zone for ≥ 3 seconds |
| `no_parking_zone` | Vehicle in no-parking zone for ≥ 5 seconds (configurable in sidebar) |
| `blocking_crossing` | Vehicle overlapping a crossing zone by ≥ 15% for ≥ 2 frames |

## Output files

All output is written to the `output/` folder (gitignored):

| File | Description |
|---|---|
| `output/violations.json` | Deduplicated violations |
| `output/violations_raw.json` | All raw violation events before deduplication |
| `output/crops/` | Cropped thumbnail images of each flagged vehicle |
| `output/annotated.mp4` | Annotated video (exported manually via the UI) |

## Model

Uses `yolov8n.pt` (YOLOv8 nano) via [Ultralytics](https://github.com/ultralytics/ultralytics) for vehicle detection.
