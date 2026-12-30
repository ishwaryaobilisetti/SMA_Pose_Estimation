# Infant Video Pose Extraction (CPU-only)

Automated pipeline that downloads a small number of publicly accessible infant movement videos
from the Chambers et al. research dataset and extracts 17 COCO body keypoints per person using
the pretrained `yolov8n-pose.pt` model on CPU.

## Source of videos

- Research code: https://github.com/cchamber/Infant_movement_assessment
- Verified YouTube URL list: Figshare DOI `10.6084/m9.figshare.8161430` (`URL_pose_dataset.csv`),
  fetched via the Figshare API and cached to `data/url_pose_dataset.csv`.
- Only up to 5 (max 10) unique, publicly accessible videos are downloaded. Each clip is trimmed
  to the infant segment annotated in the research metadata (capped at 40 seconds) and verified
  with OpenCV before use.

## Setup

```powershell
python -m venv --system-site-packages .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The virtual environment reuses an existing CPU PyTorch/OpenCV installation when present.
The model weight `models/yolov8n-pose.pt` is downloaded automatically on first use if missing.

## Run

```powershell
.venv\Scripts\python.exe main.py
```

Useful options: `--target 5`, `--sample-fps 2.0`, `--conf 0.25`, `--skip-download`.

## Outputs

- `data/raw_videos/`: downloaded and verified MP4 clips
- `data/video_manifest.csv`: source URL, segment times, verification and status for every attempt
- `data/pose_csv/video_XX_pose.csv`: per-video keypoints (`video_name, frame_number, timestamp_seconds, person_id, keypoint_name, x, y, confidence`)
- `data/pose_csv/all_videos_pose.csv`: combined keypoint table
- `outputs/annotated_videos/`: sampled frames with detected skeletons overlaid
- `outputs/visualizations/`: per-video and combined skeleton contact sheets
- `outputs/pose_extraction_report.txt`: counts, detection rate, per-video timing and failures

Keypoint coordinates are in the resized frame coordinate system (maximum dimension 640 px,
aspect ratio preserved). Frames without a detection get no skeleton.

## Limitations

`yolov8n-pose.pt` is a general human pose model trained mostly on adults, not an infant-specific
model; detection quality on infants varies and failures are reported honestly. This pipeline only
extracts pose keypoints and does not detect, classify, or predict SMA.
