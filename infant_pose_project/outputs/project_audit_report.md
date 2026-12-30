# Complete Technical Audit — Infant Pose Extraction Project

Audit scope: read-only inspection of `C:\Users\obili\OneDrive\Desktop\4th_year_project\Pose_Estimation\infant_pose_project`.
No existing files were modified, deleted, downloaded, reinstalled, or reprocessed. The only new file created is this report (`outputs/project_audit_report.md`), as requested.
All numbers below were verified from actual files/code/outputs on disk; anything not verifiable is explicitly marked **Not verified**.

---

## 1. Executive Summary

- The project implements a working, CPU-only, 5-video infant pose-extraction pipeline using the pretrained `yolov8n-pose.pt` model with Ultralytics 8.4.266 and OpenCV 4.11.0.
- 5 publicly accessible infant movement videos from the Chambers et al. research dataset (Figshare DOI `10.6084/m9.figshare.8161430`, `URL_pose_dataset.csv`) were downloaded, trimmed to curated infant segments (<=40 s), and fully decoded without errors (total 6175 decoded frames across 5 clips).
- Pose extraction sampled 2 frames/second: 357 sampled frames, 344 frames with at least one pose detection (96.36%), 6154 keypoint rows across 6 CSV files (5 per-video + 1 combined).
- All 17 COCO keypoints are present in a consistent order for every detected person every frame; x, y, confidence are stored in pixel coordinates of the (<=640 px) frame.
- Key gaps for ST-GCN graph construction: **no person tracking** (`person_id` is a per-frame detection index), **no explicit missing-detection/mask arrays**, **no coordinate normalization**, **no adjacency matrix saved**, **13 sampled frames in `video_04` have no detection**, and **484 stored keypoints have confidence < 0.25**.
- Visual appearance of skeletons (joint connection correctness, false detections, positioning) is **Not verified** because image content cannot be inspected in this environment; file integrity, dimensions, decodability, and drawing logic were verified programmatically.
- This project performs pose extraction only; it does not contain clinical labels, an SMA classifier, or any graph construction code.

---

## 2. Actual Project Folder Structure

Root: `infant_pose_project/` (also contains a `.venv/` virtual environment directory; its internal files are excluded from the counts below).
Total project files outside `.venv`: **34** (35 after this audit report).

| Path (relative to `infant_pose_project/`) | Type | Extension | Size (bytes) |
|---|---|---|---:|
| `main.py` | file | `.py` | 5847 |
| `README.md` | file | `.md` | 2298 |
| `requirements.txt` | file | `.txt` | 64 |
| `data/` (2 files) | dir | — | — |
| `data/url_pose_dataset.csv` | file | `.csv` | 6627 |
| `data/video_manifest.csv` | file | `.csv` | 2304 |
| `data/pose_csv/` (6 files) | dir | — | — |
| `data/pose_csv/all_videos_pose.csv` | file | `.csv` | 329172 |
| `data/pose_csv/video_01_pose.csv` | file | `.csv` | 74496 |
| `data/pose_csv/video_02_pose.csv` | file | `.csv` | 76134 |
| `data/pose_csv/video_03_pose.csv` | file | `.csv` | 71694 |
| `data/pose_csv/video_04_pose.csv` | file | `.csv` | 22700 |
| `data/pose_csv/video_05_pose.csv` | file | `.csv` | 84476 |
| `data/raw_videos/` (5 files) | dir | — | — |
| `data/raw_videos/video_01.mp4` | file | `.mp4` | 7470729 |
| `data/raw_videos/video_02.mp4` | file | `.mp4` | 5002458 |
| `data/raw_videos/video_03.mp4` | file | `.mp4` | 3597816 |
| `data/raw_videos/video_04.mp4` | file | `.mp4` | 3496050 |
| `data/raw_videos/video_05.mp4` | file | `.mp4` | 7439820 |
| `models/` (1 file) | dir | — | — |
| `models/yolov8n-pose.pt` | file | `.pt` | 6832633 |
| `src/` (3 files) | dir | — | — |
| `src/download_videos.py` | file | `.py` | 10434 |
| `src/extract_poses.py` | file | `.py` | 7749 |
| `src/visualize_poses.py` | file | `.py` | 9014 |
| `outputs/` (3 files before audit; 4 after) | dir | — | — |
| `outputs/extraction_stats.json` | file | `.json` | 1643 |
| `outputs/pose_extraction_report.txt` | file | `.txt` | 2211 |
| `outputs/visualization_stats.json` | file | `.json` | 2163 |
| `outputs/project_audit_report.md` | file | `.md` | this report |
| `outputs/annotated_videos/` (5 files) | dir | — | — |
| `outputs/annotated_videos/video_01_annotated.mp4` | file | `.mp4` | 1604264 |
| `outputs/annotated_videos/video_02_annotated.mp4` | file | `.mp4` | 1499188 |
| `outputs/annotated_videos/video_03_annotated.mp4` | file | `.mp4` | 980682 |
| `outputs/annotated_videos/video_04_annotated.mp4` | file | `.mp4` | 827240 |
| `outputs/annotated_videos/video_05_annotated.mp4` | file | `.mp4` | 1780683 |
| `outputs/visualizations/` (6 files) | dir | — | — |
| `outputs/visualizations/all_videos_contact_sheet.png` | file | `.png` | 1235892 |
| `outputs/visualizations/video_01_skeleton_sheet.png` | file | `.png` | 1636449 |
| `outputs/visualizations/video_02_skeleton_sheet.png` | file | `.png` | 1468375 |
| `outputs/visualizations/video_03_skeleton_sheet.png` | file | `.png` | 1123001 |
| `outputs/visualizations/video_04_skeleton_sheet.png` | file | `.png` | 1782775 |
| `outputs/visualizations/video_05_skeleton_sheet.png` | file | `.png` | 1597234 |

File counts by folder: `data` 2, `data/raw_videos` 5, `data/pose_csv` 6, `models` 1, `src` 3, `outputs` 3 (+1 audit report), `outputs/annotated_videos` 5, `outputs/visualizations` 6.
Extensions present: `.py`, `.txt`, `.md`, `.csv`, `.pt`, `.mp4`, `.json`, `.png`. No `.npy` files exist.

---

## 3. Video Dataset Statistics

Verified by opening each file with OpenCV 4.11.0 and decoding **every** frame. All 5 videos opened and decoded completely; 0 corrupted/incomplete videos. Codec FourCC for all 5: `FMP4` (re-encoded by `cv2.VideoWriter` with `mp4v` during segment trimming in `src/download_videos.py:183-222`).

| Filename | Size (bytes) | Duration (s) | Resolution | FPS | Total/decoded frames | OpenCV open | Frames decoded | Source URL (from manifest) |
|---|---:|---:|---|---:|---:|---|---|---|
| `video_01.mp4` | 7470729 | 40.040 | 640x360 | 29.970 | 1200 | Yes | 1200/1200 | `https://www.youtube.com/watch?v=i0UsldY4Ue4` |
| `video_02.mp4` | 5002458 | 40.040 | 640x360 | 29.970 | 1200 | Yes | 1200/1200 | `https://www.youtube.com/watch?v=-jPCnDj2Xec` |
| `video_03.mp4` | 3597816 | 38.067 | 480x360 | 30.000 | 1142 | Yes | 1142/1142 | `https://www.youtube.com/watch?v=VBooggBCKbI` |
| `video_04.mp4` | 3496050 | 18.060 | 640x360 | 23.976 | 433 | Yes | 433/433 | `https://www.youtube.com/watch?v=rPt8wwFfO2Q` |
| `video_05.mp4` | 7439820 | 40.040 | 640x360 | 29.970 | 1200 | Yes | 1200/1200 | `https://www.youtube.com/watch?v=ruQFuc3k444` |

- Total videos: **5**; successfully readable: **5**; corrupted/incomplete: **0**; total decoded frames: **6175**; total size: 27,001,873 bytes (~25.75 MiB).
- Provenance recorded in `data/video_manifest.csv`: `Chambers et al. Figshare 10.6084/m9.figshare.8161430 URL_pose_dataset.csv` for all 5, with original YouTube segment start/end times. `data/url_pose_dataset.csv` (6627 bytes) is the cached Figshare URL list.
- 4 additional URL attempts are recorded as `failed` in the manifest (unavailable, 403 Forbidden, Terms-of-Service removal, private video). No infant names, ages, or other identifiable metadata are stored locally; only public dataset URLs are recorded.
- Licensing: **Not verified per video**. No license column exists in `data/video_manifest.csv` or `data/url_pose_dataset.csv`. (External research lookup showed the Figshare item 8161430 is marked CC BY 4.0, but individual YouTube video licenses were not verified.)

---

## 4. Pose-Estimation Implementation Details

Actual execution pipeline (`main.py` -> `src/download_videos.py` -> `src/extract_poses.py` -> `src/visualize_poses.py` -> `main.py:generate_report`):

1. **Download (`src/download_videos.py`)**: fetches `URL_pose_dataset.csv` from the Figshare API (`https://api.figshare.com/v2/file/download/15206783`, file ID 15206783), caches to `data/url_pose_dataset.csv`, deduplicates YouTube URLs, selects up to `--target 5` (max 10) unique URLs. Uses `yt_dlp` with `socket_timeout=15`, `retries=1`, 120 s thread timeout, and format `bestvideo[height<=360][ext=mp4][protocol^=https]/...` (no ffmpeg dependency). Trims each downloaded clip to the research-annotated segment capped at 40 s using OpenCV `VideoWriter` (`mp4v`), then verifies file existence, size > 0, `VideoCapture.isOpened()`, and full decode; records every attempt in `data/video_manifest.csv`.
2. **Extraction (`src/extract_poses.py`)**:
   - Model: **`yolov8n-pose.pt`** at `models/yolov8n-pose.pt` (6,832,633 bytes), loaded via `YOLO(weight)` (`src/extract_poses.py:80-85`). Pretrained official YOLOv8n-pose weights (auto-downloaded from Ultralytics assets release v8.4.0 during setup); no training was performed. Exact embedded checkpoint version string: **Not verified** (only filename and Ultralytics package version 8.4.266 verified).
   - Device: **`cpu`**, passed explicitly in `model.predict(frame, device="cpu", conf=conf_threshold, verbose=False)` (`src/extract_poses.py:89`); logged as `"device": "cpu"` in `outputs/extraction_stats.json`; `torch.cuda.is_available()` is `False`.
   - Frame extraction: sequential `cv2.VideoCapture.read()` from frame 0 up to the last sample index (`src/extract_poses.py:131-157`).
   - Sampling: **2.0 frames/second** (`--sample-fps` default 2.0), computed as `int(round(t * fps))` for `t = 0, 0.5, 1.0, ...` in `sample_frame_indices` (`src/extract_poses.py:65-77`). Timestamps = `round(frame_idx / fps, 3)`.
   - Resizing: `resize_frame(frame, max_dim=640)` scales only if `max(height,width) > 640`, preserving aspect ratio with `cv2.INTER_AREA` (`src/extract_poses.py:54-62`). All 5 videos are <= 640 px, so **no actual resampling occurred**; keypoint coordinates are in original pixel space of the <=640 px frames.
   - Detection confidence threshold: **`conf=0.25`** passed to `model.predict` (`src/extract_poses.py:88-89`, `outputs/extraction_stats.json`). This is Ultralytics' person-detection box confidence; all 17 keypoints and their individual confidences are still written even if a joint confidence is below 0.25 (484 such rows exist).
   - Keypoint extraction: `result.keypoints.xy` and `result.keypoints.conf` converted with `np.asarray`, 2D/1D arrays expanded for single-person frames, then all persons enumerated (`person_id` starting at 1) and all 17 COCO keypoints written with `x`, `y` rounded to 2 decimals and `confidence` to 4 decimals (`src/extract_poses.py:88-112, 161-174`).
   - Missing detections: if `kpts is None` or empty, `infer_keypoints` returns `[]` and **no rows are written for that frame**. No `NaN`/zero placeholder rows are used; a video with zero detections would get a header-only CSV. 13 sampled frames in `video_04` have no detection. `process_video` catches exceptions and marks status `failed` with error text (`src/extract_poses.py:178-181`).
   - Multiple person detections: **possible and observed** — `person_id` values 1 and 2 appear in `video_02`–`video_05` (total 362 person-detections vs 344 detected frames). IDs are per-frame positional indices from the detector, **not tracks**.
   - Output CSVs: one per video (`data/pose_csv/video_XX_pose.csv`) and concatenation `data/pose_csv/all_videos_pose.csv`; stats written to `outputs/extraction_stats.json`. Videos processed sequentially (`src/extract_poses.py:218-221`).
3. **Visualization (`src/visualize_poses.py`)**: reloads each per-video CSV and sampled frames (same `sample_frame_indices`), draws 16 skeleton edges (`SKELETON_EDGES`, `src/visualize_poses.py:45-62`) with `cv2.line` thickness 2 and joint circles; an edge/joint is drawn only if its confidence >= `--min-conf` 0.25. Undetected frames are written unannotated (no fake skeletons). Writes annotated MP4s at 2 fps (`mp4v`) and up to 12 evenly spaced detected frames per video to PNG contact sheets via matplotlib (`Agg` backend), plus an overall 10-panel sheet (first 2 detected samples per video).
4. **Reporting (`main.py:31-102`)**: aggregates manifest + extraction/visualization stats into `outputs/pose_extraction_report.txt`.

Not implemented: any SMA classifier, clinical labels, person tracking/ReID, coordinate normalization, imputation/interpolation, adjacency matrix, or ST-GCN graph construction.

---

## 5. Extracted CSV and Data Statistics

All 6 CSVs have identical schema, 8 columns: `video_name (object/str)`, `frame_number (int64)`, `timestamp_seconds (float64)`, `person_id (int64)`, `keypoint_name (object/str)`, `x (float64)`, `y (float64)`, `confidence (float64)`. **Zero missing values** and **zero exact duplicate rows** in every CSV.

| CSV file | Rows | Columns | Unique sampled frames | Detected frames | Persons | Mean confidence | Rows conf < 0.25 |
|---|---:|---:|---:|---:|---|---:|---:|
| `video_01_pose.csv` | 1377 | 8 | 81 | 81 | 1 | 0.8717 | 1 |
| `video_02_pose.csv` | 1411 | 8 | 81 | 81 | 1–2 | 0.6975 | 137 |
| `video_03_pose.csv` | 1377 | 8 | 77 | 77 | 1–2 | 0.7426 | 99 |
| `video_04_pose.csv` | 425 | 8 | 24 | 24 | 1–2 | 0.5518 | 116 |
| `video_05_pose.csv` | 1564 | 8 | 81 | 81 | 1–2 | 0.7364 | 131 |
| `all_videos_pose.csv` | 6154 | 8 | 144 | 344 | 1–2 | 0.7464 | 484 |

Keypoint naming and ordering (identical in all 6 CSVs, index 0–16, standard COCO-17):
`nose, left_eye, right_eye, left_ear, right_ear, left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle`.

First five and last five records per CSV (format: `video_name | frame_number | timestamp_seconds | person_id | keypoint_name | x | y | confidence`):

**`video_01_pose.csv`**
```
FIRST 5
video_01 | 0 | 0.0 | 1 | nose | 209.51 | 198.80 | 0.9489
video_01 | 0 | 0.0 | 1 | left_eye | 196.85 | 184.01 | 0.9066
video_01 | 0 | 0.0 | 1 | right_eye | 189.14 | 206.45 | 0.8972
video_01 | 0 | 0.0 | 1 | left_ear | 205.81 | 171.92 | 0.7126
video_01 | 0 | 0.0 | 1 | right_ear | 184.73 | 226.82 | 0.7418
LAST 5
video_01 | 1199 | 40.007 | 1 | right_hip | 460.52 | 237.78 | 0.9737
video_01 | 1199 | 40.007 | 1 | left_knee | 521.63 | 199.49 | 0.8207
video_01 | 1199 | 40.007 | 1 | right_knee | 539.18 | 260.31 | 0.8958
video_01 | 1199 | 40.007 | 1 | left_ankle | 595.61 | 213.44 | 0.4210
video_01 | 1199 | 40.007 | 1 | right_ankle | 591.42 | 255.76 | 0.5603
```

**`video_02_pose.csv`**
```
FIRST 5
video_02 | 0 | 0.0 | 1 | nose | 166.47 | 186.20 | 0.9571
video_02 | 0 | 0.0 | 1 | left_eye | 142.11 | 160.82 | 0.9388
video_02 | 0 | 0.0 | 1 | right_eye | 144.52 | 198.81 | 0.6914
video_02 | 0 | 0.0 | 1 | left_ear | 142.98 | 128.87 | 0.8560
video_02 | 0 | 0.0 | 1 | right_ear | 153.67 | 221.10 | 0.2882
LAST 5
video_02 | 1199 | 40.007 | 1 | right_hip | 419.08 | 251.32 | 0.8438
video_02 | 1199 | 40.007 | 1 | left_knee | 473.71 | 132.19 | 0.6404
video_02 | 1199 | 40.007 | 1 | right_knee | 479.84 | 193.09 | 0.7804
video_02 | 1199 | 40.007 | 1 | left_ankle | 504.13 | 153.85 | 0.4902
video_02 | 1199 | 40.007 | 1 | right_ankle | 518.50 | 194.26 | 0.6347
```

**`video_03_pose.csv`**
```
FIRST 5
video_03 | 0 | 0.0 | 1 | nose | 182.96 | 209.24 | 0.9663
video_03 | 0 | 0.0 | 1 | left_eye | 170.97 | 191.36 | 0.9310
video_03 | 0 | 0.0 | 1 | right_eye | 162.61 | 219.92 | 0.9236
video_03 | 0 | 0.0 | 1 | left_ear | 180.91 | 174.24 | 0.8049
video_03 | 0 | 0.0 | 1 | right_ear | 164.58 | 241.57 | 0.7516
LAST 5
video_03 | 1140 | 38.0 | 1 | right_hip | 339.01 | 230.10 | 0.8661
video_03 | 1140 | 38.0 | 1 | left_knee | 305.68 | 134.25 | 0.6383
video_03 | 1140 | 38.0 | 1 | right_knee | 345.47 | 194.79 | 0.7968
video_03 | 1140 | 38.0 | 1 | left_ankle | 376.07 | 140.91 | 0.5481
video_03 | 1140 | 38.0 | 1 | right_ankle | 368.30 | 185.64 | 0.6853
```

**`video_04_pose.csv`**
```
FIRST 5
video_04 | 0 | 0.0 | 1 | nose | 227.04 | 87.89 | 0.9747
video_04 | 0 | 0.0 | 1 | left_eye | 211.48 | 77.16 | 0.9337
video_04 | 0 | 0.0 | 1 | right_eye | 202.31 | 105.05 | 0.9302
video_04 | 0 | 0.0 | 1 | left_ear | 211.58 | 93.95 | 0.6108
video_04 | 0 | 0.0 | 1 | right_ear | 193.34 | 163.69 | 0.6996
LAST 5
video_04 | 432 | 18.018 | 1 | right_hip | 495.96 | 171.56 | 0.5560
video_04 | 432 | 18.018 | 1 | left_knee | 476.79 | 129.63 | 0.2937
video_04 | 432 | 18.018 | 1 | right_knee | 524.42 | 188.12 | 0.3647
video_04 | 432 | 18.018 | 1 | left_ankle | 608.51 | 180.89 | 0.1227
video_04 | 432 | 18.018 | 1 | right_ankle | 591.15 | 191.69 | 0.1734
```

**`video_05_pose.csv`**
```
FIRST 5
video_05 | 0 | 0.0 | 1 | nose | 234.22 | 246.79 | 0.9500
video_05 | 0 | 0.0 | 1 | left_eye | 220.11 | 237.43 | 0.8047
video_05 | 0 | 0.0 | 1 | right_eye | 217.03 | 257.31 | 0.8824
video_05 | 0 | 0.0 | 1 | left_ear | 214.53 | 244.65 | 0.5230
video_05 | 0 | 0.0 | 1 | right_ear | 212.55 | 296.10 | 0.7684
LAST 5
video_05 | 1199 | 40.007 | 1 | right_hip | 477.93 | 270.05 | 0.8488
video_05 | 1199 | 40.007 | 1 | left_knee | 525.77 | 173.55 | 0.5378
video_05 | 1199 | 40.007 | 1 | right_knee | 553.60 | 233.41 | 0.6715
video_05 | 1199 | 40.007 | 1 | left_ankle | 607.89 | 212.09 | 0.2872
video_05 | 1199 | 40.007 | 1 | right_ankle | 589.60 | 250.34 | 0.3831
```

**`all_videos_pose.csv`**
```
FIRST 5
video_01 | 0 | 0.0 | 1 | nose | 209.51 | 198.80 | 0.9489
video_01 | 0 | 0.0 | 1 | left_eye | 196.85 | 184.01 | 0.9066
video_01 | 0 | 0.0 | 1 | right_eye | 189.14 | 206.45 | 0.8972
video_01 | 0 | 0.0 | 1 | left_ear | 205.81 | 171.92 | 0.7126
video_01 | 0 | 0.0 | 1 | right_ear | 184.73 | 226.82 | 0.7418
LAST 5
video_05 | 1199 | 40.007 | 1 | right_hip | 477.93 | 270.05 | 0.8488
video_05 | 1199 | 40.007 | 1 | left_knee | 525.77 | 173.55 | 0.5378
video_05 | 1199 | 40.007 | 1 | right_knee | 553.60 | 233.41 | 0.6715
video_05 | 1199 | 40.007 | 1 | left_ankle | 607.89 | 212.09 | 0.2872
video_05 | 1199 | 40.007 | 1 | right_ankle | 589.60 | 250.34 | 0.3831
```

Additional verified properties:
- **Keypoints per detected (frame, person)**: exactly **17** in every case (no omitted joint rows) — verified in every individual CSV (e.g. `video_02`: 83 (frame, person) groups × 17 = 1411 rows; `video_05`: 92 × 17 = 1564 rows). Per-frame person counts never exceed 2 in any individual video. Note: `all_videos_pose.csv` has no unique frame key across videos (`frame_number` repeats across videos), so any grouping on it must include `video_name`.
- **Coordinate type**: **pixel coordinates** (not normalized). Combined x range 12.8–640.0, y range 0.0–360.0; `video_03` x range 83.38–480.0. Values touching frame boundaries: 15 x-values and 10 y-values at/over width/height across all videos.
- **Confidence scores**: stored in `confidence`, min 0.0006, max 0.9974, mean 0.7464. Weakest joints (mean confidence): `left_ankle` 0.090–0.639 (0.090 in `video_04`), `right_ankle`, `left_knee`, `right_knee`.
- **Timestamps**: accurate as `frame_number / fps` (rounded to 3 decimals); monotonic within every individual CSV; median frame interval ~0.500 s (implied 2.0 fps sampling). Non-monotonic only in `all_videos_pose.csv` because multiple videos are concatenated.
- **Frame numbers**: not continuous integers; they are original frame indices at 2 fps sampling (steps 14/15 for 29.97 fps, 15 for 30 fps, 12/24/36/48/60 for 23.976 fps with missing detections).
- **Failed detections**: represented only by absence of rows for that sampled frame (13 frames in `video_04`; expected 37 sampled from stats, 24 with detections). No explicit `NaN`, `detected=False`, or empty-person placeholder rows.
- **Combined CSV agreement**: `all_videos_pose.csv` equals the exact concatenation of the 5 per-video CSVs (`6154 == 6154` rows, identical columns, pandas `.equals()` = `True`, 0 duplicates, 0 missing values).
- **JSON stats**: `outputs/extraction_stats.json` records `model_name=yolov8n-pose.pt`, `device=cpu`, `sample_fps=2.0`, `confidence_threshold=0.25`, per-video sampled/detected/person counts and timings (14.86, 16.19, 7.96, 3.34, 6.95 s), `total_rows=6154`. `outputs/visualization_stats.json` lists all 5 annotated videos and contact sheets with `status=ok`.

---

## 6. Visualization and Output Analysis

### Output directory table

| Filename | File type | Purpose | Generated successfully? |
|---|---|---|---|
| `extraction_stats.json` | JSON | Model/device config, per-video sample/detection counts & timings, total rows | Yes (verified valid JSON) |
| `visualization_stats.json` | JSON | Per-video annotated-video and contact-sheet paths with status `ok` | Yes (verified valid JSON) |
| `pose_extraction_report.txt` | Text | Counts, detection %, per-video times, failed URLs, limitations | Yes (37 lines, verified) |
| `project_audit_report.md` | Markdown | This technical audit | Yes (this file) |
| `annotated_videos/video_01_annotated.mp4` | MP4 (mp4v) | 81 sampled frames, 2 fps, 640x360, detected skeletons drawn | Yes (81/81 decoded) |
| `annotated_videos/video_02_annotated.mp4` | MP4 (mp4v) | 81 sampled frames, 2 fps, 640x360, detected skeletons drawn | Yes (81/81 decoded) |
| `annotated_videos/video_03_annotated.mp4` | MP4 (mp4v) | 77 sampled frames, 2 fps, 480x360, detected skeletons drawn | Yes (77/77 decoded) |
| `annotated_videos/video_04_annotated.mp4` | MP4 (mp4v) | 37 sampled frames, 2 fps, 640x360; 24 annotated, 13 unannotated | Yes (37/37 decoded) |
| `annotated_videos/video_05_annotated.mp4` | MP4 (mp4v) | 81 sampled frames, 2 fps, 640x360, detected skeletons drawn | Yes (81/81 decoded) |
| `visualizations/video_01_skeleton_sheet.png` | PNG (1320x1320) | Grid of 12 evenly spaced detected frames for `video_01` | Yes (cv2 readable) |
| `visualizations/video_02_skeleton_sheet.png` | PNG (1320x1320) | Grid of 12 evenly spaced detected frames for `video_02` | Yes (cv2 readable) |
| `visualizations/video_03_skeleton_sheet.png` | PNG (1320x1320) | Grid of 12 evenly spaced detected frames for `video_03` | Yes (cv2 readable) |
| `visualizations/video_04_skeleton_sheet.png` | PNG (1320x1320) | Grid of 12 evenly spaced detected frames for `video_04` | Yes (cv2 readable) |
| `visualizations/video_05_skeleton_sheet.png` | PNG (1320x1320) | Grid of 12 evenly spaced detected frames for `video_05` | Yes (cv2 readable) |
| `visualizations/all_videos_contact_sheet.png` | PNG (1320x1320) | 2 detected samples from each of the 5 videos (10 panels) | Yes (cv2 readable) |

Category breakdown: raw input data = `data/raw_videos/`, `data/url_pose_dataset.csv`; processed data = `data/pose_csv/*.csv`, `data/video_manifest.csv`; intermediate outputs = `outputs/extraction_stats.json`, `outputs/visualization_stats.json`; final visualizations = `outputs/annotated_videos/`, `outputs/visualizations/`; reports = `outputs/pose_extraction_report.txt`, `outputs/project_audit_report.md`. Model = `models/yolov8n-pose.pt`.

### Visual-content verification status

- **Verified programmatically**: all 6 PNGs decode as 1320x1320 RGB; all 5 annotated MP4s open and decode the expected number of frames (81, 81, 77, 37, 81) with correct per-video resolution; drawing code uses the 16 named COCO edges listed in section 4 and suppresses any edge/joint with confidence < 0.25; no skeletons are drawn on the 13 undetected `video_04` frames.
- **Not verified** (visual appearance cannot be inspected in this environment): incorrect joint connections as rendered, visual missing keypoints, background-object false detections, poor visual confidence, and incorrect skeleton positioning. No visual defects are claimed or ruled out.
- Quantitative risk indicators relevant to visual quality: 484/6154 (7.86%) stored keypoints have confidence < 0.25 and are not drawn; `video_04` mean keypoint confidence is 0.5518 with `left_ankle` mean 0.090; multi-person detections occur in 18 frames across `video_02`–`video_05` (2, 4, 1, 11 frames respectively), so an extra skeleton may be a caregiver or second infant — **Not verified** which person is the infant.
- No separate "detection failure visualization" files exist; failed frames appear as unannotated frames in `video_04_annotated.mp4`. No graphs/plots beyond contact sheets exist.

---

## 7. Environment and Dependency Information

Verified in the project virtual environment (`infant_pose_project/.venv/`, created with `--system-site-packages`):

| Item | Version / value |
|---|---|
| Python | 3.12.2 (`...\.venv\Scripts\python.exe`) |
| OS | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| CPU | 8 logical cores; CPU-only |
| CUDA / GPU | `torch.cuda.is_available()` = `False`, device count 0 |
| OpenCV (`cv2`) | 4.11.0 |
| Ultralytics | 8.4.266 |
| NumPy | 1.26.4 |
| Pandas | 2.2.0 |
| PyTorch | 2.5.1+cpu |
| Matplotlib | 3.8.2 |
| yt-dlp | 2026.12.12 |
| Pillow | 11.0.0 |
| Total installed packages in venv | 351 (including inherited system packages) |

Device used during pose extraction: **`cpu`** — explicitly coded (`src/extract_poses.py:89`), logged in `outputs/extraction_stats.json`, and consistent with no CUDA hardware. `requirements.txt` lists: `opencv-python, numpy, pandas, matplotlib, ultralytics, yt-dlp, Pillow`.

---

## 8. Issues and Limitations

1. **General human pose model**: `yolov8n-pose.pt` is pretrained mainly on adult humans, not infant-specific; no infant-domain fine-tuning was performed.
2. **Undetected frames**: 13 of 37 sampled frames in `video_04` (35.1%) produced no person detection; they are absent from the CSVs and have no skeleton in the annotated video.
3. **Low-confidence joints**: 484 keypoint rows (< 0.25 confidence); ankles and knees are systematically weakest (e.g. `video_04` `left_ankle` 0.090, `right_ankle` 0.131).
4. **No person tracking**: `person_id` is a per-frame positional index (1, 2), not a persistent identity; frames with 2 persons occur in `video_02` (2), `video_03` (4), `video_04` (1), `video_05` (11), so ID 1 can switch between infant and another person across frames. Whether any second detection is a false positive or caregiver is **Not verified**.
5. **Inconsistent resolutions and frame rates**: 480x360 vs 640x360; 23.976, 29.970, 30.000 fps. No normalization to a common frame size or joint scale has been applied.
6. **Non-uniform sampling grid**: sample frame indices depend on each video's fps and metadata frame count; timestamps are accurate but frame numbers are not contiguous.
7. **Manifest ID reuse on failed attempts**: failed URLs share the `video_id`/`video_name` of the eventually successful video (9 attempts -> 5 successes); this is documented in `notes`/`status`.
8. **Clip truncation**: each video is trimmed to at most 40 s (all 5 hit the 40 s cap or shorter duration), so the dataset contains 5 short clips (~18–40 s), not full-length videos.
9. **Re-encoded clips**: raw videos are OpenCV `mp4v`/`FMP4` re-encodes of <=360p YouTube streams (no audio), not original lossless sources.
10. **No clinical labels or SMA ground truth**: no age, risk label, or clinical metadata exist locally; the pipeline cannot and does not claim any SMA detection/prediction.
11. **Licensing Not verified** per individual YouTube source video; only the Figshare dataset DOI is recorded.
12. **Visual quality Not verified** as described in section 6.

---

## 9. Readiness for Spatio-Temporal Graph Construction (ST-GCN)

### A. Spatial graph readiness — READY (with explicit topology choice)
- All 17 required COCO keypoints are present in every detected (frame, person) with consistent naming and ordering across all 5 individual CSVs and the combined CSV.
- Skeleton topology is known from `src/visualize_poses.py:45-62`: **16 undirected edges** — `(nose,left_eye), (nose,right_eye), (left_eye,left_ear), (right_eye,right_ear), (left_shoulder,right_shoulder), (left_shoulder,left_elbow), (left_elbow,left_wrist), (right_shoulder,right_elbow), (right_elbow,right_wrist), (left_shoulder,left_hip), (right_shoulder,right_hip), (left_hip,right_hip), (left_hip,left_knee), (left_knee,left_ankle), (right_hip,right_knee), (right_knee,right_ankle)`.
- An adjacency matrix (17x17, binary or weighted by inverse edge length) can be constructed directly from this edge list; **no adjacency matrix file exists yet**.

### B. Temporal graph readiness — PARTIALLY READY
- Multiple chronological frames exist per video: 81, 81, 77, 24 detected (of 37 sampled), 81; timestamps are available (`timestamp_seconds`, ~0.5 s apart) and monotonic within each video.
- The same 17 joints are available per detected person per frame, so temporal alignment of joint indices is trivial **once a single subject is selected**.
- Blockers: no persistent person ID/tracking (see issue 4); missing frames are implicit (13 in `video_04`, plus sampling gaps), so a fixed-length `(T,17,3)` tensor requires defining a common timeline (e.g. 0.5 s grid), zero-filling, and an accompanying validity mask; interpolation or masking policy is **not implemented**.

### C. Node feature readiness — PARTIALLY READY (requires preprocessing)
- `x`, `y`, and `confidence` are available for all 17 joints -> a `(T,17,3)` representation is feasible per video after subject selection and missing-frame padding.
- Coordinates are **raw pixel values in 640x360 / 480x360 space**; they are suitable for normalization but **not yet normalized**. Recommended normalization: divide by frame width/height or normalize by a body-scale reference (e.g. shoulder–hip trunk length) with center alignment; multiply/gate by `confidence` or use it as the third channel.
- Videos have different resolutions, so raw pixels must not be fed directly to a shared ST-GCN.

### D. Data-quality concerns — PRESENT
- Missing joints/joints below 0.25 confidence (484 rows), especially ankles/knees; extreme case `video_04` (mean 0.5518, 13 undetected frames).
- Multi-person frames (18 frames total) with no tracking/identity disambiguation.
- Different resolutions and frame rates; clipping at frame boundaries (15 x-values, 10 y-values).
- 5 short clips only; no train/val/test split, no class labels, no clinical metadata.

**Overall verdict**: The extracted CSVs are **sufficient as a source for graph construction** (consistent 17-joint COCO format, known 16-edge topology, chronological timestamps, x/y/confidence), but **not directly consumable as ST-GCN tensors** without subject selection/tracking, explicit missing-frame handling + masks, and coordinate normalization. Graph construction has **not** been started.

---

## 10. Exact Next Recommended Implementation Steps (not executed)

1. Define the canonical 17-joint index map (exact order in section 5) and the 16-edge list (section 9A); build and save an explicit 17x17 adjacency matrix (e.g. `data/graph_adjacency.npy`), with self-loops if required by the chosen ST-GCN implementation.
2. Implement subject selection per `video_name` + `frame_number`: choose the person with the highest mean keypoint confidence (or highest bounding-box area consistent across frames), and add a lightweight centroid/IoU tracker if multi-person frames must be followed reliably; record which `person_id` was chosen per frame.
3. Convert each video's long-format CSV to a regular 0.5 s timeline over its duration: for each sampled timestamp, fill a `(T,17,3)` array `[x_norm, y_norm, confidence]` plus a `(T,17)` binary validity mask (`confidence >= 0.25`), leaving undetected frames/all-zero and `mask=0` (or applying bounded linear interpolation for short gaps with an interpolation flag).
4. Normalize coordinates per frame/video (e.g. center on hip/shoulder midpoint and divide by trunk length, or normalize by image width/height); never mix raw pixels across 480x360 and 640x360 videos.
5. Save per-video tensors/masks with metadata (`video_name`, `fps`, `sample_fps`, `source_url`, mask coverage) and run sanity checks: shape `(T,17,3)`, NaN-free, per-video valid-frame rate (pay special attention to `video_04` at 24/37 = 64.9%).
6. Only after graph tensors are validated, design the explainable ST-GCN architecture and separately acquire clinically labelled data for any SMA screening classifier; do not treat these unlabelled keypoints as clinical ground truth.

---

## 11. Component Status Summary

| Major component | Status |
|---|---|
| Project directory structure, scripts, requirements, README | COMPLETED |
| Verified research video download (5 videos) + manifest + failure logging | COMPLETED |
| OpenCV video integrity verification | COMPLETED |
| Pretrained `yolov8n-pose.pt` CPU pose-extraction implementation & execution | COMPLETED |
| Per-video and combined pose CSVs (6154 rows, consistent COCO-17) | COMPLETED |
| Annotated videos and contact sheets (generated, decodable, correct counts) | COMPLETED |
| Visual-quality inspection (joint connections, false positives, positioning) | NEEDS VERIFICATION |
| Extraction/visualization stats JSON + extraction report | COMPLETED |
| Environment/dependency/hardware audit | COMPLETED |
| Per-video YouTube licensing provenance | NEEDS VERIFICATION |
| Skeleton topology / edge list known in code | COMPLETED |
| Saved adjacency matrix for ST-GCN | NOT IMPLEMENTED |
| Persistent person tracking / subject disambiguation | NOT IMPLEMENTED |
| Missing-frame masking / interpolation pipeline | NOT IMPLEMENTED |
| Coordinate normalization | NOT IMPLEMENTED |
| ST-GCN graph construction | NOT IMPLEMENTED |
| Clinical labels / SMA classification | NOT IMPLEMENTED |
