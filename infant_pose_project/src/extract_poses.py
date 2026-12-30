import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw_videos"
POSE_DIR = DATA_DIR / "pose_csv"
MANIFEST_PATH = DATA_DIR / "video_manifest.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "yolov8n-pose.pt"
STATS_PATH = PROJECT_ROOT / "outputs" / "extraction_stats.json"

KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

CSV_FIELDS = [
    "video_name",
    "frame_number",
    "timestamp_seconds",
    "person_id",
    "keypoint_name",
    "x",
    "y",
    "confidence",
]


def log(message):
    print(f"[extract] {message}", flush=True)


def resize_frame(frame, max_dim=640):
    height, width = frame.shape[:2]
    longest = max(height, width)
    if longest <= max_dim:
        return frame
    scale = max_dim / float(longest)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def sample_frame_indices(fps, total_frames, sample_fps=2.0):
    if fps <= 0:
        return []
    indices = []
    t = 0.0
    while True:
        idx = int(round(t * fps))
        if idx >= total_frames:
            break
        if not indices or idx > indices[-1]:
            indices.append(idx)
        t += 1.0 / sample_fps
    return indices


def load_model():
    from ultralytics import YOLO

    weight = str(MODEL_PATH) if MODEL_PATH.exists() else "yolov8n-pose.pt"
    log(f"Loading YOLO pose model: {weight} on device=cpu")
    return YOLO(weight)


def infer_keypoints(model, frame, conf_threshold=0.25):
    results = model.predict(frame, device="cpu", conf=conf_threshold, verbose=False)
    if not results:
        return []
    result = results[0]
    kpts = getattr(result, "keypoints", None)
    if kpts is None or kpts.xy is None or len(kpts.xy) == 0:
        return []
    import numpy as np

    xy = np.asarray(kpts.xy)
    confs = np.asarray(kpts.conf)
    if xy.ndim == 2:
        xy = xy[None, :, :]
    if confs.ndim == 1:
        confs = confs[None, :]
    persons = []
    for person_idx in range(len(xy)):
        points = []
        for k, name in enumerate(KEYPOINT_NAMES):
            x, y = float(xy[person_idx, k, 0]), float(xy[person_idx, k, 1])
            c = float(confs[person_idx, k])
            points.append((name, round(x, 2), round(y, 2), round(c, 4)))
        persons.append(points)
    return persons


def process_video(model, entry, sample_fps=2.0, conf_threshold=0.25):
    video_name = entry["video_name"]
    video_path = RAW_DIR / f"{video_name}.mp4"
    out_csv = POSE_DIR / f"{video_name}_pose.csv"
    start = time.perf_counter()
    stat = {
        "video_name": video_name,
        "source_url": entry.get("source_url", ""),
        "status": "failed",
        "frames_sampled": 0,
        "frames_with_detections": 0,
        "persons_detected": 0,
        "processing_seconds": 0.0,
        "error": "",
    }
    rows = []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        stat["error"] = "OpenCV could not open video"
        stat["processing_seconds"] = round(time.perf_counter() - start, 2)
        return rows, stat

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    sample_indices = sample_frame_indices(fps, total_frames, sample_fps)
    sample_set = set(sample_indices)
    if not sample_indices:
        stat["error"] = "no sample frames could be derived from fps/frame count"
        cap.release()
        stat["processing_seconds"] = round(time.perf_counter() - start, 2)
        return rows, stat

    max_frame = sample_indices[-1]
    frame_idx = 0
    try:
        while frame_idx <= max_frame:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_idx in sample_set:
                resized = resize_frame(frame, 640)
                persons = infer_keypoints(model, resized, conf_threshold)
                timestamp = round(frame_idx / fps, 3)
                if persons:
                    stat["frames_with_detections"] += 1
                    stat["persons_detected"] += len(persons)
                    for person_id, points in enumerate(persons, start=1):
                        for name, x, y, confidence in points:
                            rows.append(
                                {
                                    "video_name": video_name,
                                    "frame_number": frame_idx,
                                    "timestamp_seconds": timestamp,
                                    "person_id": person_id,
                                    "keypoint_name": name,
                                    "x": x,
                                    "y": y,
                                    "confidence": confidence,
                                }
                            )
                stat["frames_sampled"] += 1
            frame_idx += 1
        stat["status"] = "processed"
    except Exception as exc:
        stat["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    finally:
        cap.release()

    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    stat["processing_seconds"] = round(time.perf_counter() - start, 2)
    log(
        f"{video_name}: {stat['frames_sampled']} sampled, "
        f"{stat['frames_with_detections']} detected, "
        f"{stat['processing_seconds']}s -> {out_csv.name}"
    )
    return rows, stat


def main():
    parser = argparse.ArgumentParser(description="Extract YOLOv8n-pose keypoints from downloaded videos")
    parser.add_argument("--sample-fps", type=float, default=2.0)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    POSE_DIR.mkdir(parents=True, exist_ok=True)
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not MANIFEST_PATH.exists():
        log("Video manifest missing; run download_videos.py first")
        return 1

    with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as handle:
        entries = [e for e in csv.DictReader(handle) if e.get("status") == "downloaded"]
    entries.sort(key=lambda e: int(e["video_id"]))
    if not entries:
        log("No successfully downloaded videos in manifest")
        return 1

    model = load_model()
    all_rows = []
    stats = []
    for entry in entries:
        rows, stat = process_video(model, entry, args.sample_fps, args.conf)
        all_rows.extend(rows)
        stats.append(stat)

    combined_path = POSE_DIR / "all_videos_pose.csv"
    with combined_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)

    payload = {
        "model_name": "yolov8n-pose.pt",
        "device": "cpu",
        "sample_fps": args.sample_fps,
        "confidence_threshold": args.conf,
        "stats": stats,
        "total_rows": len(all_rows),
    }
    STATS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"Combined CSV: {combined_path} ({len(all_rows)} rows); stats -> {STATS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
