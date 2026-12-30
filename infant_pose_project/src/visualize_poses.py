import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw_videos"
POSE_DIR = DATA_DIR / "pose_csv"
MANIFEST_PATH = DATA_DIR / "video_manifest.csv"
ANNOTATED_DIR = PROJECT_ROOT / "outputs" / "annotated_videos"
VIS_DIR = PROJECT_ROOT / "outputs" / "visualizations"
VIS_STATS_PATH = PROJECT_ROOT / "outputs" / "visualization_stats.json"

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
KEYPOINT_INDEX = {name: i for i, name in enumerate(KEYPOINT_NAMES)}

SKELETON_EDGES = [
    ("nose", "left_eye"),
    ("nose", "right_eye"),
    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
]

PERSON_COLORS = [
    (0, 255, 0),
    (255, 128, 0),
    (0, 200, 255),
    (255, 0, 255),
]


def log(message):
    print(f"[visualize] {message}", flush=True)


def resize_frame(frame, max_dim=640):
    height, width = frame.shape[:2]
    if max(height, width) <= max_dim:
        return frame
    scale = max_dim / float(max(height, width))
    return cv2.resize(
        frame,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )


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


def load_pose_csv(path):
    frames = defaultdict(lambda: defaultdict(dict))
    if not path.exists():
        return frames
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                frame_num = int(row["frame_number"])
                person_id = int(row["person_id"])
                keypoint = row["keypoint_name"]
                x, y, conf = float(row["x"]), float(row["y"]), float(row["confidence"])
            except (ValueError, KeyError):
                continue
            frames[frame_num][person_id][keypoint] = (x, y, conf)
    return frames


def draw_skeleton(frame, persons, min_conf=0.25):
    output = frame.copy()
    for person_idx, (_, points) in enumerate(sorted(persons.items())):
        color = PERSON_COLORS[person_idx % len(PERSON_COLORS)]
        for start_name, end_name in SKELETON_EDGES:
            p1 = points.get(start_name)
            p2 = points.get(end_name)
            if p1 is None or p2 is None or p1[2] < min_conf or p2[2] < min_conf:
                continue
            cv2.line(
                output,
                (int(round(p1[0])), int(round(p1[1]))),
                (int(round(p2[0])), int(round(p2[1]))),
                color,
                2,
                cv2.LINE_AA,
            )
        for name, (x, y, conf) in points.items():
            if conf < min_conf:
                continue
            cv2.circle(output, (int(round(x)), int(round(y))), 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(output, (int(round(x)), int(round(y))), 2, color, -1, cv2.LINE_AA)
    return output


def save_sheet(samples, output_path, title, cols=3):
    if not samples:
        return False
    count = len(samples)
    rows = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.0 * rows), squeeze=False)
    for idx, ax in enumerate(axes.flat):
        ax.axis("off")
        if idx < count:
            label, rgb = samples[idx]
            ax.imshow(rgb)
            ax.set_title(label, fontsize=8)
    for idx in range(count, rows * cols):
        axes.flat[idx].axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=110)
    plt.close(fig)
    return True


def main():
    parser = argparse.ArgumentParser(description="Draw detected skeletons and contact sheets")
    parser.add_argument("--sample-fps", type=float, default=2.0)
    parser.add_argument("--min-conf", type=float, default=0.25)
    args = parser.parse_args()

    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    if not MANIFEST_PATH.exists():
        log("Manifest missing; run download_videos.py first")
        return 1

    with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as handle:
        entries = [e for e in csv.DictReader(handle) if e.get("status") == "downloaded"]
    entries.sort(key=lambda e: int(e["video_id"]))
    if not entries:
        log("No downloaded videos to visualize")
        return 1

    stats = []
    overall_samples = []
    for entry in entries:
        video_name = entry["video_name"]
        video_path = RAW_DIR / f"{video_name}.mp4"
        pose_csv = POSE_DIR / f"{video_name}_pose.csv"
        frames_data = load_pose_csv(pose_csv)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            stats.append({"video_name": video_name, "status": "failed", "error": "could not open video"})
            log(f"{video_name}: could not open video")
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sample_indices = sample_frame_indices(fps, total_frames, args.sample_fps)
        sample_set = set(sample_indices)
        max_frame = sample_indices[-1] if sample_indices else 0

        out_video = ANNOTATED_DIR / f"{video_name}_annotated.mp4"
        writer = None
        detected_samples = []
        annotated_count = 0
        frame_idx = 0
        while frame_idx <= max_frame:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_idx in sample_set:
                resized = resize_frame(frame, 640)
                if writer is None:
                    height, width = resized.shape[:2]
                    writer = cv2.VideoWriter(
                        str(out_video),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        args.sample_fps,
                        (width, height),
                    )
                persons = frames_data.get(frame_idx)
                if persons:
                    drawn = draw_skeleton(resized, persons, args.min_conf)
                    annotated_count += 1
                    label = f"{video_name} f{frame_idx} t={frame_idx / fps:.1f}s"
                    detected_samples.append((label, cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB)))
                else:
                    drawn = resized
                if writer is not None and writer.isOpened():
                    writer.write(drawn)
            frame_idx += 1
        cap.release()
        if writer is not None:
            writer.release()

        sheet_path = VIS_DIR / f"{video_name}_skeleton_sheet.png"
        sheet_created = False
        if detected_samples:
            chosen_idx = np.linspace(0, len(detected_samples) - 1, min(12, len(detected_samples)), dtype=int)
            chosen = [detected_samples[i] for i in chosen_idx]
            sheet_created = save_sheet(chosen, sheet_path, f"Detected poses - {video_name}")
            overall_samples.extend(chosen[:2])
        stat = {
            "video_name": video_name,
            "status": "ok",
            "annotated_frames": annotated_count,
            "annotated_video": str(out_video),
            "contact_sheet": str(sheet_path) if sheet_created else "",
        }
        stats.append(stat)
        log(f"{video_name}: {annotated_count} annotated frames, sheet={'yes' if sheet_created else 'none'}")

    overall_sheet = VIS_DIR / "all_videos_contact_sheet.png"
    overall_created = save_sheet(
        overall_samples[:12],
        overall_sheet,
        "Detected infant poses - all videos",
        cols=3,
    )
    VIS_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    log(f"Visualization stats -> {VIS_STATS_PATH}; overall sheet={'yes' if overall_created else 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
