import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MANIFEST_PATH = DATA_DIR / "video_manifest.csv"
STATS_PATH = OUTPUT_DIR / "extraction_stats.json"
VIS_STATS_PATH = OUTPUT_DIR / "visualization_stats.json"
REPORT_PATH = OUTPUT_DIR / "pose_extraction_report.txt"


def log(message):
    print(f"[main] {message}", flush=True)


def run_script(name, extra_args=None):
    cmd = [sys.executable, str(SRC_DIR / name)] + (extra_args or [])
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        log(f"{name} returned code {result.returncode}")
    return result.returncode


def generate_report(total_pipeline_seconds):
    with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    stats_payload = json.loads(STATS_PATH.read_text(encoding="utf-8")) if STATS_PATH.exists() else {"stats": []}
    vis_stats = json.loads(VIS_STATS_PATH.read_text(encoding="utf-8")) if VIS_STATS_PATH.exists() else []
    stats = stats_payload.get("stats", [])

    downloaded = [e for e in manifest if e.get("status") == "downloaded"]
    opened = [e for e in downloaded if e.get("verification") == "ok"]
    processed = [s for s in stats if s.get("status") == "processed"]
    failed_downloads = [e for e in manifest if e.get("status") != "downloaded"]
    failed_extractions = [s for s in stats if s.get("status") != "processed"]
    failed_visualizations = [v for v in vis_stats if v.get("status") == "failed"]

    total_sampled = sum(int(s.get("frames_sampled", 0)) for s in processed)
    total_detected = sum(int(s.get("frames_with_detections", 0)) for s in processed)
    pct = (100.0 * total_detected / total_sampled) if total_sampled else 0.0

    lines = [
        "INFANT VIDEO POSE EXTRACTION REPORT",
        "=" * 60,
        "",
        f"Model name: {stats_payload.get('model_name', 'yolov8n-pose.pt')}",
        f"Device: {stats_payload.get('device', 'cpu')}",
        f"Frame sampling rate: {stats_payload.get('sample_fps', 2.0)} frames/second",
        f"Detection confidence threshold: {stats_payload.get('confidence_threshold', 0.25)}",
        "",
        f"Videos downloaded: {len(downloaded)} (attempted: {len(manifest)})",
        f"Videos successfully opened (OpenCV): {len(opened)}",
        f"Videos processed: {len(processed)}",
        f"Total frames sampled: {total_sampled}",
        f"Frames with pose detections: {total_detected}",
        f"Detection success percentage: {pct:.2f}%",
        f"Total extracted keypoint rows: {stats_payload.get('total_rows', 0)}",
        f"Total pipeline wall-clock time: {total_pipeline_seconds:.2f} seconds",
        "",
        "Processing time per video:",
    ]
    for s in stats:
        lines.append(
            f"  {s['video_name']}: {s.get('processing_seconds', 0):.2f}s | "
            f"sampled={s.get('frames_sampled', 0)} | detected={s.get('frames_with_detections', 0)} | "
            f"status={s.get('status')}"
            + (f" | error={s.get('error')}" if s.get("error") else "")
        )
    if not stats:
        lines.append("  (none)")

    lines.extend(["", "Failed videos and reasons:"])
    failure_lines = []
    for e in failed_downloads:
        failure_lines.append(f"  {e.get('video_name', '?')} ({e.get('source_url', '')}): download/verification failed - {e.get('notes') or e.get('verification')}")
    for s in failed_extractions:
        failure_lines.append(f"  {s.get('video_name', '?')}: extraction failed - {s.get('error')}")
    for v in failed_visualizations:
        failure_lines.append(f"  {v.get('video_name', '?')}: visualization failed - {v.get('error')}")
    lines.extend(failure_lines or ["  (none)"])

    lines.extend(
        [
            "",
            "Video sources: Chambers et al., 'Computer vision to automatically assess infant",
            "neuromotor risk', Figshare DOI 10.6084/m9.figshare.8161430",
            "(URL_pose_dataset.csv referenced from github.com/cchamber/Infant_movement_assessment).",
            "",
            "Limitations: yolov8n-pose.pt is a pretrained general human pose model, not an",
            "infant-specific model. Missed or low-confidence detections are reported honestly.",
            "This pipeline only extracts body pose keypoints; it does NOT detect or predict SMA.",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"Report -> {REPORT_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Run the infant pose extraction pipeline")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--target", type=int, default=5)
    parser.add_argument("--sample-fps", type=float, default=2.0)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    start = time.perf_counter()
    for directory in (DATA_DIR, DATA_DIR / "raw_videos", DATA_DIR / "pose_csv", OUTPUT_DIR / "annotated_videos", OUTPUT_DIR / "visualizations"):
        directory.mkdir(parents=True, exist_ok=True)

    if not args.skip_download:
        code = run_script("download_videos.py", ["--target", str(args.target)])
        if code != 0:
            log("No videos could be downloaded; stopping pipeline")
            return 1
    code = run_script("extract_poses.py", ["--sample-fps", str(args.sample_fps), "--conf", str(args.conf)])
    if code != 0:
        return 1
    run_script("visualize_poses.py", ["--sample-fps", str(args.sample_fps)])
    generate_report(time.perf_counter() - start)
    log("Pipeline complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
