import argparse
import csv
import shutil
import sys
import threading
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw_videos"
MANIFEST_PATH = DATA_DIR / "video_manifest.csv"
URL_CACHE_PATH = DATA_DIR / "url_pose_dataset.csv"

REPO_URL = "https://github.com/cchamber/Infant_movement_assessment"
FIGSHARE_DOI = "10.6084/m9.figshare.8161430"
FIGSHARE_URL_CSV = "https://api.figshare.com/v2/file/download/15206783"

FALLBACK_ROWS = [
    ("https://www.youtube.com/watch?v=i0UsldY4Ue4", 0.0, 44.0),
    ("https://www.youtube.com/watch?v=-jPCnDj2Xec", 0.0, 33.0),
    ("https://www.youtube.com/watch?v=fH6ptLkPIfM", 120.0, 178.0),
    ("https://www.youtube.com/watch?v=yyGC5nak5gs", 0.0, 32.0),
    ("https://www.youtube.com/watch?v=VBooggBCKbI", 14.0, 52.0),
    ("https://www.youtube.com/watch?v=rPt8wwFfO2Q", 381.0, 399.0),
    ("https://www.youtube.com/watch?v=RU5DWogrC8k", 125.0, 149.0),
    ("https://www.youtube.com/watch?v=eiYANQY5NxM", 542.0, 555.0),
    ("https://www.youtube.com/watch?v=ruQFuc3k444", 7.0, 46.0),
    ("https://www.youtube.com/watch?v=iXCDmbuxYIE", 11.0, 61.0),
]

MANIFEST_FIELDS = [
    "video_id",
    "video_name",
    "source_url",
    "dataset_source",
    "segment_start_sec",
    "segment_end_sec",
    "status",
    "file_size_bytes",
    "frame_count",
    "fps",
    "width",
    "height",
    "verification",
    "notes",
]


def log(message):
    print(f"[download] {message}", flush=True)


def fetch_url_rows():
    rows = []
    try:
        import urllib.request

        req = urllib.request.Request(
            FIGSHARE_URL_CSV,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": "https://figshare.com/",
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = resp.read()
        if payload and b"url" in payload[:400].lower():
            URL_CACHE_PATH.write_bytes(payload)
            log(f"Fetched verified URL list from Figshare ({len(payload)} bytes)")
    except Exception as exc:
        log(f"Figshare URL list fetch failed: {exc}; using cached/embedded list")

    source_file = URL_CACHE_PATH if URL_CACHE_PATH.exists() else None
    if source_file:
        with source_file.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                url = (row.get("url") or "").strip()
                if "youtube.com/watch" not in url and "youtu.be/" not in url:
                    continue
                try:
                    start = float(row.get("start_min") or 0) * 60 + float(row.get("start_sec") or 0)
                    end = float(row.get("end_min") or 0) * 60 + float(row.get("end_sec") or 0)
                except ValueError:
                    start, end = 0.0, 30.0
                if end <= start:
                    end = start + 30.0
                rows.append((url, start, end))
    if not rows:
        log("Using embedded verified URLs from Figshare article 8161430")
        rows = list(FALLBACK_ROWS)
    return rows


def unique_candidates(rows):
    seen = set()
    candidates = []
    for url, start, end in rows:
        if url in seen:
            continue
        seen.add(url)
        candidates.append((url, start, end))
    return candidates


def verify_video(path):
    if not path.exists() or path.stat().st_size == 0:
        return False, {"verification": "missing or zero bytes"}
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return False, {"verification": "OpenCV could not open file"}
    ok, frame = cap.read()
    if not ok or frame is None or frame.size == 0:
        cap.release()
        return False, {"verification": "OpenCV could not decode a frame"}
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    count = 1
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        count += 1
    cap.release()
    return True, {
        "verification": "ok",
        "frame_count": count,
        "fps": round(fps, 3),
        "width": width,
        "height": height,
        "file_size_bytes": path.stat().st_size,
    }


def yt_dlp_download(url, outtmpl):
    from yt_dlp import YoutubeDL

    opts = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
        "overwrites": True,
        "socket_timeout": 15,
        "retries": 1,
        "fragment_retries": 1,
        "outtmpl": outtmpl,
        "format": (
            "bestvideo[height<=360][ext=mp4][protocol^=https]/"
            "best[height<=360][ext=mp4][protocol^=https]/"
            "best[ext=mp4][protocol^=https]/best"
        ),
    }
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        requested = ydl.prepare_filename(info)
        if Path(requested).exists():
            return Path(requested)
        candidates = sorted(Path(outtmpl).parent.glob(Path(outtmpl).name.replace("%(ext)s", "*")))
        return candidates[0] if candidates else None


def download_with_timeout(url, outtmpl, timeout_sec=120):
    result = {"path": None, "error": None}

    def worker():
        try:
            result["path"] = yt_dlp_download(url, outtmpl)
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout_sec)
    if thread.is_alive():
        return None, "download timed out"
    return result["path"], result["error"]


def trim_segment(src, dst, start_sec, end_sec):
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        cap.release()
        return False, "could not open downloaded video for trimming"
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / fps if fps > 0 else 0.0
    start = max(0.0, min(start_sec, max(0.0, duration - 1.0)))
    end = min(duration, max(start + 2.0, end_sec))
    end = min(end, start + 40.0)
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    writer = cv2.VideoWriter(
        str(dst),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        return False, "OpenCV VideoWriter unavailable"
    frames_written = 0
    while True:
        pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if pos_ms / 1000.0 > end:
            break
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        frames_written += 1
    writer.release()
    cap.release()
    if frames_written < 2:
        if dst.exists():
            dst.unlink()
        return False, "trimming produced too few frames"
    return True, f"trimmed {start:.1f}-{end:.1f}s"


def main():
    parser = argparse.ArgumentParser(description="Download infant videos from the Chambers et al. research dataset")
    parser.add_argument("--target", type=int, default=5)
    parser.add_argument("--max", type=int, default=10)
    args = parser.parse_args()
    target = max(1, min(args.target, args.max, 10))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    rows = fetch_url_rows()
    candidates = unique_candidates(rows)
    log(f"Verified candidate URLs: {len(candidates)} (source: {REPO_URL}; {FIGSHARE_DOI})")

    manifest = []
    successful = 0
    for url, start, end in candidates:
        if successful >= target or len(manifest) >= args.max:
            break
        video_id = successful + 1
        video_name = f"video_{video_id:02d}"
        final_path = RAW_DIR / f"{video_name}.mp4"
        tmp_tmpl = str(RAW_DIR / f"_tmp_{video_name}.%(ext)s")
        entry = {
            "video_id": video_id,
            "video_name": video_name,
            "source_url": url,
            "dataset_source": f"Chambers et al. Figshare {FIGSHARE_DOI} URL_pose_dataset.csv",
            "segment_start_sec": round(start, 2),
            "segment_end_sec": round(end, 2),
            "status": "failed",
            "file_size_bytes": "",
            "frame_count": "",
            "fps": "",
            "width": "",
            "height": "",
            "verification": "not downloaded",
            "notes": "",
        }
        log(f"Downloading {video_name}: {url}")
        tmp_path, error = download_with_timeout(url, tmp_tmpl)
        if error or tmp_path is None or not tmp_path.exists():
            entry["notes"] = error or "no file returned by yt-dlp"
            log(f"  FAILED: {entry['notes']}")
            manifest.append(entry)
            continue
        ok, trim_note = trim_segment(tmp_path, final_path, start, end)
        if ok:
            tmp_path.unlink(missing_ok=True)
        else:
            log(f"  Trim skipped ({trim_note}); keeping full downloaded clip")
            shutil.copy2(tmp_path, final_path)
            tmp_path.unlink(missing_ok=True)
        verified, info = verify_video(final_path)
        if not verified:
            final_path.unlink(missing_ok=True)
            entry["notes"] = info.get("verification", "verification failed")
            log(f"  FAILED verification: {entry['notes']}")
            manifest.append(entry)
            continue
        entry.update(
            {
                "status": "downloaded",
                "verification": "ok",
                "notes": trim_note,
                **info,
            }
        )
        successful += 1
        log(f"  OK: {final_path.name} ({info['file_size_bytes']} bytes, {info['frame_count']} frames, {info['width']}x{info['height']})")
        manifest.append(entry)

    with MANIFEST_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest)
    log(f"Downloaded {successful}/{len(manifest)} videos; manifest -> {MANIFEST_PATH}")
    return 0 if successful > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
