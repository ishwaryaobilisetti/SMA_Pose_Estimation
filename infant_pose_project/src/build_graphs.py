import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from extract_poses import KEYPOINT_NAMES  # noqa: E402
from visualize_poses import SKELETON_EDGES  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
POSE_DIR = DATA_DIR / "pose_csv"
GRAPH_DIR = DATA_DIR / "graph"
VIS_DIR = GRAPH_DIR / "visualizations"
MANIFEST_PATH = DATA_DIR / "video_manifest.csv"

CONF_THRESHOLD = 0.25
SAMPLE_PERIOD_SEC = 0.5
MAX_CENTROID_DIST = 0.30
MIN_VALID_JOINTS = 1
TRACK_MAX_GAP_STEPS = 2
TEMPORAL_MAX_GAP_STEPS = 1
SELF_LOOPS = True
ADJACENCY_NORMALIZED = True

CSV_FILES = [
    "all_videos_pose.csv",
    "video_01_pose.csv",
    "video_02_pose.csv",
    "video_03_pose.csv",
    "video_04_pose.csv",
    "video_05_pose.csv",
]
KEYPOINT_INDEX = {name: idx for idx, name in enumerate(KEYPOINT_NAMES)}
NUM_KEYPOINTS = len(KEYPOINT_NAMES)
EDGE_INDICES = [(KEYPOINT_INDEX[a], KEYPOINT_INDEX[b]) for a, b in SKELETON_EDGES]


def log(message):
    print(f"[graph] {message}", flush=True)


def sha256_hashes():
    return {
        name: hashlib.sha256((POSE_DIR / name).read_bytes()).hexdigest()
        for name in CSV_FILES
    }


def load_video_metadata():
    meta = {}
    with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") == "downloaded":
                meta[row["video_name"]] = {
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                    "fps": float(row["fps"]),
                    "source_url": row.get("source_url", ""),
                    "frame_count": int(row["frame_count"]),
                }
    return meta


def load_detections(csv_path, width, height):
    df = pd.read_csv(csv_path)
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in df.itertuples(index=False):
        grouped[int(row.frame_number)][int(row.person_id)][row.keypoint_name] = (
            float(row.x),
            float(row.y),
            float(row.confidence),
        )
    detections = {}
    order_ok = df["keypoint_name"].drop_duplicates().tolist() == KEYPOINT_NAMES
    for frame_number, persons in grouped.items():
        dets = []
        for person_id, kp_map in sorted(persons.items()):
            kps = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)
            valid = np.zeros(NUM_KEYPOINTS, dtype=bool)
            for name, (x, y, conf) in kp_map.items():
                idx = KEYPOINT_INDEX[name]
                xn, yn = x / width, y / height
                kps[idx] = (xn, yn, conf)
                valid[idx] = (
                    conf >= CONF_THRESHOLD
                    and 0.0 <= xn <= 1.0
                    and 0.0 <= yn <= 1.0
                )
            pts = kps[valid, :2]
            centroid = pts.mean(axis=0) if len(pts) else np.array([0.5, 0.5], dtype=np.float32)
            bbox = np.array(
                [pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()],
                dtype=np.float32,
            ) if len(pts) else np.zeros(4, dtype=np.float32)
            dets.append(
                {
                    "person_id": person_id,
                    "keypoints": kps,
                    "valid": valid,
                    "valid_count": int(valid.sum()),
                    "mean_conf": float(kps[:, 2].mean()),
                    "centroid": centroid,
                    "bbox": bbox,
                    "bbox_size": float(max(bbox[2] - bbox[0], 0.0) + max(bbox[3] - bbox[1], 0.0)),
                }
            )
        detections[frame_number] = dets
    return detections, order_ok


def compatible(d1, d2):
    if d1["valid_count"] < MIN_VALID_JOINTS or d2["valid_count"] < MIN_VALID_JOINTS:
        return False, float("inf")
    dist = float(np.linalg.norm(d1["centroid"] - d2["centroid"]))
    return dist <= MAX_CENTROID_DIST, dist


def build_timeline(sample_frames, fps):
    max_frame = max(sample_frames)
    timeline = []
    step = 0
    while True:
        frame_number = int(round(step * SAMPLE_PERIOD_SEC * fps))
        if frame_number > max_frame:
            break
        timeline.append((step, frame_number, round(frame_number / fps, 3)))
        step += 1
    return timeline


def build_tracks(timeline, detections):
    candidates_by_step = [detections.get(frame, []) for _, frame, _ in timeline]
    starts = [
        (step, det)
        for step, dets in enumerate(candidates_by_step)
        for det in dets
    ]
    tracks = []
    for start_step, start_det in starts:
        track = {start_step: start_det}
        current = start_det
        missed = 0
        for step in range(start_step + 1, len(candidates_by_step)):
            best = None
            best_score = float("inf")
            for cand in candidates_by_step[step]:
                ok, dist = compatible(current, cand)
                if ok and dist < best_score:
                    best, best_score = cand, dist
            if best is None:
                if candidates_by_step[step] or missed >= TRACK_MAX_GAP_STEPS:
                    break
                missed += 1
                continue
            missed = 0
            track[step] = best
            current = best
        evidence = sum(d["valid_count"] * d["mean_conf"] for d in track.values())
        score = len(track) * 10.0 + evidence
        tracks.append({"score": score, "length": len(track), "evidence": evidence, "detections": track})
    if not tracks:
        return None, candidates_by_step
    tracks.sort(key=lambda t: (t["score"], t["length"], t["evidence"]), reverse=True)
    return tracks[0], candidates_by_step


def select_subject(video_name, timeline, detections, fps):
    primary, candidates_by_step = build_tracks(timeline, detections)
    primary_track = primary["detections"] if primary else {}
    selected = {}
    last_anchor = None
    for step, frame_number, timestamp in timeline:
        candidates = candidates_by_step[step]
        if step in primary_track:
            det = primary_track[step]
            selected[step] = {
                "step": step,
                "frame_number": frame_number,
                "timestamp_seconds": timestamp,
                "status": "accepted_primary",
                "selected_person_id": det["person_id"],
                "candidate_person_ids": [c["person_id"] for c in candidates],
                "reason": "belongs to dominant persistent subject track",
                "centroid_distance_to_track": 0.0,
                "detection": det,
            }
            last_anchor = det
            continue
        if not candidates:
            selected[step] = {
                "step": step,
                "frame_number": frame_number,
                "timestamp_seconds": timestamp,
                "status": "no_detection",
                "selected_person_id": None,
                "candidate_person_ids": [],
                "reason": "no person detected on this sampled frame",
                "centroid_distance_to_track": None,
                "detection": None,
            }
            continue
        compatible_cands = []
        if last_anchor is not None:
            for cand in candidates:
                ok, dist = compatible(last_anchor, cand)
                if ok:
                    compatible_cands.append((dist, cand))
        if last_anchor is None and len(candidates) == 1 and candidates[0]["valid_count"] >= MIN_VALID_JOINTS:
            det = candidates[0]
            selected[step] = {
                "step": step,
                "frame_number": frame_number,
                "timestamp_seconds": timestamp,
                "status": "accepted_continuation",
                "selected_person_id": det["person_id"],
                "candidate_person_ids": [c["person_id"] for c in candidates],
                "reason": "sole detected person before dominant track start",
                "centroid_distance_to_track": None,
                "detection": det,
            }
            last_anchor = det
        elif len(compatible_cands) == 1:
            dist, det = compatible_cands[0]
            selected[step] = {
                "step": step,
                "frame_number": frame_number,
                "timestamp_seconds": timestamp,
                "status": "accepted_continuation",
                "selected_person_id": det["person_id"],
                "candidate_person_ids": [c["person_id"] for c in candidates],
                "reason": "single spatially compatible continuation/re-acquisition of subject track",
                "centroid_distance_to_track": round(dist, 4),
                "detection": det,
            }
            last_anchor = det
        else:
            selected[step] = {
                "step": step,
                "frame_number": frame_number,
                "timestamp_seconds": timestamp,
                "status": "ambiguous",
                "selected_person_id": None,
                "candidate_person_ids": [c["person_id"] for c in candidates],
                "reason": "primary subject absent and no unique compatible continuation",
                "centroid_distance_to_track": None,
                "detection": None,
            }
    summary = {
        "video_name": video_name,
        "primary_track_steps": len(primary_track),
        "primary_track_person_ids": sorted({d["person_id"] for d in primary_track.values()}),
        "track_score": round(primary["score"], 3) if primary else 0.0,
        "status_counts": {
            status: sum(1 for s in selected.values() if s["status"] == status)
            for status in ("accepted_primary", "accepted_continuation", "ambiguous", "no_detection")
        },
        "frames": [
            {k: v for k, v in s.items() if k != "detection"}
            for s in selected.values()
        ],
    }
    return selected, summary


def build_features(selected, timeline):
    T = len(timeline)
    features = np.zeros((T, NUM_KEYPOINTS, 3), dtype=np.float32)
    mask = np.zeros((T, NUM_KEYPOINTS), dtype=np.uint8)
    timestamps = np.array([t for _, _, t in timeline], dtype=np.float64)
    frame_numbers = np.array([f for _, f, _ in timeline], dtype=np.int64)
    stats = {
        "low_confidence_rejected": 0,
        "out_of_bounds_rejected": 0,
        "accepted_keypoints": 0,
        "valid_frames": 0,
        "missing_frames": 0,
    }
    for step, _, _ in timeline:
        det = selected[step]["detection"]
        if det is None:
            stats["missing_frames"] += 1
            continue
        frame_valid = 0
        for k in range(NUM_KEYPOINTS):
            x, y, conf = det["keypoints"][k]
            if det["valid"][k]:
                features[step, k] = (x, y, conf)
                mask[step, k] = 1
                frame_valid += 1
                stats["accepted_keypoints"] += 1
            elif conf < CONF_THRESHOLD:
                stats["low_confidence_rejected"] += 1
            else:
                stats["out_of_bounds_rejected"] += 1
        if frame_valid > 0:
            stats["valid_frames"] += 1
        else:
            stats["missing_frames"] += 1
    return features, mask, timestamps, frame_numbers, stats


def build_temporal_edges(mask, max_gap_steps=TEMPORAL_MAX_GAP_STEPS):
    edges = []
    T = mask.shape[0]
    for t in range(T - 1):
        for gap in range(1, max_gap_steps + 1):
            if t + gap >= T:
                continue
            for k in range(NUM_KEYPOINTS):
                if mask[t, k] == 1 and mask[t + gap, k] == 1:
                    edges.append([[t, k], [t + gap, k]])
    if edges:
        return np.asarray(edges, dtype=np.int32)
    return np.empty((0, 2, 2), dtype=np.int32)


def build_spatial_adjacency():
    adjacency = np.zeros((NUM_KEYPOINTS, NUM_KEYPOINTS), dtype=np.float32)
    for a, b in EDGE_INDICES:
        adjacency[a, b] = 1.0
        adjacency[b, a] = 1.0
    if SELF_LOOPS:
        np.fill_diagonal(adjacency, 1.0)
    if not ADJACENCY_NORMALIZED:
        return adjacency, adjacency.copy()
    degree = adjacency.sum(axis=1)
    inv_sqrt = np.where(degree > 0, 1.0 / np.sqrt(degree), 0.0)
    normalized = (inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]).astype(np.float32)
    return adjacency, normalized


def save_visualizations(graph_data, adjacency, normalized):
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9})

    pos_sum = np.zeros((NUM_KEYPOINTS, 2), dtype=np.float64)
    pos_count = np.zeros(NUM_KEYPOINTS, dtype=np.float64)
    for video in graph_data.values():
        valid = video["mask"] == 1
        pos_sum += (video["features"][:, :, :2] * valid[:, :, None]).sum(axis=0)
        pos_count += valid.sum(axis=0)
    mean_pos = np.divide(pos_sum, pos_count[:, None], out=np.full((NUM_KEYPOINTS, 2), 0.5), where=pos_count[:, None] > 0)

    fig, ax = plt.subplots(figsize=(9, 9))
    for a, b in EDGE_INDICES:
        ax.plot([mean_pos[a, 0], mean_pos[b, 0]], [mean_pos[a, 1], mean_pos[b, 1]],
                color="#2b6cb0", linewidth=2.2, zorder=1)
    ax.scatter(mean_pos[:, 0], mean_pos[:, 1], s=140, c="#e53e3e", edgecolors="white", linewidths=1.2, zorder=2)
    for k, name in enumerate(KEYPOINT_NAMES):
        ax.annotate(f"{k}: {name}", (mean_pos[k, 0], mean_pos[k, 1]),
                    xytext=(6, 6), textcoords="offset points", fontsize=8, zorder=3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(1.05, -0.05)
    ax.set_xlabel("Normalized X (x / video_width)")
    ax.set_ylabel("Normalized Y (y / video_height)")
    ax.set_title("Spatial Skeleton Graph — 17 COCO Nodes, 16 Undirected Edges\n(Node positions = mean valid coordinates across all 5 videos)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "spatial_skeleton_graph.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    for ax, mat, title in zip(axes, (adjacency, normalized),
                              ("Binary Spatial Adjacency A (self-loops included)",
                               "Symmetric Normalized Adjacency D^(-1/2) A D^(-1/2)")):
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(NUM_KEYPOINTS))
        ax.set_yticks(range(NUM_KEYPOINTS))
        ax.set_xticklabels(KEYPOINT_NAMES, rotation=90, fontsize=7)
        ax.set_yticklabels([f"{i}:{n}" for i, n in enumerate(KEYPOINT_NAMES)], fontsize=7)
        ax.set_title(title)
        ax.grid(color="gray", linewidth=0.3, alpha=0.5)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "adjacency_heatmap.png", dpi=130)
    plt.close(fig)

    first_video = graph_data["video_01"]
    feats = first_video["features"]
    mask = first_video["mask"]
    times = first_video["timestamps"]
    steps = list(range(min(6, feats.shape[0])))
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, t in zip(axes.flat, steps):
        for a, b in EDGE_INDICES:
            if mask[t, a] and mask[t, b]:
                ax.plot([feats[t, a, 0], feats[t, b, 0]], [feats[t, a, 1], feats[t, b, 1]],
                        color="#2b6cb0", linewidth=1.8, zorder=1)
        if t > 0:
            for k in range(NUM_KEYPOINTS):
                if mask[t, k] and mask[t - 1, k]:
                    ax.plot([feats[t - 1, k, 0], feats[t, k, 0]],
                            [feats[t - 1, k, 1], feats[t, k, 1]],
                            color="#a0aec0", linewidth=1.0, linestyle="--", zorder=0)
        valid = mask[t] == 1
        ax.scatter(feats[t, valid, 0], feats[t, valid, 1], s=35, c="#e53e3e", zorder=2)
        ax.set_xlim(0, 1)
        ax.set_ylim(1, 0)
        ax.set_title(f"video_01 step {t} (t={times[t]:.1f}s)")
        ax.grid(alpha=0.2)
    fig.suptitle("Example Spatio-Temporal Graph (blue = spatial edges, dashed gray = temporal edges to previous step)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(VIS_DIR / "spatiotemporal_example.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(len(graph_data), 1, figsize=(12, 10), sharex=True)
    for ax, (video_name, video) in zip(axes, graph_data.items()):
        ax.imshow(video["mask"], aspect="auto", cmap="RdYlGn", vmin=0, vmax=1, interpolation="nearest")
        valid_pct = 100.0 * video["mask"].mean()
        ax.set_title(f"{video_name}: validity mask (T={video['mask'].shape[0]}, valid={valid_pct:.1f}%)", fontsize=9)
        ax.set_ylabel("time step")
    axes[-1].set_xticks(range(NUM_KEYPOINTS))
    axes[-1].set_xticklabels(KEYPOINT_NAMES, rotation=90, fontsize=7)
    axes[-1].set_xlabel("keypoint (green = valid, red = missing/invalid)")
    fig.suptitle("Missing-Keypoint Handling — Validity Masks (no interpolation or fabricated values)")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(VIS_DIR / "missing_keypoint_handling.png", dpi=130)
    plt.close(fig)


def validate(graph_data, adjacency, normalized, meta, subject_info, hashes_before, hashes_after):
    checks = []

    def record(name, ok, detail):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    record("1. Spatial adjacency shape (17, 17)", adjacency.shape == (17, 17), str(adjacency.shape))
    record("2a. Adjacency symmetric", np.array_equal(adjacency, adjacency.T), "max|A-A^T| = 0")
    record("2b. Normalized adjacency symmetric", np.allclose(normalized, normalized.T, atol=1e-7),
           f"max|An-An^T| = {float(np.abs(normalized - normalized.T).max()):.2e}")
    record("3. Keypoint ordering consistent across all videos",
           all(meta["keypoint_order"][v] == KEYPOINT_NAMES for v in meta["video_metadata"]),
           f"{NUM_KEYPOINTS} COCO names in identical order")

    for video_name, video in graph_data.items():
        T = video["features"].shape[0]
        record(f"4. {video_name} feature shape (T,17,3)", video["features"].shape == (T, 17, 3), str(video["features"].shape))
        record(f"5. {video_name} mask shape (T,17)", video["mask"].shape == (T, 17), str(video["mask"].shape))
    record("6. Timestamps chronologically ordered",
           all(bool(np.all(np.diff(v["timestamps"]) > 0)) for v in graph_data.values()),
           "strictly increasing in every video")

    coord_err = 0.0
    conf_min, conf_max = 1.0, 0.0
    for video_name, video in graph_data.items():
        raw = pd.read_csv(POSE_DIR / f"{video_name}_pose.csv")
        dims = meta["video_metadata"][video_name]
        chosen = {
            s["step"]: s["selected_person_id"]
            for s in subject_info[video_name]["frames"]
            if s["selected_person_id"] is not None
        }
        raw_map = {}
        for row in raw.itertuples(index=False):
            raw_map[(int(row.frame_number), int(row.person_id), row.keypoint_name)] = (
                float(row.x), float(row.y), float(row.confidence)
            )
        for t, frame_num in enumerate(video["frame_numbers"]):
            pid = chosen.get(t)
            for k, name in enumerate(KEYPOINT_NAMES):
                if video["mask"][t, k]:
                    x, y, c = raw_map[(int(frame_num), pid, name)]
                    acc = video["features"][t, k]
                    coord_err = max(coord_err, abs(float(acc[0]) - x / dims["width"]),
                                    abs(float(acc[1]) - y / dims["height"]))
                    conf_min = min(conf_min, float(acc[2]))
                    conf_max = max(conf_max, float(acc[2]))
    record("7. Coordinates normalized by actual video width/height", coord_err < 1e-5,
           f"max abs error vs raw/width,height = {coord_err:.2e}")
    record("8. Confidence within [0, 1]", 0.0 <= conf_min <= conf_max <= 1.0,
           f"valid keypoint confidence range = [{conf_min:.4f}, {conf_max:.4f}]")
    record("9. No NaN or infinite values in features/timestamps",
           all(bool(np.isfinite(v["features"]).all() and np.isfinite(v["timestamps"]).all())
               for v in graph_data.values()),
           "all finite")
    record("10. Missing keypoints explicitly represented by mask=0 and zero features",
           all(bool(np.all(v["features"][v["mask"] == 0] == 0.0)) for v in graph_data.values()),
           "invalid entries are all-zero with mask=0")
    edge_ok = True
    edge_detail = []
    for video_name, video in graph_data.items():
        T, mask, edges = video["features"].shape[0], video["mask"], video["temporal_edges"]
        expected = sum(
            1
            for t in range(T - 1)
            for k in range(NUM_KEYPOINTS)
            if mask[t, k] == 1 and mask[t + 1, k] == 1
        )
        valid = (
            edges.shape[1:] == (2, 2)
            and len(edges) == expected
            and all(
                int(e[0, 1]) == int(e[1, 1])
                and int(e[1, 0]) - int(e[0, 0]) == 1
                and 0 <= int(e[0, 0]) < T - 1
                and mask[int(e[0, 0]), int(e[0, 1])] == 1
                and mask[int(e[1, 0]), int(e[1, 1])] == 1
                for e in edges
            )
        )
        edge_ok = edge_ok and valid
        edge_detail.append(f"{video_name}: {len(edges)} edges (expected {expected})")
    record("11-12. Temporal edges connect identical joint in consecutive valid steps (no gap crossing)",
           edge_ok, "; ".join(edge_detail))
    record("13. All five videos processed", len(graph_data) == 5,
           ", ".join(sorted(graph_data.keys())))
    record("14. Original CSV SHA-256 unchanged before/after", hashes_before == hashes_after,
           f"all {len(CSV_FILES)} hashes identical" if hashes_before == hashes_after else "MISMATCH DETECTED")
    return checks


def write_report(metadata, checks, hashes_before, hashes_after):
    lines = [
        "# Spatio-Temporal Graph Construction Report",
        "",
        "## 1. Graph Construction Methodology",
        "Implemented in `src/build_graphs.py` (CPU-only, read-only on original `data/pose_csv/*.csv`).",
        "All new outputs are stored exclusively in `data/graph/`; no original CSV was modified.",
        "Reused `KEYPOINT_NAMES` from `src/extract_poses.py` and `SKELETON_EDGES` from `src/visualize_poses.py`.",
        "",
        "## 2. Spatial Graph",
        f"- Nodes: {NUM_KEYPOINTS} COCO keypoints (17x17 adjacency).",
        f"- Edges: {len(EDGE_INDICES)} undirected edges from `src/visualize_poses.py`.",
        f"- Self-loops: {'included (diagonal = 1)' if SELF_LOOPS else 'not included'}.",
        f"- Adjacency normalization: {'D^(-1/2) A D^(-1/2)' if ADJACENCY_NORMALIZED else 'none'}; raw binary adjacency saved separately as `spatial_adjacency.npy`.",
        "",
        "## 3. Temporal Graph",
        f"- Timeline: uniform {SAMPLE_PERIOD_SEC}s steps over each video's sampled frame range (2 FPS extraction).",
        "- Edge format: `(E, 2, 2)` int32 array where each edge is `[[t, k], [t+1, k]]`: joint `k` at chronological step `t` connects to the same joint `k` at step `t+1`.",
        f"- Policy: edges are created only when both `mask[t, k] == 1` and `mask[t+1, k] == 1`; maximum allowed gap = {TEMPORAL_MAX_GAP_STEPS} step ({SAMPLE_PERIOD_SEC}s). No edges cross missing/ambiguous frames.",
        "",
        "## 4. Keypoint Ordering (indices 0-16)",
        ", ".join(f"{i}:{n}" for i, n in enumerate(KEYPOINT_NAMES)),
        "",
        "## 5. Skeleton Connections",
    ]
    for a, b in SKELETON_EDGES:
        lines.append(f"- {a} ({KEYPOINT_INDEX[a]}) <-> {b} ({KEYPOINT_INDEX[b]})")
    lines.extend([
        "",
        "## 6. Feature Tensor Structure",
        "- `video_XX_features.npy`: float32 `(T, 17, 3)` = `[x_normalized, y_normalized, confidence]`.",
        "- `video_XX_mask.npy`: uint8 `(T, 17)`, 1 = accepted valid keypoint, 0 = missing / rejected / ambiguous.",
        "- `video_XX_timestamps.npy`: float64 `(T,)`, original sampled timestamps in seconds.",
        "- `video_XX_frame_numbers.npy`: int64 `(T,)`, original sampled frame numbers.",
        "- `video_XX_temporal_edges.npy`: int32 `(E, 2, 2)`, documented in section 3.",
        "- Invalid entries have all three feature channels set to 0.0 with `mask = 0`; they are not genuine zero-valued observations.",
        "",
        "## 7. Coordinate Normalization",
        "x_normalized = x / video_width; y_normalized = y / video_height, using each video's actual dimensions from `data/video_manifest.csv`.",
        "No resizing or cross-video coordinate mixing: video_03 uses 480x360, all others 640x360.",
        f"Confidence below {CONF_THRESHOLD} is rejected (mask = 0), matching the pose-visualization threshold.",
        "",
        "## 8. Missing-Keypoint Handling",
        "- No interpolation, extrapolation, or fabricated coordinates/confidences.",
        "- Missing frames remain on the 0.5s timeline as all-zero features with `mask = 0` (not silently discarded).",
        "- Low-confidence/out-of-bounds joints are set to zero with `mask = 0` and counted separately.",
        "",
        "## 9. Subject-Selection Strategy and Assumptions",
        "- `person_id` in the source CSVs is a per-frame detection index, not a persistent tracking ID.",
        "- A greedy track-building pass links detections across timeline steps using normalized centroid distance "
        f"(<= {MAX_CENTROID_DIST}) and >= {MIN_VALID_JOINTS} valid joints; tracks may skip up to {TRACK_MAX_GAP_STEPS} empty steps without fabricating observations.",
        "- The highest-scoring persistent track (length*10 + sum(valid_count*mean_confidence)) is selected as the presumed infant.",
        "- Frames where the primary track is present are `accepted_primary`; a unique compatible continuation may be `accepted_continuation`; "
        "otherwise the frame is `ambiguous` or `no_detection` (all keypoints invalid).",
        "- Assumption: the dominant, spatially persistent detection corresponds to the infant in the curated infant segment. "
        "Visual identity of selected versus rejected persons was **Not verified**; no clinical identity or SMA label is inferred.",
        "",
        "## 10. Tensor Dimensions and Statistics per Video",
        "| Video | Resolution | FPS | T | Features | Mask | Temporal edges | Valid keypoints | Low-conf rejected | Missing steps | Ambiguous steps |",
        "|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|",
    ])
    for video_name, video in metadata["graph_data"].items():
        dims = metadata["video_metadata"][video_name]
        s = metadata["subject_stats"][video_name]
        sel = metadata["subject_selection"][video_name]["status_counts"]
        lines.append(
            f"| {video_name} | {dims['width']}x{dims['height']} | {dims['fps']:.3f} | {video['features'].shape[0]} | "
            f"{video['features'].shape} | {video['mask'].shape} | {len(video['temporal_edges'])} | "
            f"{s['accepted_keypoints']} | {s['low_confidence_rejected']} | {sel['no_detection']} | {sel['ambiguous']} |"
        )
    lines.extend(["", "## 11. Validation Results", "| Check | Result | Detail |", "|---|---|---|"])
    for c in checks:
        lines.append(f"| {c['check']} | {'PASS' if c['passed'] else 'FAIL'} | {c['detail']} |")
    all_pass = all(c["passed"] for c in checks)
    lines.extend(["", f"Overall validation: {'ALL PASSED' if all_pass else 'FAILED'} ({sum(c['passed'] for c in checks)}/{len(checks)})",
                  "", "## 12. Original CSV SHA-256 Verification",
                  "| File | Before | After | Match |", "|---|---|---|---|"])
    for name in CSV_FILES:
        lines.append(f"| {name} | `{hashes_before[name]}` | `{hashes_after[name]}` | {'YES' if hashes_before[name] == hashes_after[name] else 'NO'} |")
    lines.extend(["", "## 13. Generated Output Files", "Inside `data/graph/`:"])
    for p in sorted(GRAPH_DIR.rglob("*")):
        if p.is_file() and p.relative_to(GRAPH_DIR).as_posix() != "graph_construction_report.md":
            lines.append(f"- `{p.relative_to(GRAPH_DIR).as_posix()}` ({p.stat().st_size} bytes)")
    lines.extend([
        "",
        "## 14. Known Limitations and Unresolved Issues",
        "- `yolov8n-pose.pt` is a general human pose model, not infant-specific; no clinical validation of detections.",
        "- Person identity across frames is inferred from spatial/temporal persistence only; visual verification of infant versus caregiver was not performed.",
        "- 13 sampled frames in `video_04` have no detection and remain invalid (no interpolation).",
        "- Low-confidence joints (especially ankles/knees) are masked out rather than imputed.",
        "- Only 5 unlabelled short clips; no train/val split, clinical labels, ST-GCN model, or SMA classifier in this stage.",
    ])
    (GRAPH_DIR / "graph_construction_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    hashes_before = sha256_hashes()
    log("Baseline SHA-256 computed for all 6 original pose CSVs")

    video_meta = load_video_metadata()
    adjacency, normalized = build_spatial_adjacency()
    np.save(GRAPH_DIR / "spatial_adjacency.npy", adjacency)
    np.save(GRAPH_DIR / "normalized_adjacency.npy", normalized)
    (GRAPH_DIR / "keypoint_order.json").write_text(json.dumps(KEYPOINT_NAMES, indent=2), encoding="utf-8")
    (GRAPH_DIR / "skeleton_edges.json").write_text(
        json.dumps(
            {
                "edges": [{"source": a, "target": b, "source_index": KEYPOINT_INDEX[a], "target_index": KEYPOINT_INDEX[b]}
                          for a, b in SKELETON_EDGES],
                "directed": False,
                "count": len(SKELETON_EDGES),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    graph_data = {}
    subject_info = {}
    subject_stats = {}
    keypoint_orders = {}
    video_names = sorted(video_meta.keys())
    for video_name in video_names:
        dims = video_meta[video_name]
        detections, order_ok = load_detections(POSE_DIR / f"{video_name}_pose.csv", dims["width"], dims["height"])
        keypoint_orders[video_name] = KEYPOINT_NAMES if order_ok else []
        timeline = build_timeline(sorted(detections.keys()), dims["fps"])
        selected, summary = select_subject(video_name, timeline, detections, dims["fps"])
        features, mask, timestamps, frame_numbers, stats = build_features(selected, timeline)
        temporal_edges = build_temporal_edges(mask)
        np.save(GRAPH_DIR / f"{video_name}_features.npy", features)
        np.save(GRAPH_DIR / f"{video_name}_mask.npy", mask)
        np.save(GRAPH_DIR / f"{video_name}_timestamps.npy", timestamps)
        np.save(GRAPH_DIR / f"{video_name}_frame_numbers.npy", frame_numbers)
        np.save(GRAPH_DIR / f"{video_name}_temporal_edges.npy", temporal_edges)
        graph_data[video_name] = {
            "features": features,
            "mask": mask,
            "timestamps": timestamps,
            "frame_numbers": frame_numbers,
            "temporal_edges": temporal_edges,
        }
        subject_info[video_name] = summary
        subject_stats[video_name] = stats
        log(
            f"{video_name}: T={features.shape[0]}, features={features.shape}, "
            f"temporal_edges={len(temporal_edges)}, valid_kp={stats['accepted_keypoints']}, "
            f"low_conf_rejected={stats['low_confidence_rejected']}, "
            f"missing_steps={summary['status_counts']['no_detection']}, "
            f"ambiguous={summary['status_counts']['ambiguous']}"
        )

    save_visualizations(graph_data, adjacency, normalized)

    metadata = {
        "keypoint_order": keypoint_orders,
        "video_metadata": video_meta,
        "subject_selection": subject_info,
        "subject_stats": subject_stats,
        "graph_data": graph_data,
        "parameters": {
            "confidence_threshold": CONF_THRESHOLD,
            "sample_period_sec": SAMPLE_PERIOD_SEC,
            "max_centroid_dist": MAX_CENTROID_DIST,
            "min_valid_joints": MIN_VALID_JOINTS,
            "track_max_gap_steps": TRACK_MAX_GAP_STEPS,
            "temporal_max_gap_steps": TEMPORAL_MAX_GAP_STEPS,
            "self_loops": SELF_LOOPS,
            "adjacency_normalized": ADJACENCY_NORMALIZED,
            "temporal_edge_format": "[[t, k], [t+gap, k]] with t=time step index, k=keypoint index; gap<=1",
        },
        "original_csv_sha256_before": hashes_before,
    }
    checks = validate(graph_data, adjacency, normalized, metadata, subject_info, hashes_before, sha256_hashes())
    hashes_after = sha256_hashes()
    metadata["validation"] = checks
    metadata["validation_all_passed"] = all(c["passed"] for c in checks)
    metadata["original_csv_sha256_after"] = hashes_after

    serializable_meta = {k: v for k, v in metadata.items() if k != "graph_data"}
    serializable_meta["tensor_shapes"] = {
        v: {
            "features": list(graph_data[v]["features"].shape),
            "mask": list(graph_data[v]["mask"].shape),
            "timestamps": list(graph_data[v]["timestamps"].shape),
            "frame_numbers": list(graph_data[v]["frame_numbers"].shape),
            "temporal_edges": list(graph_data[v]["temporal_edges"].shape),
        }
        for v in graph_data
    }
    (GRAPH_DIR / "metadata.json").write_text(json.dumps(serializable_meta, indent=2), encoding="utf-8")
    (GRAPH_DIR / "subject_selection.json").write_text(
        json.dumps(subject_info, indent=2), encoding="utf-8"
    )
    write_report(metadata, checks, hashes_before, hashes_after)

    passed = sum(c["passed"] for c in checks)
    log(f"Validation: {passed}/{len(checks)} passed; original CSV hashes match = {hashes_before == hashes_after}")
    for c in checks:
        if not c["passed"]:
            log(f"  FAIL: {c['check']} -> {c['detail']}")
    log(f"Graph data and report -> {GRAPH_DIR}")
    return 0 if all(c["passed"] for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
