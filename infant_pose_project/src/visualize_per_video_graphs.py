import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

GRAPH_DIR = Path(__file__).resolve().parents[1] / "data" / "graph"
VIS_DIR = GRAPH_DIR / "visualizations"
OUT_DIR = VIS_DIR / "per_video"
POSE_DIR = Path(__file__).resolve().parents[1] / "data" / "pose_csv"

VIDEOS = [f"video_{i:02d}" for i in range(1, 6)]
NUM_STEPS_PLOT = 5
CONF_THRESHOLD = 0.25

plt.rcParams.update({"font.size": 9})


def sha256_dir(root):
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file() and OUT_DIR not in p.parents
    }


def load_common():
    keypoints = json.loads((GRAPH_DIR / "keypoint_order.json").read_text(encoding="utf-8"))
    edges = json.loads((GRAPH_DIR / "skeleton_edges.json").read_text(encoding="utf-8"))["edges"]
    adjacency = np.load(GRAPH_DIR / "spatial_adjacency.npy")
    metadata = json.loads((GRAPH_DIR / "metadata.json").read_text(encoding="utf-8"))
    return keypoints, edges, adjacency, metadata


def load_video(video_name):
    return {
        "features": np.load(GRAPH_DIR / f"{video_name}_features.npy"),
        "mask": np.load(GRAPH_DIR / f"{video_name}_mask.npy"),
        "timestamps": np.load(GRAPH_DIR / f"{video_name}_timestamps.npy"),
        "frame_numbers": np.load(GRAPH_DIR / f"{video_name}_frame_numbers.npy"),
        "temporal_edges": np.load(GRAPH_DIR / f"{video_name}_temporal_edges.npy"),
    }


def draw_skeleton(ax, features, mask, edge_pairs, mean_pos, valid_counts, T, keypoints):
    for e in edge_pairs:
        a, b = e["source_index"], e["target_index"]
        if valid_counts[a] > 0 and valid_counts[b] > 0:
            ax.plot([mean_pos[a, 0], mean_pos[b, 0]], [mean_pos[a, 1], mean_pos[b, 1]],
                    color="#2b6cb0", linewidth=2.2, zorder=2)
        else:
            ax.plot([], [], color="#cbd5e0", linewidth=1.0, linestyle="--")
    for k in range(len(keypoints)):
        pts = features[mask[:, k] == 1, k, :2]
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=5, c="#90cdf4", alpha=0.18, edgecolors="none", zorder=1)
            ax.scatter(mean_pos[k, 0], mean_pos[k, 1], s=95, c="#e53e3e",
                       edgecolors="white", linewidths=1.1, zorder=3)
            ax.annotate(f"{k}: {keypoints[k]}", (mean_pos[k, 0], mean_pos[k, 1]),
                        xytext=(6, 6), textcoords="offset points", fontsize=7.5, zorder=4)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(1.05, -0.05)
    ax.set_xlabel("Normalized X (x / video width)")
    ax.set_ylabel("Normalized Y (y / video height)")
    ax.grid(alpha=0.2)
    ax.set_title("Mean detected position per keypoint\n(pale blue = every actual valid detection across all steps)")


def spatial_visualization(video_name, video, keypoints, edge_pairs, T):
    features, mask = video["features"], video["mask"]
    valid_counts = mask.sum(axis=0)
    pos_sum = (features[:, :, :2] * (mask[:, :, None] == 1)).sum(axis=0)
    mean_pos = np.divide(pos_sum, valid_counts[:, None],
                         out=np.zeros((len(keypoints), 2)), where=valid_counts[:, None] > 0)
    never_detected = [f"{k}:{name}" for k, name in enumerate(keypoints) if valid_counts[k] == 0]

    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.28)
    ax = fig.add_subplot(gs[0, 0])
    draw_skeleton(ax, features, mask, edge_pairs, mean_pos, valid_counts, T, keypoints)

    ax2 = fig.add_subplot(gs[0, 1])
    y = np.arange(len(keypoints))
    rates = 100.0 * valid_counts / T
    colors = ["#e53e3e" if r == 0 else ("#dd6b20" if r < 50 else "#38a169") for r in rates]
    ax2.barh(y, rates, color=colors, edgecolor="#2d3748", linewidth=0.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{k}: {name}" for k, name in enumerate(keypoints)], fontsize=8)
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Valid frames (%)")
    ax2.set_title(f"Keypoint validity across T={T} steps\n(red = never valid/missing, orange = <50% valid, green = >=50%)")
    for k, (rate, count) in enumerate(zip(rates, valid_counts)):
        ax2.text(min(rate + 1.5, 92), k, f"{count}/{T}", va="center", fontsize=7.5)
    ax2.grid(axis="x", alpha=0.2)

    missing_text = (
        "Missing/rejected keypoints (0 valid detections): " + ", ".join(never_detected)
        if never_detected else "Missing/rejected keypoints (0 valid detections): none"
    )
    fig.suptitle(f"{video_name} — Spatial Skeleton Graph (17 keypoints, {len(edge_pairs)} skeleton edges)\n"
                 f"{missing_text}\n"
                 f"Low-confidence (< {CONF_THRESHOLD}) or out-of-bounds joints are masked out (mask=0)",
                 fontsize=11)
    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.08, top=0.84, wspace=0.28)

    invalid_total = int((mask == 0).sum())
    out = OUT_DIR / f"{video_name}_spatial.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out, valid_counts, never_detected, invalid_total


def select_consecutive_valid_steps(video, k=NUM_STEPS_PLOT):
    mask, edges = video["mask"], video["temporal_edges"]
    edge_counts = {}
    for edge in edges:
        t0, t1 = int(edge[0, 0]), int(edge[1, 0])
        edge_counts[(t0, t1)] = edge_counts.get((t0, t1), 0) + 1
    best = None
    for start in range(len(mask) - k + 1):
        steps = list(range(start, start + k))
        if all(mask[t].sum() > 0 for t in steps):
            counts = [edge_counts.get((t, t + 1), 0) for t in range(start, start + k - 1)]
            if all(c > 0 for c in counts):
                score = sum(counts)
                if best is None or score > best[0]:
                    best = (score, steps, counts)
    if best is None:
        raise RuntimeError(f"No run of {k} consecutive valid steps found")
    return best[1], best[2]


def draw_step_skeleton(ax, features, mask, edge_pairs, step, keypoints, show_labels):
    for e in edge_pairs:
        a, b = e["source_index"], e["target_index"]
        if mask[step, a] == 1 and mask[step, b] == 1:
            ax.plot([features[step, a, 0], features[step, b, 0]],
                    [features[step, a, 1], features[step, b, 1]],
                    color="#2b6cb0", linewidth=1.8, zorder=2)
    valid = mask[step] == 1
    ax.scatter(features[step, valid, 0], features[step, valid, 1],
               s=42, c="#e53e3e", edgecolors="white", linewidths=0.8, zorder=3)
    if show_labels:
        for k in np.where(valid)[0]:
            ax.annotate(str(k), (features[step, k, 0], features[step, k, 1]),
                        xytext=(4, 4), textcoords="offset points", fontsize=6.5, zorder=4)
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.grid(alpha=0.2)


def spatiotemporal_visualization(video_name, video, keypoints, edge_pairs):
    features, mask = video["features"], video["mask"]
    timestamps, frame_numbers, edges = video["timestamps"], video["frame_numbers"], video["temporal_edges"]
    steps, step_edge_counts = select_consecutive_valid_steps(video)
    selected_set = set(steps)

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, len(steps), height_ratios=[1.15, 1], hspace=0.42, wspace=0.15)
    ax_all = fig.add_subplot(gs[0, :])
    cmap = plt.cm.viridis(np.linspace(0.05, 0.85, len(steps)))
    for i, t in enumerate(steps):
        color = cmap[i]
        for e in edge_pairs:
            a, b = e["source_index"], e["target_index"]
            if mask[t, a] == 1 and mask[t, b] == 1:
                ax_all.plot([features[t, a, 0], features[t, b, 0]],
                            [features[t, a, 1], features[t, b, 1]],
                            color=color, linewidth=1.3, alpha=0.55, zorder=1 + i * 0.01)
        valid = mask[t] == 1
        ax_all.scatter(features[t, valid, 0], features[t, valid, 1], s=32,
                       c=[color], edgecolors="white", linewidths=0.5,
                       label=f"step {t} (t={timestamps[t]:.3f}s, frame {frame_numbers[t]})", zorder=3 + i)
    for edge in edges:
        (t0, k0), (t1, k1) = edge
        if t0 in selected_set and t1 in selected_set and k0 == k1:
            ax_all.plot([features[t0, k0, 0], features[t1, k1, 0]],
                        [features[t0, k0, 1], features[t1, k1, 1]],
                        color="#ed8936", linewidth=1.1, linestyle="--", zorder=10)
    ax_all.set_xlim(0, 1)
    ax_all.set_ylim(1, 0)
    ax_all.set_xlabel("Normalized X")
    ax_all.set_ylabel("Normalized Y")
    ax_all.set_title("Combined spatio-temporal graph (solid = spatial edges per step, dashed orange = temporal edges from temporal_edges.npy)")
    ax_all.legend(loc="upper right", fontsize=7.5, framealpha=0.9)
    ax_all.grid(alpha=0.2)

    for i, t in enumerate(steps):
        ax = fig.add_subplot(gs[1, i])
        draw_step_skeleton(ax, features, mask, edge_pairs, t, keypoints, show_labels=(i == 0))
        missing = [f"{k}:{keypoints[k]}" for k in range(len(keypoints)) if mask[t, k] == 0]
        ax.set_title(f"step {t} | frame {frame_numbers[t]} | t={timestamps[t]:.3f}s\n"
                     f"valid {int(mask[t].sum())}/17, missing {len(missing)}", fontsize=8)
        if i < len(steps) - 1:
            ax.text(0.5, -0.16, f"temporal edges to step {steps[i + 1]}: {step_edge_counts[i]}",
                    transform=ax.transAxes, ha="center", fontsize=7.5, color="#c05621")

    handles = [
        Line2D([0], [0], color="#2b6cb0", lw=2, label="Spatial edge (skeleton_edges.json)"),
        Line2D([0], [0], color="#ed8936", lw=1.5, ls="--", label="Temporal edge (same joint, consecutive valid steps)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#e53e3e", markersize=7, label="Valid detected keypoint (mask=1)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle(f"{video_name} — Spatio-Temporal Graph (selected steps {steps}, frames {frame_numbers[steps].tolist()})\n"
                 "Missing/rejected joints (mask=0) are omitted from drawn edges and have zero-valued features; no edges cross missing frames",
                 fontsize=11)
    fig.subplots_adjust(left=0.04, right=0.99, bottom=0.11, top=0.86, hspace=0.42, wspace=0.15)

    out = OUT_DIR / f"{video_name}_spatiotemporal.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out, steps, frame_numbers[steps].tolist(), timestamps[steps].round(3).tolist(), step_edge_counts


def main():
    before_graph = sha256_dir(GRAPH_DIR)
    before_csv = sha256_dir(POSE_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    keypoints, edge_pairs, adjacency, metadata = load_common()
    print(f"[per-video] keypoints={len(keypoints)}, skeleton_edges={len(edge_pairs)}, adjacency={adjacency.shape}", flush=True)

    for video_name in VIDEOS:
        video = load_video(video_name)
        T = video["features"].shape[0]
        s_out, valid_counts, never_detected, invalid_total = spatial_visualization(
            video_name, video, keypoints, edge_pairs, T
        )
        st_out, steps, frames, times, counts = spatiotemporal_visualization(
            video_name, video, keypoints, edge_pairs
        )
        print(
            f"[per-video] {video_name}: spatial -> {s_out.name} "
            f"(never detected: {never_detected or 'none'}; total mask=0 entries: {invalid_total}); "
            f"spatiotemporal -> {st_out.name} (steps={steps}, frames={frames}, "
            f"timestamps={times}, temporal_edges_between_selected_steps={counts})",
            flush=True,
        )

    after_graph = sha256_dir(GRAPH_DIR)
    after_csv = sha256_dir(POSE_DIR)
    print(f"[per-video] existing graph files unchanged: {all(before_graph.get(k) == v for k, v in after_graph.items() if k in before_graph)}", flush=True)
    print(f"[per-video] original CSV files unchanged: {before_csv == after_csv}", flush=True)
    print(f"[per-video] generated images: {len(list(OUT_DIR.glob('*.png')))}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
