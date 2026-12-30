# Spatio-Temporal Graph Construction Report

## 1. Graph Construction Methodology
Implemented in `src/build_graphs.py` (CPU-only, read-only on original `data/pose_csv/*.csv`).
All new outputs are stored exclusively in `data/graph/`; no original CSV was modified.
Reused `KEYPOINT_NAMES` from `src/extract_poses.py` and `SKELETON_EDGES` from `src/visualize_poses.py`.

## 2. Spatial Graph
- Nodes: 17 COCO keypoints (17x17 adjacency).
- Edges: 16 undirected edges from `src/visualize_poses.py`.
- Self-loops: included (diagonal = 1).
- Adjacency normalization: D^(-1/2) A D^(-1/2); raw binary adjacency saved separately as `spatial_adjacency.npy`.

## 3. Temporal Graph
- Timeline: uniform 0.5s steps over each video's sampled frame range (2 FPS extraction).
- Edge format: `(E, 2, 2)` int32 array where each edge is `[[t, k], [t+1, k]]`: joint `k` at chronological step `t` connects to the same joint `k` at step `t+1`.
- Policy: edges are created only when both `mask[t, k] == 1` and `mask[t+1, k] == 1`; maximum allowed gap = 1 step (0.5s). No edges cross missing/ambiguous frames.

## 4. Keypoint Ordering (indices 0-16)
0:nose, 1:left_eye, 2:right_eye, 3:left_ear, 4:right_ear, 5:left_shoulder, 6:right_shoulder, 7:left_elbow, 8:right_elbow, 9:left_wrist, 10:right_wrist, 11:left_hip, 12:right_hip, 13:left_knee, 14:right_knee, 15:left_ankle, 16:right_ankle

## 5. Skeleton Connections
- nose (0) <-> left_eye (1)
- nose (0) <-> right_eye (2)
- left_eye (1) <-> left_ear (3)
- right_eye (2) <-> right_ear (4)
- left_shoulder (5) <-> right_shoulder (6)
- left_shoulder (5) <-> left_elbow (7)
- left_elbow (7) <-> left_wrist (9)
- right_shoulder (6) <-> right_elbow (8)
- right_elbow (8) <-> right_wrist (10)
- left_shoulder (5) <-> left_hip (11)
- right_shoulder (6) <-> right_hip (12)
- left_hip (11) <-> right_hip (12)
- left_hip (11) <-> left_knee (13)
- left_knee (13) <-> left_ankle (15)
- right_hip (12) <-> right_knee (14)
- right_knee (14) <-> right_ankle (16)

## 6. Feature Tensor Structure
- `video_XX_features.npy`: float32 `(T, 17, 3)` = `[x_normalized, y_normalized, confidence]`.
- `video_XX_mask.npy`: uint8 `(T, 17)`, 1 = accepted valid keypoint, 0 = missing / rejected / ambiguous.
- `video_XX_timestamps.npy`: float64 `(T,)`, original sampled timestamps in seconds.
- `video_XX_frame_numbers.npy`: int64 `(T,)`, original sampled frame numbers.
- `video_XX_temporal_edges.npy`: int32 `(E, 2, 2)`, documented in section 3.
- Invalid entries have all three feature channels set to 0.0 with `mask = 0`; they are not genuine zero-valued observations.

## 7. Coordinate Normalization
x_normalized = x / video_width; y_normalized = y / video_height, using each video's actual dimensions from `data/video_manifest.csv`.
No resizing or cross-video coordinate mixing: video_03 uses 480x360, all others 640x360.
Confidence below 0.25 is rejected (mask = 0), matching the pose-visualization threshold.

## 8. Missing-Keypoint Handling
- No interpolation, extrapolation, or fabricated coordinates/confidences.
- Missing frames remain on the 0.5s timeline as all-zero features with `mask = 0` (not silently discarded).
- Low-confidence/out-of-bounds joints are set to zero with `mask = 0` and counted separately.

## 9. Subject-Selection Strategy and Assumptions
- `person_id` in the source CSVs is a per-frame detection index, not a persistent tracking ID.
- A greedy track-building pass links detections across timeline steps using normalized centroid distance (<= 0.3) and >= 1 valid joints; tracks may skip up to 2 empty steps without fabricating observations.
- The highest-scoring persistent track (length*10 + sum(valid_count*mean_confidence)) is selected as the presumed infant.
- Frames where the primary track is present are `accepted_primary`; a unique compatible continuation may be `accepted_continuation`; otherwise the frame is `ambiguous` or `no_detection` (all keypoints invalid).
- Assumption: the dominant, spatially persistent detection corresponds to the infant in the curated infant segment. Visual identity of selected versus rejected persons was **Not verified**; no clinical identity or SMA label is inferred.

## 10. Tensor Dimensions and Statistics per Video
| Video | Resolution | FPS | T | Features | Mask | Temporal edges | Valid keypoints | Low-conf rejected | Missing steps | Ambiguous steps |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| video_01 | 640x360 | 29.970 | 81 | (81, 17, 3) | (81, 17) | 1358 | 1376 | 1 | 0 | 0 |
| video_02 | 640x360 | 29.970 | 81 | (81, 17, 3) | (81, 17) | 1197 | 1272 | 105 | 0 | 0 |
| video_03 | 480x360 | 30.000 | 77 | (77, 17, 3) | (77, 17) | 1241 | 1271 | 38 | 0 | 0 |
| video_04 | 640x360 | 23.976 | 37 | (37, 17, 3) | (37, 17) | 193 | 301 | 107 | 13 | 0 |
| video_05 | 640x360 | 29.970 | 81 | (81, 17, 3) | (81, 17) | 1335 | 1362 | 15 | 0 | 0 |

## 11. Validation Results
| Check | Result | Detail |
|---|---|---|
| 1. Spatial adjacency shape (17, 17) | PASS | (17, 17) |
| 2a. Adjacency symmetric | PASS | max|A-A^T| = 0 |
| 2b. Normalized adjacency symmetric | PASS | max|An-An^T| = 0.00e+00 |
| 3. Keypoint ordering consistent across all videos | PASS | 17 COCO names in identical order |
| 4. video_01 feature shape (T,17,3) | PASS | (81, 17, 3) |
| 5. video_01 mask shape (T,17) | PASS | (81, 17) |
| 4. video_02 feature shape (T,17,3) | PASS | (81, 17, 3) |
| 5. video_02 mask shape (T,17) | PASS | (81, 17) |
| 4. video_03 feature shape (T,17,3) | PASS | (77, 17, 3) |
| 5. video_03 mask shape (T,17) | PASS | (77, 17) |
| 4. video_04 feature shape (T,17,3) | PASS | (37, 17, 3) |
| 5. video_04 mask shape (T,17) | PASS | (37, 17) |
| 4. video_05 feature shape (T,17,3) | PASS | (81, 17, 3) |
| 5. video_05 mask shape (T,17) | PASS | (81, 17) |
| 6. Timestamps chronologically ordered | PASS | strictly increasing in every video |
| 7. Coordinates normalized by actual video width/height | PASS | max abs error vs raw/width,height = 2.98e-08 |
| 8. Confidence within [0, 1] | PASS | valid keypoint confidence range = [0.2511, 0.9974] |
| 9. No NaN or infinite values in features/timestamps | PASS | all finite |
| 10. Missing keypoints explicitly represented by mask=0 and zero features | PASS | invalid entries are all-zero with mask=0 |
| 11-12. Temporal edges connect identical joint in consecutive valid steps (no gap crossing) | PASS | video_01: 1358 edges (expected 1358); video_02: 1197 edges (expected 1197); video_03: 1241 edges (expected 1241); video_04: 193 edges (expected 193); video_05: 1335 edges (expected 1335) |
| 13. All five videos processed | PASS | video_01, video_02, video_03, video_04, video_05 |
| 14. Original CSV SHA-256 unchanged before/after | PASS | all 6 hashes identical |

Overall validation: ALL PASSED (22/22)

## 12. Original CSV SHA-256 Verification
| File | Before | After | Match |
|---|---|---|---|
| all_videos_pose.csv | `72ef8275503b1a0f084b07c687a44593e806df5bd8774bdd63992714eef2d457` | `72ef8275503b1a0f084b07c687a44593e806df5bd8774bdd63992714eef2d457` | YES |
| video_01_pose.csv | `0f5b91dec33625b3c3f4457c26826f6fca31d283aec9be235f90d133d84bbe0f` | `0f5b91dec33625b3c3f4457c26826f6fca31d283aec9be235f90d133d84bbe0f` | YES |
| video_02_pose.csv | `2361147aa751dd41aac4fd7a533b1c68adf595e66d7a2543c36de5c77c8535f3` | `2361147aa751dd41aac4fd7a533b1c68adf595e66d7a2543c36de5c77c8535f3` | YES |
| video_03_pose.csv | `9eb2246a1e1254f8b78e3b3026c8a55a63bd7785e68c3290f56e0a4b4c3ad633` | `9eb2246a1e1254f8b78e3b3026c8a55a63bd7785e68c3290f56e0a4b4c3ad633` | YES |
| video_04_pose.csv | `f657e63c2d2071079ceaac36a8f4e9688493495ffa133c823e1465d35f92e87f` | `f657e63c2d2071079ceaac36a8f4e9688493495ffa133c823e1465d35f92e87f` | YES |
| video_05_pose.csv | `509dfa4ea6878ed8fd65bf70b7f0ca98995045f11e4e0e4ebb7f013aa447a5cb` | `509dfa4ea6878ed8fd65bf70b7f0ca98995045f11e4e0e4ebb7f013aa447a5cb` | YES |

## 13. Generated Output Files
Inside `data/graph/`:
- `keypoint_order.json` (286 bytes)
- `metadata.json` (146025 bytes)
- `normalized_adjacency.npy` (1284 bytes)
- `skeleton_edges.json` (2114 bytes)
- `spatial_adjacency.npy` (1284 bytes)
- `subject_selection.json` (127008 bytes)
- `video_01_features.npy` (16652 bytes)
- `video_01_frame_numbers.npy` (776 bytes)
- `video_01_mask.npy` (1505 bytes)
- `video_01_temporal_edges.npy` (21856 bytes)
- `video_01_timestamps.npy` (776 bytes)
- `video_02_features.npy` (16652 bytes)
- `video_02_frame_numbers.npy` (776 bytes)
- `video_02_mask.npy` (1505 bytes)
- `video_02_temporal_edges.npy` (19280 bytes)
- `video_02_timestamps.npy` (776 bytes)
- `video_03_features.npy` (15836 bytes)
- `video_03_frame_numbers.npy` (744 bytes)
- `video_03_mask.npy` (1437 bytes)
- `video_03_temporal_edges.npy` (19984 bytes)
- `video_03_timestamps.npy` (744 bytes)
- `video_04_features.npy` (7676 bytes)
- `video_04_frame_numbers.npy` (424 bytes)
- `video_04_mask.npy` (757 bytes)
- `video_04_temporal_edges.npy` (3216 bytes)
- `video_04_timestamps.npy` (424 bytes)
- `video_05_features.npy` (16652 bytes)
- `video_05_frame_numbers.npy` (776 bytes)
- `video_05_mask.npy` (1505 bytes)
- `video_05_temporal_edges.npy` (21488 bytes)
- `video_05_timestamps.npy` (776 bytes)
- `visualizations/adjacency_heatmap.png` (84843 bytes)
- `visualizations/missing_keypoint_handling.png` (105603 bytes)
- `visualizations/spatial_skeleton_graph.png` (94832 bytes)
- `visualizations/spatiotemporal_example.png` (125591 bytes)

## 14. Known Limitations and Unresolved Issues
- `yolov8n-pose.pt` is a general human pose model, not infant-specific; no clinical validation of detections.
- Person identity across frames is inferred from spatial/temporal persistence only; visual verification of infant versus caregiver was not performed.
- 13 sampled frames in `video_04` have no detection and remain invalid (no interpolation).
- Low-confidence joints (especially ankles/knees) are masked out rather than imputed.
- Only 5 unlabelled short clips; no train/val split, clinical labels, ST-GCN model, or SMA classifier in this stage.
