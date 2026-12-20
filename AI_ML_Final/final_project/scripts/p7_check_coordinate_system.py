"""
P7: Verify coordinate-system consistency between training and independent test data.

This script does NOT retrain the model. It reads the existing MediaPipe XYZ
keypoints and compares:
- shoulder-midpoint -> hip-midpoint torso vector
- left-to-right shoulder vector
- left-to-right hip vector
- elbow/wrist positions relative to shoulder midpoint
- per-video median torso length and vector direction

It processes all training videos (prefixes 1_, 2_, 3_, 5_) and all independent
test videos. Results are saved to:
  results/v3_coordinate_system_check/

Important:
- This is a diagnostic, not an automatic coordinate correction.
- Do not rotate/flip the data based only on this report.
"""

from pathlib import Path
import csv
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = ROOT_DIR / "data" / "raw_keypoints"
TEST_DIR = ROOT_DIR / "data" / "test_keypoints1"
OUT_DIR = ROOT_DIR / "results" / "v3_coordinate_system_check"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PREFIXES = ("1_", "2_", "3_", "5_")
CLASSES = [
    "arnold_press",
    "front_raise",
    "lateral_raise",
    "seated_shoulder_press",
]

LANDMARK_NAMES = {
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    23: "left_hip",
    24: "right_hip",
}


def load_motion(path):
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
    else:
        with np.load(path) as data:
            preferred = ["keypoints", "landmarks", "arr_0", "data"]
            arr = None
            for key in preferred:
                if key in data:
                    arr = np.asarray(data[key])
                    break
            if arr is None:
                if len(data.files) == 1:
                    arr = np.asarray(data[data.files[0]])
                else:
                    raise ValueError(
                        f"Cannot identify array in {path}; keys={data.files}"
                    )

    # Long format: [frame_idx, landmark_idx, x, y, z, visibility]
    if arr.ndim == 2 and arr.shape[1] >= 5:
        frames = []
        frame_ids = np.unique(arr[:, 0])
        for frame_id in frame_ids:
            rows = arr[arr[:, 0] == frame_id]
            rows = rows[np.argsort(rows[:, 1])]
            if len(rows) < 33:
                continue
            # Keep rows whose landmark IDs are exactly 0..32.
            if not np.array_equal(rows[:33, 1].astype(int), np.arange(33)):
                continue
            frames.append(rows[:33, 2:5])
        if not frames:
            raise ValueError(f"No complete 33-landmark frames in {path}")
        return np.asarray(frames, dtype=np.float64)

    if arr.ndim == 3 and arr.shape[1:] == (33, 3):
        return arr.astype(np.float64)

    raise ValueError(f"Unsupported array shape {arr.shape} in {path}")


def safe_unit(v):
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return np.divide(v, n, out=np.zeros_like(v), where=n > 1e-9)


def summarize_vector(vectors, prefix):
    med = np.median(vectors, axis=0)
    mean = np.mean(vectors, axis=0)
    std = np.std(vectors, axis=0)
    unit = safe_unit(vectors)
    unit_med = np.median(unit, axis=0)
    unit_med_norm = np.linalg.norm(unit_med)
    if unit_med_norm > 1e-9:
        unit_med = unit_med / unit_med_norm

    return {
        f"{prefix}_mean_x": mean[0],
        f"{prefix}_mean_y": mean[1],
        f"{prefix}_mean_z": mean[2],
        f"{prefix}_median_x": med[0],
        f"{prefix}_median_y": med[1],
        f"{prefix}_median_z": med[2],
        f"{prefix}_std_x": std[0],
        f"{prefix}_std_y": std[1],
        f"{prefix}_std_z": std[2],
        f"{prefix}_unit_median_x": unit_med[0],
        f"{prefix}_unit_median_y": unit_med[1],
        f"{prefix}_unit_median_z": unit_med[2],
    }


def process_video(path, split, class_name):
    motion = load_motion(path)

    left_shoulder = motion[:, 11, :]
    right_shoulder = motion[:, 12, :]
    left_elbow = motion[:, 13, :]
    right_elbow = motion[:, 14, :]
    left_wrist = motion[:, 15, :]
    right_wrist = motion[:, 16, :]
    left_hip = motion[:, 23, :]
    right_hip = motion[:, 24, :]

    shoulder_mid = (left_shoulder + right_shoulder) / 2
    hip_mid = (left_hip + right_hip) / 2

    # Vectors retain the original MediaPipe XYZ coordinate axes.
    torso_vec = hip_mid - shoulder_mid
    shoulder_vec = right_shoulder - left_shoulder
    hip_vec = right_hip - left_hip

    torso_len = np.linalg.norm(torso_vec, axis=1)
    shoulder_width = np.linalg.norm(shoulder_vec, axis=1)
    hip_width = np.linalg.norm(hip_vec, axis=1)

    torso_scale = float(np.median(torso_len))
    if torso_scale <= 1e-9:
        raise ValueError(f"Invalid torso scale in {path}")

    # Relative positions, normalized by torso length.
    relative = {
        "left_elbow_from_shoulder": (left_elbow - shoulder_mid) / torso_scale,
        "right_elbow_from_shoulder": (right_elbow - shoulder_mid) / torso_scale,
        "left_wrist_from_shoulder": (left_wrist - shoulder_mid) / torso_scale,
        "right_wrist_from_shoulder": (right_wrist - shoulder_mid) / torso_scale,
        "hip_mid_from_shoulder": (hip_mid - shoulder_mid) / torso_scale,
    }

    row = {
        "split": split,
        "class": class_name,
        "video": path.name,
        "num_frames": len(motion),
        "torso_length_median": torso_scale,
        "torso_length_std": float(np.std(torso_len)),
        "shoulder_width_median": float(np.median(shoulder_width)),
        "hip_width_median": float(np.median(hip_width)),
        "shoulder_to_hip_width_ratio": float(
            np.median(shoulder_width) / max(np.median(hip_width), 1e-9)
        ),
    }

    row.update(summarize_vector(torso_vec, "torso_vector"))
    row.update(summarize_vector(shoulder_vec, "shoulder_axis"))
    row.update(summarize_vector(hip_vec, "hip_axis"))

    for name, values in relative.items():
        row.update(summarize_vector(values, name))

    # Axis dominance: absolute component shares of median torso vector.
    torso_med = np.median(torso_vec, axis=0)
    denom = np.sum(np.abs(torso_med)) + 1e-9
    row["torso_abs_x_share"] = abs(torso_med[0]) / denom
    row["torso_abs_y_share"] = abs(torso_med[1]) / denom
    row["torso_abs_z_share"] = abs(torso_med[2]) / denom

    # A simple orientation descriptor in the XY plane.
    row["torso_xy_angle_deg"] = float(
        np.degrees(np.arctan2(torso_med[1], torso_med[0]))
    )
    row["shoulder_xy_angle_deg"] = float(
        np.degrees(np.arctan2(
            np.median(shoulder_vec[:, 1]),
            np.median(shoulder_vec[:, 0])
        ))
    )
    row["hip_xy_angle_deg"] = float(
        np.degrees(np.arctan2(
            np.median(hip_vec[:, 1]),
            np.median(hip_vec[:, 0])
        ))
    )

    return row


def find_video_files(folder, class_name=None, training=False):
    paths = []
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() not in (".npz", ".npy"):
            continue
        if class_name is not None and class_name not in str(p).lower():
            continue
        if training and not p.name.startswith(TRAIN_PREFIXES):
            continue
        paths.append(p)
    return paths


def write_csv(path, rows):
    if not rows:
        return
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_group_summary(path, rows):
    numeric_fields = [
        "torso_abs_x_share", "torso_abs_y_share", "torso_abs_z_share",
        "torso_xy_angle_deg", "shoulder_xy_angle_deg", "hip_xy_angle_deg",
        "torso_length_median", "shoulder_width_median", "hip_width_median",
        "shoulder_to_hip_width_ratio",
    ]
    groups = {}
    for row in rows:
        key = (row["split"], row["class"])
        groups.setdefault(key, []).append(row)

    summary = []
    for (split, class_name), items in groups.items():
        out = {
            "split": split,
            "class": class_name,
            "num_videos": len(items),
        }
        for field in numeric_fields:
            values = np.array([float(x[field]) for x in items])
            out[f"{field}_mean"] = float(values.mean())
            out[f"{field}_std_between_videos"] = float(values.std())
        summary.append(out)

    write_csv(path, summary)


def main():
    if not TRAIN_DIR.exists():
        raise FileNotFoundError(f"Training folder not found: {TRAIN_DIR}")
    if not TEST_DIR.exists():
        raise FileNotFoundError(f"Test folder not found: {TEST_DIR}")

    rows = []

    for class_name in CLASSES:
        train_paths = find_video_files(TRAIN_DIR, class_name, training=True)
        test_paths = find_video_files(TEST_DIR, class_name, training=False)

        for p in train_paths:
            rows.append(process_video(p, "train", class_name))
        for p in test_paths:
            rows.append(process_video(p, "test", class_name))

        print(
            f"{class_name}: train={len(train_paths)}, test={len(test_paths)}"
        )

    detail_path = OUT_DIR / "coordinate_system_video_details.csv"
    summary_path = OUT_DIR / "coordinate_system_group_summary.csv"
    write_csv(detail_path, rows)
    write_group_summary(summary_path, rows)

    print("\nCoordinate system check completed.")
    print(f"Detailed results: {detail_path}")
    print(f"Group summary: {summary_path}")
    print(
        "\nRead torso_abs_*_share and torso_xy_angle_deg first. "
        "These describe the dominant XYZ direction of the shoulder-to-hip "
        "vector in the original coordinate axes."
    )
    print(
        "Do not apply a flip/rotation automatically; interpret the values "
        "together with the original videos and camera views."
    )


if __name__ == "__main__":
    main()
