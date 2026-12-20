"""
P8: Create a torso-local, body-oriented 32-feature dataset.

Purpose:
- Preserve the V3 feature layout (4 angles + 4 angle deltas +
  12 relative landmark coordinates + 12 coordinate deltas).
- Re-express shoulder/elbow/wrist/hip positions in a body-local coordinate
  frame rather than the original camera XYZ axes.

Body-local frame per frame:
  origin: shoulder midpoint
  local X: left shoulder -> right shoulder, normalized
  local Y: shoulder midpoint -> hip midpoint, orthogonalized against X
  local Z: cross(X, Y)

Coordinates:
  elbow and wrist positions relative to shoulder midpoint, divided by torso
  length, then projected onto the local X/Y/Z basis.

Important:
- This is a candidate normalization, not a guaranteed camera-invariant transform.
- Local axes may become unstable if shoulder/torso landmarks are unreliable.
- It does not use test videos when building the training dataset.
- Same fixed video split as V3: 1_,2_,3_,5_ train; 4_ validation.
- Test videos are not included in this dataset.

Expected input:
  data/raw_keypoints/
  fixed filename prefixes (same split as V3)

Output:
  data/dataset_v4_body_local/
"""

from pathlib import Path
import json
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
KEYPOINT_DIR = ROOT_DIR / "data" / "raw_keypoints"
SPLIT_PATH = ROOT_DIR / "data" / "fixed_split.json"
OUTPUT_DIR = ROOT_DIR / "data" / "dataset_v4_body_local"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "arnold_press",
    "front_raise",
    "lateral_raise",
    "seated_shoulder_press",
]
LABEL_MAP = {name: i for i, name in enumerate(CLASSES)}

SEQUENCE_LENGTH = 30
STRIDE = 15
EPS = 1e-8


def load_keypoints(path):
    with np.load(path) as data:
        for key in ["keypoints", "landmarks", "arr_0", "data"]:
            if key in data:
                arr = np.asarray(data[key])
                break
        else:
            if len(data.files) == 1:
                arr = np.asarray(data[data.files[0]])
            else:
                raise ValueError(f"Cannot identify keypoints in {path}: {data.files}")

    # V3 source format: [frame_idx, landmark_idx, x, y, z, visibility]
    if arr.ndim == 2 and arr.shape[1] >= 5:
        frame_ids = np.unique(arr[:, 0])
        frames = []
        for frame_id in frame_ids:
            rows = arr[arr[:, 0] == frame_id]
            rows = rows[np.argsort(rows[:, 1])]
            if len(rows) < 33:
                continue
            frames.append(rows[:33, 2:5])
        if not frames:
            raise ValueError(f"No valid frames in {path}")
        return np.asarray(frames, dtype=np.float32)

    if arr.ndim == 3 and arr.shape[1:] == (33, 3):
        return arr.astype(np.float32)

    raise ValueError(f"Unsupported keypoint shape {arr.shape} in {path}")


def unit(v):
    n = np.linalg.norm(v)
    if n < EPS:
        return None
    return v / n


def calculate_angle(a, b, c):
    ba = a - b
    bc = c - b
    n1 = np.linalg.norm(ba)
    n2 = np.linalg.norm(bc)
    if n1 < EPS or n2 < EPS:
        return 0.0
    cosine = np.dot(ba, bc) / (n1 * n2)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def extract_body_local_base(motion):
    """
    Returns (num_frames, 16):
      [4 normalized joint angles, 12 local elbow/wrist XYZ coordinates]
    """
    shoulder_mids = (motion[:, 11] + motion[:, 12]) / 2.0
    hip_mids = (motion[:, 23] + motion[:, 24]) / 2.0
    torso_lengths = np.linalg.norm(hip_mids - shoulder_mids, axis=1)
    valid_lengths = torso_lengths[torso_lengths > EPS]
    if len(valid_lengths) == 0:
        raise ValueError("No valid torso lengths found.")

    # Per-video robust scale, same principle as V3.
    torso_scale = float(np.median(valid_lengths))

    features = []
    invalid_frame_count = 0

    for frame in motion:
        left_shoulder = frame[11]
        right_shoulder = frame[12]
        shoulder_mid = (left_shoulder + right_shoulder) / 2.0
        hip_mid = (frame[23] + frame[24]) / 2.0

        # Local X: left shoulder -> right shoulder.
        axis_x = unit(right_shoulder - left_shoulder)
        if axis_x is None:
            invalid_frame_count += 1
            continue

        # Local Y: shoulder -> hip, orthogonalized against local X.
        torso_vec = hip_mid - shoulder_mid
        y_orthogonal = torso_vec - np.dot(torso_vec, axis_x) * axis_x
        axis_y = unit(y_orthogonal)
        if axis_y is None:
            invalid_frame_count += 1
            continue

        # Local Z completes a right-handed orthonormal frame.
        axis_z = unit(np.cross(axis_x, axis_y))
        if axis_z is None:
            invalid_frame_count += 1
            continue

        # Re-orthogonalize Y to reduce numerical drift.
        axis_y = unit(np.cross(axis_z, axis_x))
        basis = np.stack([axis_x, axis_y, axis_z], axis=0)

        angles = np.array([
            calculate_angle(frame[11], frame[13], frame[15]),
            calculate_angle(frame[12], frame[14], frame[16]),
            calculate_angle(frame[13], frame[11], frame[23]),
            calculate_angle(frame[14], frame[12], frame[24]),
        ], dtype=np.float32) / 180.0

        relative_points = [
            (frame[13] - shoulder_mid) / torso_scale,  # left elbow
            (frame[14] - shoulder_mid) / torso_scale,  # right elbow
            (frame[15] - shoulder_mid) / torso_scale,  # left wrist
            (frame[16] - shoulder_mid) / torso_scale,  # right wrist
        ]

        local_coords = []
        for point in relative_points:
            local_coords.extend((basis @ point).tolist())

        features.append(
            np.concatenate([angles, np.asarray(local_coords, dtype=np.float32)])
        )

    if invalid_frame_count:
        print(
            f"WARNING: skipped {invalid_frame_count} frames with invalid local axes."
        )

    if not features:
        raise ValueError("No valid body-local feature frames.")

    return np.asarray(features, dtype=np.float32)


def make_v4_features(motion):
    base = extract_body_local_base(motion)
    # 16 base channels + their frame-to-frame deltas = 32 channels.
    delta = np.zeros_like(base)
    if len(base) > 1:
        delta[1:] = base[1:] - base[:-1]
    return np.concatenate([base, delta], axis=1).astype(np.float32)


def make_sequences(features, label):
    X, y = [], []
    if len(features) < SEQUENCE_LENGTH:
        return X, y

    for start in range(0, len(features) - SEQUENCE_LENGTH + 1, STRIDE):
        end = start + SEQUENCE_LENGTH
        X.append(features[start:end])
        y.append(label)

    return X, y


def get_split_from_filename(path):
    """
    Use the same fixed split as V3:
      train: videos whose filename starts with 1_, 2_, 3_, or 5_
      val:   videos whose filename starts with 4_
    """
    prefix = path.name[:2]
    if prefix in {"1_", "2_", "3_", "5_"}:
        return "train"
    if prefix == "4_":
        return "val"
    return None

def normalize_name(value):
    return Path(str(value)).name


def main():
    if not KEYPOINT_DIR.exists():
        raise FileNotFoundError(KEYPOINT_DIR)
    X_train, y_train, X_val, y_val = [], [], [], []
    split_report = []

    for class_name in CLASSES:
        label = LABEL_MAP[class_name]
        files = sorted(KEYPOINT_DIR.rglob("*.npz"))
        class_files = [p for p in files if class_name in str(p).lower()]

        train_files = [p for p in class_files if get_split_from_filename(p) == "train"]
        val_files = [p for p in class_files if get_split_from_filename(p) == "val"]

        print(
            f"{class_name}: train videos={len(train_files)}, "
            f"validation videos={len(val_files)}"
        )

        for split_name, selected_files, X_out, y_out in [
            ("train", train_files, X_train, y_train),
            ("val", val_files, X_val, y_val),
        ]:
            for path in selected_files:
                motion = load_keypoints(path)
                features = make_v4_features(motion)
                X_seq, y_seq = make_sequences(features, label)
                X_out.extend(X_seq)
                y_out.extend(y_seq)
                split_report.append({
                    "split": split_name,
                    "class": class_name,
                    "video": path.name,
                    "frames": len(features),
                    "sequences": len(X_seq),
                })

    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.int64)

    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)
    np.save(OUTPUT_DIR / "label_map.npy", np.array(CLASSES, dtype=object))

    import csv
    with open(
        OUTPUT_DIR / "split_report.csv", "w",
        newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(split_report[0].keys()))
        writer.writeheader()
        writer.writerows(split_report)

    print("\nDataset creation completed.")
    print(f"X_train: {X_train.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"X_val:   {X_val.shape}")
    print(f"y_val:   {y_val.shape}")
    print(f"Saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
