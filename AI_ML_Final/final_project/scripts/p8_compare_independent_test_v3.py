"""
P8 independent test:
Compare the existing V3 model and P8 body-local model on the same
four independent test videos.

Expected:
  data/test_keypoints1/<class_name>/*.npz
  checkpoints/best_mlp_v3.pth
  checkpoints/best_mlp_v4_body_local.pth

Outputs:
  results/p8_independent_test_comparison.csv
  results/p8_independent_test_window_predictions.csv
"""

from pathlib import Path
import csv
import numpy as np
import torch
import torch.nn as nn


ROOT_DIR = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT_DIR / "data" / "test_keypoints1"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "arnold_press",
    "front_raise",
    "lateral_raise",
    "seated_shoulder_press",
]
LABEL_MAP = {name: i for i, name in enumerate(CLASS_NAMES)}
SEQUENCE_LENGTH = 30
STRIDE = 15
EPS = 1e-8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ActionMLP(nn.Module):
    def __init__(self, input_size=960, num_classes=4):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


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
                raise ValueError(f"Cannot identify array in {path}: {data.files}")

    if arr.ndim == 2 and arr.shape[1] >= 5:
        frame_ids = np.unique(arr[:, 0])
        frames = []
        for frame_id in frame_ids:
            rows = arr[arr[:, 0] == frame_id]
            rows = rows[np.argsort(rows[:, 1])]
            if len(rows) >= 33:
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


def angle(a, b, c):
    ba = a - b
    bc = c - b
    n1, n2 = np.linalg.norm(ba), np.linalg.norm(bc)
    if n1 < EPS or n2 < EPS:
        return 0.0
    cosv = np.dot(ba, bc) / (n1 * n2)
    return float(np.degrees(np.arccos(np.clip(cosv, -1.0, 1.0))))


def get_angles(frame):
    return np.array([
        angle(frame[11], frame[13], frame[15]),
        angle(frame[12], frame[14], frame[16]),
        angle(frame[13], frame[11], frame[23]),
        angle(frame[14], frame[12], frame[24]),
    ], dtype=np.float32) / 180.0


def get_relative_points(frame, torso_scale):
    shoulder_mid = (frame[11] + frame[12]) / 2.0
    points = [
        (frame[13] - shoulder_mid) / torso_scale,
        (frame[14] - shoulder_mid) / torso_scale,
        (frame[15] - shoulder_mid) / torso_scale,
        (frame[16] - shoulder_mid) / torso_scale,
    ]
    return np.asarray(points, dtype=np.float32).reshape(-1)


def make_v3_features(motion):
    shoulder_mids = (motion[:, 11] + motion[:, 12]) / 2.0
    hip_mids = (motion[:, 23] + motion[:, 24]) / 2.0
    torso_lengths = np.linalg.norm(hip_mids - shoulder_mids, axis=1)
    valid = torso_lengths[torso_lengths > EPS]
    if len(valid) == 0:
        raise ValueError("No valid torso scale for V3.")
    scale = float(np.median(valid))

    base = []
    for frame in motion:
        base.append(np.concatenate([
            get_angles(frame),
            get_relative_points(frame, scale),
        ]))
    base = np.asarray(base, dtype=np.float32)

    delta = np.zeros_like(base)
    if len(base) > 1:
        delta[1:] = base[1:] - base[:-1]

    # V3 feature order: angles(4), angle deltas(4),
    # relative coords(12), relative coord deltas(12).
    return np.concatenate([
        base[:, :4],
        delta[:, :4],
        base[:, 4:],
        delta[:, 4:],
    ], axis=1).astype(np.float32)


def make_p8_features(motion):
    shoulder_mids = (motion[:, 11] + motion[:, 12]) / 2.0
    hip_mids = (motion[:, 23] + motion[:, 24]) / 2.0
    torso_lengths = np.linalg.norm(hip_mids - shoulder_mids, axis=1)
    valid = torso_lengths[torso_lengths > EPS]
    if len(valid) == 0:
        raise ValueError("No valid torso scale for P8.")
    scale = float(np.median(valid))

    base_rows = []
    for frame in motion:
        left_shoulder = frame[11]
        right_shoulder = frame[12]
        shoulder_mid = (left_shoulder + right_shoulder) / 2.0
        hip_mid = (frame[23] + frame[24]) / 2.0

        axis_x = unit(right_shoulder - left_shoulder)
        if axis_x is None:
            continue

        torso_vec = hip_mid - shoulder_mid
        y_orth = torso_vec - np.dot(torso_vec, axis_x) * axis_x
        axis_y = unit(y_orth)
        if axis_y is None:
            continue

        axis_z = unit(np.cross(axis_x, axis_y))
        if axis_z is None:
            continue
        axis_y = unit(np.cross(axis_z, axis_x))
        basis = np.stack([axis_x, axis_y, axis_z], axis=0)

        relative_points = [
            (frame[13] - shoulder_mid) / scale,
            (frame[14] - shoulder_mid) / scale,
            (frame[15] - shoulder_mid) / scale,
            (frame[16] - shoulder_mid) / scale,
        ]
        local_coords = []
        for point in relative_points:
            local_coords.extend((basis @ point).tolist())

        base_rows.append(np.concatenate([
            get_angles(frame),
            np.asarray(local_coords, dtype=np.float32),
        ]))

    base = np.asarray(base_rows, dtype=np.float32)
    if len(base) == 0:
        raise ValueError("No valid P8 feature frames.")

    delta = np.zeros_like(base)
    if len(base) > 1:
        delta[1:] = base[1:] - base[:-1]
    return np.concatenate([base, delta], axis=1).astype(np.float32)


def make_sequences(features):
    sequences = []
    for start in range(0, len(features) - SEQUENCE_LENGTH + 1, STRIDE):
        sequences.append(features[start:start + SEQUENCE_LENGTH])
    if not sequences:
        raise ValueError(
            f"Not enough frames ({len(features)}) to make a 30-frame sequence."
        )
    return np.asarray(sequences, dtype=np.float32)


def find_class_from_path(path):
    """Use the parent folder name as the ground-truth class."""
    class_name = path.parent.name.lower()
    if class_name in LABEL_MAP:
        return class_name

    # Fallback for files stored directly under TEST_DIR.
    lower = path.name.lower()
    matches = [name for name in CLASS_NAMES if name in lower]
    if len(matches) == 1:
        return matches[0]

    raise ValueError(
        f"Could not infer the true class from path: {path}. "
        "Expected the parent folder to be one of: " + ", ".join(CLASS_NAMES)
    )


def load_model(checkpoint_path):
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    model = ActionMLP().to(DEVICE)
    state = torch.load(checkpoint_path, map_location=DEVICE)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model


def predict_windows(model, sequences):
    tensor = torch.from_numpy(sequences).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    preds = probs.argmax(axis=1)
    return preds, probs


def majority_vote(preds):
    counts = np.bincount(preds, minlength=len(CLASS_NAMES))
    # np.argmax consistently chooses the lower class index on ties.
    return int(np.argmax(counts)), counts


def main():
    if not TEST_DIR.exists():
        raise FileNotFoundError(TEST_DIR)

    files = sorted(TEST_DIR.rglob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz test keypoints found in {TEST_DIR}")

    v3_model = load_model(CHECKPOINT_DIR / "best_mlp_v3.pth")
    p8_model = load_model(CHECKPOINT_DIR / "best_mlp_v4_body_local.pth")

    video_rows = []
    window_rows = []

    print(f"Device: {DEVICE}")
    print(f"Independent test keypoint files: {len(files)}")
    for file in files:
        print(f"  - {file.relative_to(ROOT_DIR)}")

    for path in files:
        true_class = find_class_from_path(path)
        true_label = LABEL_MAP[true_class]
        motion = load_keypoints(path)

        v3_features = make_v3_features(motion)
        p8_features = make_p8_features(motion)

        v3_seq = make_sequences(v3_features)
        p8_seq = make_sequences(p8_features)

        if len(v3_seq) != len(p8_seq):
            raise ValueError(
                f"V3/P8 sequence count mismatch for {path.name}: "
                f"{len(v3_seq)} vs {len(p8_seq)}"
            )

        v3_preds, v3_probs = predict_windows(v3_model, v3_seq)
        p8_preds, p8_probs = predict_windows(p8_model, p8_seq)

        v3_majority, v3_counts = majority_vote(v3_preds)
        p8_majority, p8_counts = majority_vote(p8_preds)

        v3_conf = float(np.mean(np.max(v3_probs, axis=1)))
        p8_conf = float(np.mean(np.max(p8_probs, axis=1)))

        video_rows.append({
            "video": path.name,
            "true_class": true_class,
            "v3_predicted_class": CLASS_NAMES[v3_majority],
            "v3_correct": int(v3_majority == true_label),
            "v3_mean_window_max_probability": v3_conf,
            "v3_window_counts": "|".join(
                f"{CLASS_NAMES[i]}:{int(v3_counts[i])}"
                for i in range(len(CLASS_NAMES))
            ),
            "p8_predicted_class": CLASS_NAMES[p8_majority],
            "p8_correct": int(p8_majority == true_label),
            "p8_mean_window_max_probability": p8_conf,
            "p8_window_counts": "|".join(
                f"{CLASS_NAMES[i]}:{int(p8_counts[i])}"
                for i in range(len(CLASS_NAMES))
            ),
            "num_windows": len(v3_seq),
        })

        for i in range(len(v3_seq)):
            window_rows.append({
                "video": path.name,
                "true_class": true_class,
                "window_index": i,
                "v3_predicted_class": CLASS_NAMES[int(v3_preds[i])],
                "v3_max_probability": float(np.max(v3_probs[i])),
                "p8_predicted_class": CLASS_NAMES[int(p8_preds[i])],
                "p8_max_probability": float(np.max(p8_probs[i])),
            })

        print(f"\nVideo: {path.name} | True: {true_class}")
        print(
            f"  V3: {CLASS_NAMES[v3_majority]} "
            f"({'CORRECT' if v3_majority == true_label else 'WRONG'}), "
            f"windows={v3_counts.tolist()}, mean confidence={v3_conf:.4f}"
        )
        print(
            f"  P8: {CLASS_NAMES[p8_majority]} "
            f"({'CORRECT' if p8_majority == true_label else 'WRONG'}), "
            f"windows={p8_counts.tolist()}, mean confidence={p8_conf:.4f}"
        )

    v3_accuracy = sum(r["v3_correct"] for r in video_rows) / len(video_rows)
    p8_accuracy = sum(r["p8_correct"] for r in video_rows) / len(video_rows)

    summary_path = RESULTS_DIR / "p8_independent_test_comparison.csv"
    with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(video_rows[0].keys()))
        writer.writeheader()
        writer.writerows(video_rows)

    window_path = RESULTS_DIR / "p8_independent_test_window_predictions.csv"
    with open(window_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(window_rows[0].keys()))
        writer.writeheader()
        writer.writerows(window_rows)

    print("\n" + "=" * 60)
    print("INDEPENDENT TEST SUMMARY")
    print("=" * 60)
    print(f"V3 accuracy: {v3_accuracy * 100:.2f}% ({sum(r['v3_correct'] for r in video_rows)}/{len(video_rows)})")
    print(f"P8 accuracy: {p8_accuracy * 100:.2f}% ({sum(r['p8_correct'] for r in video_rows)}/{len(video_rows)})")
    print(f"Saved: {summary_path}")
    print(f"Saved: {window_path}")


if __name__ == "__main__":
    main()
