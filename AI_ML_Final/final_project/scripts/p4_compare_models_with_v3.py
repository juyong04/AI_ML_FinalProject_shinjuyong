from pathlib import Path
import csv

import numpy as np
import torch
import torch.nn as nn


# =========================================================
# 1. 경로 및 설정
# =========================================================

ROOT = Path(__file__).resolve().parent.parent

TEST_KEYPOINT_DIR = ROOT / "data" / "test_keypoints1"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"

CHECKPOINTS = {
    "99_features": CHECKPOINT_DIR / "best_mlp_baseline.pth",
    "202_features": CHECKPOINT_DIR / "best_mlp_improved.pth",
    "214_features": CHECKPOINT_DIR / "best_mlp_v2.pth",
    "32_features_v3": CHECKPOINT_DIR / "best_mlp_v3.pth",
}

FEATURE_COUNTS = {
    "99_features": 99,
    "202_features": 202,
    "214_features": 214,
    "32_features_v3": 32,
}

SEQ_LENGTH = 30
STRIDE = 15

LABELS = {
    "arnold_press": 0,
    "front_raise": 1,
    "lateral_raise": 2,
    "seated_shoulder_press": 3,
}

IDX_TO_LABEL = {value: key for key, value in LABELS.items()}
CLASS_NAMES = list(LABELS.keys())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


# =========================================================
# 2. 관절 각도 계산
# =========================================================

def calculate_angle(a, b, c):
    ba = a - b
    bc = c - b

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    if norm_ba < 1e-8 or norm_bc < 1e-8:
        return 0.0

    cosine = np.dot(ba, bc) / (norm_ba * norm_bc)
    cosine = np.clip(cosine, -1.0, 1.0)

    # 0~1 범위 (각도 / 180도와 동일)
    return np.arccos(cosine) / np.pi


def extract_joint_angles(frame):
    return np.array([
        calculate_angle(frame[11], frame[13], frame[15]),  # left elbow
        calculate_angle(frame[12], frame[14], frame[16]),  # right elbow
        calculate_angle(frame[13], frame[11], frame[23]),  # left shoulder
        calculate_angle(frame[14], frame[12], frame[24]),  # right shoulder
    ], dtype=np.float32)


# =========================================================
# 3. 모델별 특징 추출
# =========================================================

def extract_features(motion, version):
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    xyz_features = motion.reshape(len(motion), 99)

    # Baseline: XYZ 99개
    if version == "99_features":
        result = xyz_features

    # Improved 202 / V2 214
    elif version in ["202_features", "214_features"]:
        angle_features = np.asarray(
            [extract_joint_angles(frame) for frame in motion],
            dtype=np.float32
        )

        velocity_features = np.zeros_like(xyz_features)
        velocity_features[1:] = xyz_features[1:] - xyz_features[:-1]

        features = [
            xyz_features,
            angle_features,
            velocity_features
        ]

        if version == "214_features":
            elbow_relative = np.concatenate([
                motion[:, 13] - motion[:, 11],
                motion[:, 14] - motion[:, 12]
            ], axis=1)

            wrist_relative = np.concatenate([
                motion[:, 15] - motion[:, 11],
                motion[:, 16] - motion[:, 12]
            ], axis=1)

            features.extend([elbow_relative, wrist_relative])

        result = np.concatenate(features, axis=1)

    # V3: 4 angles + 4 angle changes + 12 normalized relative coords
    #     + 12 relative-coordinate changes = 32 features/frame
    elif version == "32_features_v3":
        angle_features = np.asarray(
            [extract_joint_angles(frame) for frame in motion],
            dtype=np.float32
        )

        angle_changes = np.zeros_like(angle_features)
        angle_changes[1:] = angle_features[1:] - angle_features[:-1]

        # Shoulder center and hip center for each frame
        shoulder_center = (motion[:, 11] + motion[:, 12]) / 2.0
        hip_center = (motion[:, 23] + motion[:, 24]) / 2.0

        torso_lengths = np.linalg.norm(
            shoulder_center - hip_center,
            axis=1
        )

        # Match V3 training: per-video median torso length
        valid_lengths = torso_lengths[
            np.isfinite(torso_lengths) & (torso_lengths > 1e-8)
        ]

        if len(valid_lengths) == 0:
            raise ValueError("Cannot calculate a valid torso scale.")

        torso_scale = float(np.median(valid_lengths))

        # Elbow/wrist positions relative to their same-side shoulder
        elbow_relative = np.concatenate([
            motion[:, 13] - motion[:, 11],
            motion[:, 14] - motion[:, 12]
        ], axis=1)

        wrist_relative = np.concatenate([
            motion[:, 15] - motion[:, 11],
            motion[:, 16] - motion[:, 12]
        ], axis=1)

        relative_features = np.concatenate(
            [elbow_relative, wrist_relative],
            axis=1
        ) / torso_scale

        relative_changes = np.zeros_like(relative_features)
        relative_changes[1:] = (
            relative_features[1:] - relative_features[:-1]
        )

        result = np.concatenate([
            angle_features,
            angle_changes,
            relative_features,
            relative_changes
        ], axis=1)

    else:
        raise ValueError(f"Unknown model version: {version}")

    expected_features = FEATURE_COUNTS[version]
    if result.shape[1] != expected_features:
        raise ValueError(
            f"{version} feature mismatch: "
            f"expected {expected_features}, got {result.shape[1]}"
        )

    return result.astype(np.float32)


# =========================================================
# 4. 시퀀스 생성
# =========================================================

def create_sequences(features):
    sequences = []

    for start in range(0, len(features) - SEQ_LENGTH + 1, STRIDE):
        clip = features[start:start + SEQ_LENGTH]
        sequences.append(clip)

    return np.asarray(sequences, dtype=np.float32)


# =========================================================
# 5. Raw Keypoints 불러오기
# =========================================================

def load_raw_keypoints(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=True) as loaded:
            data = loaded["data"]

        frame_ids = np.unique(data[:, 0])
        pts_seq = []

        for frame_id in frame_ids:
            frame_data = data[data[:, 0] == frame_id]
            frame_data = frame_data[np.argsort(frame_data[:, 1])]
            pts = frame_data[:, 2:5]

            if pts.shape != (33, 3):
                raise ValueError(
                    f"Invalid landmark count: {path.name}, frame {frame_id}"
                )

            pts_seq.append(pts)

        motion = np.asarray(pts_seq, dtype=np.float32)

    elif path.suffix == ".npy":
        motion = np.load(path).astype(np.float32)

    else:
        raise ValueError(f"Unsupported file: {path}")

    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape in {path.name}: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError(f"Non-finite values found in {path.name}")

    return motion


# =========================================================
# 6. MLP 모델 정의
# =========================================================

class ActionMLP(nn.Module):
    def __init__(self, input_size, num_classes=4):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


# =========================================================
# 7. 모델 불러오기
# =========================================================

def load_model(version, checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    feature_count = FEATURE_COUNTS[version]
    input_size = SEQ_LENGTH * feature_count

    # Improved 202 checkpoint is a metadata dictionary.
    if version == "202_features":
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ValueError("Unexpected checkpoint format for 202_features.")

        state_dict = checkpoint["model_state_dict"]

        if "input_size" in checkpoint and checkpoint["input_size"] != input_size:
            raise ValueError(
                f"202 input size mismatch: checkpoint={checkpoint['input_size']}, "
                f"expected={input_size}"
            )

    # Baseline, V2 and V3 checkpoints are raw state_dicts.
    else:
        state_dict = checkpoint

    model = ActionMLP(
        input_size=input_size,
        num_classes=len(LABELS)
    ).to(device)

    model.load_state_dict(state_dict)
    model.eval()

    print(f"\nLoaded model: {version}")
    print("Input size:", input_size)

    if version == "32_features_v3":
        print("V3 feature design: 32 features/frame")

    return model


# =========================================================
# 8. 테스트 파일 목록 준비
# =========================================================

if not TEST_KEYPOINT_DIR.exists():
    raise FileNotFoundError(f"Test folder not found: {TEST_KEYPOINT_DIR}")

test_files = []

for class_dir in sorted(TEST_KEYPOINT_DIR.iterdir()):
    if not class_dir.is_dir():
        continue

    actual_class = class_dir.name
    if actual_class not in LABELS:
        print("Skipping unknown class folder:", actual_class)
        continue

    paths = sorted(
        list(class_dir.glob("*.npz")) +
        list(class_dir.glob("*.npy"))
    )

    for path in paths:
        test_files.append((actual_class, path))

print("\nTotal test files:", len(test_files))

if not test_files:
    raise ValueError("No test files found. Check test_keypoints1 folder.")


# =========================================================
# 9. 네 모델 독립 테스트
# =========================================================

all_results = {}

for version, checkpoint_path in CHECKPOINTS.items():
    print("\n" + "=" * 70)
    print("TESTING MODEL:", version)
    print("=" * 70)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = load_model(version, checkpoint_path)
    results = []

    for actual_class, path in test_files:
        motion = load_raw_keypoints(path)
        features = extract_features(motion, version)
        sequences = create_sequences(features)

        if len(sequences) == 0:
            print("Skipped:", path.name, "(not enough frames)")
            continue

        X_test = torch.tensor(
            sequences,
            dtype=torch.float32
        ).to(device)

        with torch.no_grad():
            outputs = model(X_test)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = probabilities.argmax(dim=1)

        prediction_counts = torch.bincount(
            predictions,
            minlength=len(LABELS)
        )

        predicted_index = prediction_counts.argmax().item()
        predicted_class = IDX_TO_LABEL[predicted_index]

        # Mean probability of the class selected by majority vote
        mean_probabilities = probabilities.mean(dim=0)
        confidence = mean_probabilities[predicted_index].item()

        is_correct = predicted_class == actual_class

        results.append({
            "actual": actual_class,
            "predicted": predicted_class,
            "correct": is_correct,
            "confidence": confidence,
            "file": path.name,
            "sequences": len(sequences),
        })

        print(f"\nFile: {path.name}")
        print(f"Actual: {actual_class}")
        print(f"Predicted: {predicted_class}")
        print(f"Confidence: {confidence:.4f}")
        print(f"Sequences: {len(sequences)}")
        print("Prediction distribution:")

        for index, count in enumerate(prediction_counts.tolist()):
            print(f"  {IDX_TO_LABEL[index]}: {count}")

        print("Result:", "CORRECT" if is_correct else "WRONG")

    all_results[version] = results


# =========================================================
# 10. 최종 정확도 및 혼동행렬
# =========================================================

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

comparison_rows = []

for version, results in all_results.items():
    correct = sum(result["correct"] for result in results)
    total = len(results)
    accuracy = correct / total * 100 if total > 0 else 0.0

    print(f"\nModel: {version}")
    print(f"Correct: {correct}/{total}")
    print(f"Test Accuracy: {accuracy:.2f}%")

    matrix = np.zeros(
        (len(CLASS_NAMES), len(CLASS_NAMES)),
        dtype=int
    )

    class_to_index = {
        name: index for index, name in enumerate(CLASS_NAMES)
    }

    for result in results:
        actual_index = class_to_index[result["actual"]]
        predicted_index = class_to_index[result["predicted"]]
        matrix[actual_index, predicted_index] += 1

    print("\nConfusion Matrix (Rows: Actual / Columns: Predicted)")
    print("Actual\\Predicted", *CLASS_NAMES, sep="\t")

    for name, row in zip(CLASS_NAMES, matrix):
        print(name, *row.tolist(), sep="\t")

    comparison_rows.append({
        "model": version,
        "correct": correct,
        "total": total,
        "accuracy": accuracy
    })


# =========================================================
# 11. 모델 성능 요약
# =========================================================

print("\n" + "=" * 70)
print("MODEL PERFORMANCE SUMMARY")
print("=" * 70)

print(f"{'Model':<20}{'Correct':<15}{'Accuracy':<15}")

for row in comparison_rows:
    print(
        f"{row['model']:<20}"
        f"{row['correct']}/{row['total']:<13}"
        f"{row['accuracy']:.2f}%"
    )


# =========================================================
# 12. 결과 CSV 저장
# =========================================================

RESULT_DIR.mkdir(parents=True, exist_ok=True)

csv_path = RESULT_DIR / "model_comparison_with_v3.csv"

with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)

    writer.writerow([
        "Model",
        "File",
        "Actual",
        "Predicted",
        "Confidence",
        "Sequences",
        "Result"
    ])

    for version, results in all_results.items():
        for result in results:
            writer.writerow([
                version,
                result["file"],
                result["actual"],
                result["predicted"],
                f"{result['confidence']:.4f}",
                result["sequences"],
                "CORRECT" if result["correct"] else "WRONG"
            ])

print("\nResults CSV saved:", csv_path)
print("\n" + "=" * 70)
print("ALL TESTS COMPLETED")
print("=" * 70)
