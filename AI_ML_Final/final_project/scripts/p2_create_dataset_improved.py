
from pathlib import Path
import json

import numpy as np
import pandas as pd


# =========================================================
# 1. 경로 및 설정
# =========================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset_improved"
FIXED_SPLIT_PATH = ROOT / "data" / "fixed_split.json"

SEQ_LENGTH = 30
STRIDE = 15

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. Raw Keypoints 불러오기
# =========================================================

def load_raw_keypoints(path):

    if path.suffix == ".npy":

        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion.astype(np.float32)

        raise ValueError(
            f"Invalid processed data shape: {motion.shape}"
        )

    elif path.suffix == ".npz":

        data = np.load(path, allow_pickle=True)["data"]

        df = pd.DataFrame(
            data,
            columns=[
                "frame",
                "landmark",
                "x",
                "y",
                "z",
                "visibility"
            ]
        )

        pts_seq = []

        for frame, group in df.groupby("frame"):

            group = group.sort_values("landmark")

            pts = group[["x", "y", "z"]].values

            if pts.shape != (33, 3):
                raise ValueError(
                    f"Invalid landmark shape in "
                    f"{path.name}, frame {frame}: {pts.shape}"
                )

            pts_seq.append(pts)

        return np.asarray(pts_seq, dtype=np.float32)

    else:
        raise ValueError(f"Unsupported file format: {path}")


# =========================================================
# 3. 관절 각도 계산
# =========================================================

def calculate_angle(a, b, c):

    # b를 중심으로 하는 두 벡터
    ba = a - b
    bc = c - b

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    if norm_ba < 1e-8 or norm_bc < 1e-8:
        return 0.0

    cosine = np.dot(ba, bc) / (norm_ba * norm_bc)

    cosine = np.clip(cosine, -1.0, 1.0)

    angle = np.arccos(cosine)

    return angle / np.pi


def extract_joint_angles(frame):

    # MediaPipe Pose landmark indices
    left_shoulder = frame[11]
    right_shoulder = frame[12]

    left_elbow = frame[13]
    right_elbow = frame[14]

    left_wrist = frame[15]
    right_wrist = frame[16]

    left_hip = frame[23]
    right_hip = frame[24]

    # 팔꿈치 각도
    left_elbow_angle = calculate_angle(
        left_shoulder,
        left_elbow,
        left_wrist
    )

    right_elbow_angle = calculate_angle(
        right_shoulder,
        right_elbow,
        right_wrist
    )

    # 어깨 각도
    # 팔꿈치 - 어깨 - 엉덩이
    left_shoulder_angle = calculate_angle(
        left_elbow,
        left_shoulder,
        left_hip
    )

    right_shoulder_angle = calculate_angle(
        right_elbow,
        right_shoulder,
        right_hip
    )

    return np.array(
        [
            left_elbow_angle,
            right_elbow_angle,
            left_shoulder_angle,
            right_shoulder_angle
        ],
        dtype=np.float32
    )


# =========================================================
# 4. 개선 특징 추출
# =========================================================

def extract_features(motion):

    # motion: (T, 33, 3)

    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(
            f"Invalid motion shape: {motion.shape}"
        )

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    # 1) XYZ 좌표: 99개
    xyz_features = motion.reshape(len(motion), 99)

    # 2) 관절 각도: 4개
    angle_features = np.asarray(
        [extract_joint_angles(frame) for frame in motion],
        dtype=np.float32
    )

    # 3) 프레임 간 XYZ 변화량: 99개
    velocity_features = np.zeros_like(xyz_features)

    velocity_features[1:] = (
        xyz_features[1:] - xyz_features[:-1]
    )

    # 최종 특징 결합: 99 + 4 + 99 = 202
    features = np.concatenate(
        [
            xyz_features,
            angle_features,
            velocity_features
        ],
        axis=1
    )

    return features.astype(np.float32)


# =========================================================
# 5. 시퀀스 생성
# =========================================================

def create_sequences(features):

    sequences = []

    for start in range(
        0,
        len(features) - SEQ_LENGTH + 1,
        STRIDE
    ):

        clip = features[start:start + SEQ_LENGTH]

        sequences.append(clip)

    return sequences


# =========================================================
# 6. 고정 분할 정보 불러오기
# =========================================================

def load_fixed_split():

    if not FIXED_SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Fixed split file not found: {FIXED_SPLIT_PATH}"
        )

    with open(FIXED_SPLIT_PATH, "r", encoding="utf-8") as f:
        split_data = json.load(f)

    return split_data


def get_split_files(split_data, class_name):

    if class_name not in split_data:
        raise KeyError(
            f"Class not found in fixed_split.json: {class_name}"
        )

    class_split = split_data[class_name]

    train_files = class_split.get("train")
    val_files = class_split.get("val", class_split.get("validation"))

    if train_files is None or val_files is None:
        raise ValueError(
            f"Invalid split format for class: {class_name}. "
            "Expected 'train' and 'val' or 'validation'."
        )

    return train_files, val_files


# =========================================================
# 7. 데이터셋 생성
# =========================================================

def build_dataset():

    split_data = load_fixed_split()

    class_dirs = sorted(
        p for p in INPUT_DIR.iterdir()
        if p.is_dir()
    )

    if not class_dirs:
        raise RuntimeError(
            f"No class folders found: {INPUT_DIR}"
        )

    labels = {
        class_dir.name: i
        for i, class_dir in enumerate(class_dirs)
    }

    X_train, y_train = [], []
    X_val, y_val = [], []

    print("=" * 60)
    print("IMPROVED DATASET GENERATION - FIXED SPLIT")
    print("=" * 60)

    for class_dir in class_dirs:

        class_name = class_dir.name
        label = labels[class_name]

        # 실제 폴더에 있는 파일
        available_files = {
            p.name: p
            for p in (
                list(class_dir.glob("*.npz")) +
                list(class_dir.glob("*.npy"))
            )
        }

        # fixed_split.json에 저장된 분할 목록
        train_files, val_files = get_split_files(
            split_data,
            class_name
        )

        # 파일 존재 여부 확인
        selected_files = list(train_files) + list(val_files)

        missing_files = [
            name for name in selected_files
            if name not in available_files
        ]

        if missing_files:
            raise FileNotFoundError(
                f"Missing files in {class_name}: {missing_files}"
            )

        # Train과 Validation 중복 확인
        if set(train_files) & set(val_files):
            raise ValueError(
                f"Train/Validation overlap detected: {class_name}"
            )

        print(f"\nClass: {class_name}")
        print(f"Train videos: {train_files}")
        print(f"Validation videos: {val_files}")

        for split, selected_files in [
            ("train", train_files),
            ("val", val_files)
        ]:

            for filename in selected_files:

                path = available_files[filename]

                motion = load_raw_keypoints(path)

                # 202개 개선 특징 추출
                features = extract_features(motion)

                # 30프레임 시퀀스 생성
                sequences = create_sequences(features)

                if not sequences:
                    print(
                        f"Skipped (too short): {path.name}"
                    )
                    continue

                if split == "train":

                    X_train.extend(sequences)
                    y_train.extend(
                        [label] * len(sequences)
                    )

                else:

                    X_val.extend(sequences)
                    y_val.extend(
                        [label] * len(sequences)
                    )

    if not X_train or not X_val:
        raise RuntimeError(
            "No valid training or validation sequences."
        )

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)

    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)

    # 데이터 저장
    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)

    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)

    with open(
        OUTPUT_DIR / "labels.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            labels,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\n" + "=" * 60)
    print("IMPROVED DATASET CREATED")
    print("=" * 60)

    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print("X_val:", X_val.shape)
    print("y_val:", y_val.shape)

    print("Labels:", labels)

    print("\nFeatures per frame:")
    print("XYZ coordinates: 99")
    print("Joint angles: 4")
    print("Coordinate changes: 99")
    print("Total: 202")

    print("\nSplit source:", FIXED_SPLIT_PATH)
    print("Output:", OUTPUT_DIR)
    print("=" * 60)


if __name__ == "__main__":
    build_dataset()
