
import numpy as np
import json
from pathlib import Path


# ==========================================
# 1. 기본 설정
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset_v2"
FIXED_SPLIT_PATH = ROOT / "data" / "fixed_split.json"

SEQ_LENGTH = 30
STRIDE = 15

# MediaPipe BlazePose Landmark 번호
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24

# 특징 개수
# XYZ 좌표 99
# 관절 각도 4
# XYZ 변화량 99
# 팔꿈치 상대 좌표 6
# 손목 상대 좌표 6
FEATURES_PER_FRAME = 214


# ==========================================
# 2. 관절 각도 계산
# ==========================================

def calculate_angle(a, b, c):

    ba = a - b
    bc = c - b

    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denominator < 1e-8:
        return 0.0

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    angle = np.arccos(cosine)

    return angle / np.pi


# ==========================================
# 3. NPZ 파일 불러오기
# ==========================================

def load_keypoints(npz_path):

    data = np.load(npz_path)["data"]

    frame_indices = np.unique(data[:, 0].astype(int))

    frames = []

    for frame_idx in frame_indices:

        frame_data = data[
            data[:, 0].astype(int) == frame_idx
        ]

        landmarks = np.zeros((33, 3), dtype=np.float32)
        found_landmarks = set()

        for row in frame_data:

            landmark_idx = int(row[1])

            if 0 <= landmark_idx < 33:

                landmarks[landmark_idx] = row[2:5]
                found_landmarks.add(landmark_idx)

        if len(found_landmarks) != 33:
            raise ValueError(
                f"Missing landmarks in {npz_path.name}, "
                f"frame {frame_idx}: "
                f"found {len(found_landmarks)}/33"
            )

        frames.append(landmarks)

    motion = np.asarray(frames, dtype=np.float32)

    if not np.isfinite(motion).all():
        raise ValueError(
            f"NaN or Inf detected: {npz_path.name}"
        )

    return motion


# ==========================================
# 4. 프레임별 특징 추출
# ==========================================

def extract_features(landmarks):

    xyz_features = []
    angle_features = []
    elbow_relative_features = []
    wrist_relative_features = []

    for frame in landmarks:

        # ------------------------------
        # 1) XYZ 좌표: 99개
        # ------------------------------

        xyz = frame.reshape(-1)
        xyz_features.append(xyz)

        # ------------------------------
        # 2) 관절 각도: 4개
        # ------------------------------

        left_elbow_angle = calculate_angle(
            frame[LEFT_SHOULDER],
            frame[LEFT_ELBOW],
            frame[LEFT_WRIST]
        )

        right_elbow_angle = calculate_angle(
            frame[RIGHT_SHOULDER],
            frame[RIGHT_ELBOW],
            frame[RIGHT_WRIST]
        )

        left_shoulder_angle = calculate_angle(
            frame[LEFT_ELBOW],
            frame[LEFT_SHOULDER],
            frame[LEFT_HIP]
        )

        right_shoulder_angle = calculate_angle(
            frame[RIGHT_ELBOW],
            frame[RIGHT_SHOULDER],
            frame[RIGHT_HIP]
        )

        angles = [
            left_elbow_angle,
            right_elbow_angle,
            left_shoulder_angle,
            right_shoulder_angle
        ]

        angle_features.append(angles)

        # ------------------------------
        # 3) 팔꿈치 상대 좌표: 6개
        # ------------------------------

        left_elbow_relative = (
            frame[LEFT_ELBOW] - frame[LEFT_SHOULDER]
        )

        right_elbow_relative = (
            frame[RIGHT_ELBOW] - frame[RIGHT_SHOULDER]
        )

        elbow_relative = np.concatenate([
            left_elbow_relative,
            right_elbow_relative
        ])

        elbow_relative_features.append(elbow_relative)

        # ------------------------------
        # 4) 손목 상대 좌표: 6개
        # ------------------------------

        left_wrist_relative = (
            frame[LEFT_WRIST] - frame[LEFT_SHOULDER]
        )

        right_wrist_relative = (
            frame[RIGHT_WRIST] - frame[RIGHT_SHOULDER]
        )

        wrist_relative = np.concatenate([
            left_wrist_relative,
            right_wrist_relative
        ])

        wrist_relative_features.append(wrist_relative)

    xyz_features = np.asarray(
        xyz_features,
        dtype=np.float32
    )

    angle_features = np.asarray(
        angle_features,
        dtype=np.float32
    )

    elbow_relative_features = np.asarray(
        elbow_relative_features,
        dtype=np.float32
    )

    wrist_relative_features = np.asarray(
        wrist_relative_features,
        dtype=np.float32
    )

    # ------------------------------
    # 5) XYZ 좌표 변화량: 99개
    # ------------------------------

    coordinate_changes = np.zeros_like(xyz_features)

    coordinate_changes[1:] = (
        xyz_features[1:] - xyz_features[:-1]
    )

    # ------------------------------
    # 6) 모든 특징 결합: 214개
    # ------------------------------

    combined_features = np.concatenate(
        [
            xyz_features,
            angle_features,
            coordinate_changes,
            elbow_relative_features,
            wrist_relative_features
        ],
        axis=1
    )

    if combined_features.shape[1] != FEATURES_PER_FRAME:
        raise ValueError(
            f"Expected {FEATURES_PER_FRAME} features, "
            f"got {combined_features.shape[1]}"
        )

    return combined_features.astype(np.float32)


# ==========================================
# 5. 시퀀스 생성
# ==========================================

def create_sequences(features):

    sequences = []

    for start in range(
        0,
        len(features) - SEQ_LENGTH + 1,
        STRIDE
    ):

        end = start + SEQ_LENGTH

        sequence = features[start:end]

        sequences.append(sequence)

    return sequences


# ==========================================
# 6. 고정 분할 정보 불러오기
# ==========================================

def load_fixed_split():

    if not FIXED_SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Fixed split file not found: {FIXED_SPLIT_PATH}"
        )

    with open(
        FIXED_SPLIT_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        split_data = json.load(f)

    return split_data


def get_split_files(split_data, class_name):

    if class_name not in split_data:
        raise KeyError(
            f"Class not found in fixed_split.json: {class_name}"
        )

    class_split = split_data[class_name]

    train_files = class_split.get("train")
    val_files = class_split.get(
        "val",
        class_split.get("validation")
    )

    if train_files is None or val_files is None:
        raise ValueError(
            f"Invalid split format for {class_name}"
        )

    return train_files, val_files


# ==========================================
# 7. 영상 처리 함수
# ==========================================

def process_video(npz_path, split, label, X_train, y_train, X_val, y_val):

    landmarks = load_keypoints(npz_path)

    features = extract_features(landmarks)

    sequences = create_sequences(features)

    if not sequences:
        print(
            f"Skipped (too short): {npz_path.name}"
        )
        return

    if split == "train":

        X_train.extend(sequences)
        y_train.extend([label] * len(sequences))

    else:

        X_val.extend(sequences)
        y_val.extend([label] * len(sequences))

    print(
        f"  {split}: {npz_path.name} "
        f"-> {len(sequences)} sequences"
    )


# ==========================================
# 8. 데이터셋 생성
# ==========================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    split_data = load_fixed_split()

    class_dirs = sorted([
        path for path in INPUT_DIR.iterdir()
        if path.is_dir()
    ])

    if not class_dirs:
        raise RuntimeError(
            f"클래스 폴더를 찾을 수 없습니다: {INPUT_DIR}"
        )

    label_map = {
        class_dir.name: idx
        for idx, class_dir in enumerate(class_dirs)
    }

    print("=" * 60)
    print("DATASET V2 CREATION - FIXED SPLIT")
    print("=" * 60)

    print("Label mapping:", label_map)

    X_train = []
    y_train = []

    X_val = []
    y_val = []

    total_videos = 0

    for class_dir in class_dirs:

        class_name = class_dir.name
        label = label_map[class_name]

        npz_files = {
            path.name: path
            for path in class_dir.glob("*.npz")
        }

        train_files, val_files = get_split_files(
            split_data,
            class_name
        )

        selected_files = list(train_files) + list(val_files)

        missing_files = [
            name for name in selected_files
            if name not in npz_files
        ]

        if missing_files:
            raise FileNotFoundError(
                f"{class_name}: missing files {missing_files}"
            )

        if set(train_files) & set(val_files):
            raise ValueError(
                f"Train/Validation overlap: {class_name}"
            )

        print(f"\n[{class_name}]")
        print("Train videos:", train_files)
        print("Validation videos:", val_files)

        # ------------------------------
        # 학습 영상 처리
        # ------------------------------

        for filename in train_files:

            process_video(
                npz_files[filename],
                "train",
                label,
                X_train,
                y_train,
                X_val,
                y_val
            )

        # ------------------------------
        # 검증 영상 처리
        # ------------------------------

        for filename in val_files:

            process_video(
                npz_files[filename],
                "val",
                label,
                X_train,
                y_train,
                X_val,
                y_val
            )

        total_videos += len(selected_files)

    # ======================================
    # 9. NumPy 배열 변환 및 저장
    # ======================================

    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)

    X_val = np.asarray(X_val, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.int64)

    if len(X_train) == 0 or len(X_val) == 0:
        raise RuntimeError(
            "학습 또는 검증 시퀀스가 생성되지 않았습니다."
        )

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
            label_map,
            f,
            ensure_ascii=False,
            indent=4
        )

    # ======================================
    # 10. 결과 출력
    # ======================================

    print("\n" + "=" * 60)
    print("DATASET V2 CREATION COMPLETED")
    print("=" * 60)

    print("Total videos:", total_videos)

    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)

    print("X_val shape:", X_val.shape)
    print("y_val shape:", y_val.shape)

    print("Features per frame:", FEATURES_PER_FRAME)

    print(
        "Total input features:",
        SEQ_LENGTH * FEATURES_PER_FRAME
    )

    print("\nLabel mapping:", label_map)

    print("\nSplit source:", FIXED_SPLIT_PATH)
    print("Saved to:", OUTPUT_DIR)

    print("=" * 60)


if __name__ == "__main__":
    main()
