from pathlib import Path
import json
import numpy as np

# ==========================================
# 1. 기본 설정
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_DIR / "data" / "raw_keypoints"
OUTPUT_DIR = PROJECT_DIR / "data" / "dataset_v3"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "arnold_press",
    "front_raise",
    "lateral_raise",
    "seated_shoulder_press"
]

LABEL_MAPPING = {
    class_name: idx
    for idx, class_name in enumerate(CLASSES)
}

SEQUENCE_LENGTH = 30
STRIDE = 15

TRAIN_PREFIXES = ("1_", "2_", "3_", "5_")
VAL_PREFIX = "4_"

FEATURE_SIZE = 32


# ==========================================
# 2. 키포인트 데이터 불러오기
# ==========================================

def load_keypoints(file_path):

    if file_path.suffix == ".npz":

        data = np.load(file_path)

        if "keypoints" in data.files:
            arr = data["keypoints"]
        else:
            arr = data[data.files[0]]

        frame_ids = np.unique(
            arr[:, 0].astype(int)
        )

        frames = []

        for frame_id in frame_ids:

            frame_data = arr[
                arr[:, 0].astype(int) == frame_id
            ]

            frame_data = frame_data[
                np.argsort(frame_data[:, 1])
            ]

            xyz = frame_data[:, 2:5]

            if xyz.shape == (33, 3):
                frames.append(xyz)

        return np.asarray(frames, dtype=np.float32)

    elif file_path.suffix == ".npy":

        arr = np.load(file_path)

        if arr.ndim == 3 and arr.shape[1:] == (33, 3):
            return arr.astype(np.float32)

        raise ValueError(
            f"NPY 데이터 형식 오류: {file_path}, shape={arr.shape}"
        )

    raise ValueError(f"지원하지 않는 파일: {file_path}")


# ==========================================
# 3. 운동 종류 및 데이터 분할 확인
# ==========================================

def get_class_name(file_path):

    path_text = str(file_path).lower()

    for class_name in CLASSES:

        if class_name in path_text:
            return class_name

    return None


def get_split(file_path):

    filename = file_path.name

    if filename.startswith(TRAIN_PREFIXES):
        return "train"

    elif filename.startswith(VAL_PREFIX):
        return "validation"

    return None


def collect_files():

    files = []

    source_files = list(RAW_DIR.rglob("*.npz"))
    source_files += list(RAW_DIR.rglob("*.npy"))

    for file_path in source_files:

        class_name = get_class_name(file_path)

        if class_name is None:
            continue

        split = get_split(file_path)

        if split is None:
            continue

        files.append(
            (file_path, class_name, split)
        )

    return files


# ==========================================
# 4. 관절 각도 계산
# ==========================================

def calculate_angle(a, b, c):

    ba = a - b
    bc = c - b

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    if norm_ba < 1e-8 or norm_bc < 1e-8:
        return 0.0

    cosine = np.dot(ba, bc) / (
        norm_ba * norm_bc
    )

    cosine = np.clip(cosine, -1.0, 1.0)

    angle = np.degrees(
        np.arccos(cosine)
    )

    return angle


# ==========================================
# 5. V3 특성 추출
# ==========================================

def extract_features(motion):

    num_frames = len(motion)

    angles = []
    relative_coords = []

    # --------------------------------------
    # 영상 전체의 몸통 길이 계산
    # --------------------------------------

    torso_lengths = []

    for frame in motion:

        shoulder_center = (
            frame[11] + frame[12]
        ) / 2

        hip_center = (
            frame[23] + frame[24]
        ) / 2

        torso_length = np.linalg.norm(
            shoulder_center - hip_center
        )

        if torso_length > 1e-6:
            torso_lengths.append(torso_length)

    if len(torso_lengths) == 0:
        raise ValueError("몸통 길이를 계산할 수 없습니다.")

    # 한 영상에서 일정한 정규화 기준 사용
    scale = np.median(torso_lengths)

    if scale < 1e-6:
        raise ValueError("정규화 기준이 너무 작습니다.")

    # --------------------------------------
    # 프레임별 각도 및 상대 좌표 계산
    # --------------------------------------

    for frame in motion:

        # 관절 각도 4개
        left_elbow = calculate_angle(
            frame[11], frame[13], frame[15]
        )

        right_elbow = calculate_angle(
            frame[12], frame[14], frame[16]
        )

        left_shoulder = calculate_angle(
            frame[13], frame[11], frame[23]
        )

        right_shoulder = calculate_angle(
            frame[14], frame[12], frame[24]
        )

        frame_angles = np.array([
            left_elbow,
            right_elbow,
            left_shoulder,
            right_shoulder
        ], dtype=np.float32)

        # 각도 범위 0~1로 변환
        frame_angles = frame_angles / 180.0

        angles.append(frame_angles)

        # ----------------------------------
        # 어깨 기준 상대 좌표
        # ----------------------------------

        left_elbow_relative = (
            frame[13] - frame[11]
        ) / scale

        right_elbow_relative = (
            frame[14] - frame[12]
        ) / scale

        left_wrist_relative = (
            frame[15] - frame[11]
        ) / scale

        right_wrist_relative = (
            frame[16] - frame[12]
        ) / scale

        frame_relative = np.concatenate([
            left_elbow_relative,
            right_elbow_relative,
            left_wrist_relative,
            right_wrist_relative
        ])

        relative_coords.append(
            frame_relative.astype(np.float32)
        )

    angles = np.asarray(
        angles,
        dtype=np.float32
    )

    relative_coords = np.asarray(
        relative_coords,
        dtype=np.float32
    )

    # --------------------------------------
    # 각도 변화량 4개
    # --------------------------------------

    angle_changes = np.zeros_like(angles)

    angle_changes[1:] = (
        angles[1:] - angles[:-1]
    )

    # --------------------------------------
    # 상대 좌표 변화량 12개
    # --------------------------------------

    relative_changes = np.zeros_like(
        relative_coords
    )

    relative_changes[1:] = (
        relative_coords[1:] -
        relative_coords[:-1]
    )

    # --------------------------------------
    # 최종 32개 특성 결합
    # --------------------------------------

    features = np.concatenate([
        angles,             # 4
        angle_changes,      # 4
        relative_coords,    # 12
        relative_changes    # 12
    ], axis=1)

    if features.shape[1] != FEATURE_SIZE:
        raise ValueError(
            f"특성 차원 오류: {features.shape}"
        )

    return features


# ==========================================
# 6. 시퀀스 생성
# ==========================================

def create_sequences(features, label):

    X = []
    y = []

    for start in range(
        0,
        len(features) - SEQUENCE_LENGTH + 1,
        STRIDE
    ):

        end = start + SEQUENCE_LENGTH

        sequence = features[start:end]

        X.append(sequence)
        y.append(label)

    return X, y


# ==========================================
# 7. 데이터셋 생성
# ==========================================

def build_dataset(files):

    X_train = []
    y_train = []

    X_val = []
    y_val = []

    video_counts = {
        "train": {},
        "validation": {}
    }

    for file_path, class_name, split in files:

        print(
            f"[{split}] {class_name}: {file_path.name}"
        )

        motion = load_keypoints(file_path)

        if len(motion) < SEQUENCE_LENGTH:
            print("  프레임 부족으로 제외")
            continue

        features = extract_features(motion)

        label = LABEL_MAPPING[class_name]

        X, y = create_sequences(
            features,
            label
        )

        if split == "train":

            X_train.extend(X)
            y_train.extend(y)

        else:

            X_val.extend(X)
            y_val.extend(y)

        video_counts[split][file_path.name] = {
            "class": class_name,
            "frames": int(len(motion)),
            "sequences": int(len(X))
        }

        print(
            f"  프레임: {len(motion)}, "
            f"시퀀스: {len(X)}"
        )

    return (
        np.asarray(X_train, dtype=np.float32),
        np.asarray(y_train, dtype=np.int64),
        np.asarray(X_val, dtype=np.float32),
        np.asarray(y_val, dtype=np.int64),
        video_counts
    )


# ==========================================
# 8. 저장
# ==========================================

def save_dataset(
    X_train,
    y_train,
    X_val,
    y_val,
    video_counts
):

    np.save(
        OUTPUT_DIR / "X_train.npy",
        X_train
    )

    np.save(
        OUTPUT_DIR / "y_train.npy",
        y_train
    )

    np.save(
        OUTPUT_DIR / "X_val.npy",
        X_val
    )

    np.save(
        OUTPUT_DIR / "y_val.npy",
        y_val
    )

    with open(
        OUTPUT_DIR / "label_mapping.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            LABEL_MAPPING,
            f,
            ensure_ascii=False,
            indent=4
        )

    info = {
        "feature_size": FEATURE_SIZE,
        "sequence_length": SEQUENCE_LENGTH,
        "stride": STRIDE,
        "classes": CLASSES,
        "train_shape": list(X_train.shape),
        "val_shape": list(X_val.shape),
        "video_counts": video_counts
    }

    with open(
        OUTPUT_DIR / "dataset_info.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            info,
            f,
            ensure_ascii=False,
            indent=4
        )


# ==========================================
# 9. 메인 실행
# ==========================================

def main():

    print("=" * 60)
    print("V3 데이터셋 생성 시작")
    print("=" * 60)

    files = collect_files()

    train_count = sum(
        1 for _, _, split in files
        if split == "train"
    )

    val_count = sum(
        1 for _, _, split in files
        if split == "validation"
    )

    print(f"\n학습 영상: {train_count}개")
    print(f"검증 영상: {val_count}개")

    if train_count != 16 or val_count != 4:

        print("\n주의: 예상한 영상 개수와 다릅니다.")
        print("파일명과 데이터 폴더 구조를 확인해 주세요.")
        return

    (
        X_train,
        y_train,
        X_val,
        y_val,
        video_counts
    ) = build_dataset(files)

    if len(X_train) == 0 or len(X_val) == 0:
        print("오류: 데이터셋이 비어 있습니다.")
        return

    save_dataset(
        X_train,
        y_train,
        X_val,
        y_val,
        video_counts
    )

    print("\n" + "=" * 60)
    print("V3 데이터셋 생성 완료")
    print("=" * 60)

    print("\n데이터 크기")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:", X_val.shape)
    print("y_val:", y_val.shape)

    print("\n클래스별 학습 시퀀스")

    for class_name, label in LABEL_MAPPING.items():

        count = np.sum(y_train == label)

        print(f"{class_name}: {count}")

    print("\n저장 위치:", OUTPUT_DIR)


if __name__ == "__main__":
    main()