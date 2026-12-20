from pathlib import Path
import json

import pandas as pd
import numpy as np


# =========================================================
# 1. 경로 및 기본 설정
# =========================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset_baseline"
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
                    f"Invalid landmark shape in {path.name}, "
                    f"frame {frame}: {pts.shape}"
                )

            pts_seq.append(pts)

        return np.asarray(pts_seq, dtype=np.float32)

    else:
        raise ValueError(f"Unsupported file format: {path}")


# =========================================================
# 3. 30프레임 단위 시퀀스 생성
# =========================================================

def create_sequences(motion):

    """
    Input:
        motion: (T, 33, 3)

    Output:
        sequences: (N, 30, 99)
    """

    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(
            f"Invalid motion shape: {motion.shape}"
        )

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    sequences = []

    for start in range(
        0,
        len(motion) - SEQ_LENGTH + 1,
        STRIDE
    ):

        clip = motion[start:start + SEQ_LENGTH]

        # 33개 관절 × XYZ = 99개 특성
        sequence = clip.reshape(SEQ_LENGTH, 99)

        sequences.append(sequence)

    return sequences


# =========================================================
# 4. Fixed Split 불러오기
# =========================================================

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

    """
    fixed_split.json에서 클래스별 train / val 파일 목록 추출.

    지원 구조:
    1) {
         "arnold_press": {
             "train": [...],
             "val": [...]
         }
       }

    2) {
         "train": {
             "arnold_press": [...]
         },
         "val": {
             "arnold_press": [...]
         }
       }
    """

    # 구조 1
    if class_name in split_data:

        class_info = split_data[class_name]

        train_files = class_info.get("train", [])
        val_files = class_info.get(
            "val",
            class_info.get("validation", [])
        )

        return train_files, val_files

    # 구조 2
    elif "train" in split_data and "val" in split_data:

        train_files = split_data["train"].get(
            class_name, []
        )

        val_files = split_data["val"].get(
            class_name,
            split_data.get("validation", {}).get(
                class_name, []
            )
        )

        return train_files, val_files

    else:
        raise ValueError(
            f"Cannot find split information for class: {class_name}"
        )


# =========================================================
# 5. Dataset 생성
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
    print("BASELINE DATASET CREATION")
    print("=" * 60)

    print("\nFeature configuration:")
    print("- XYZ coordinates only")
    print("- 33 landmarks × 3 coordinates = 99 features")
    print(f"- Sequence length: {SEQ_LENGTH}")
    print(f"- Stride: {STRIDE}")

    # -----------------------------------------------------
    # 클래스별 데이터 처리
    # -----------------------------------------------------

    for class_dir in class_dirs:

        class_name = class_dir.name
        label = labels[class_name]

        train_files, val_files = get_split_files(
            split_data,
            class_name
        )

        print(f"\nClass: {class_name}")
        print(f"  Label: {label}")
        print(f"  Train videos: {len(train_files)}")
        print(f"  Val videos: {len(val_files)}")

        # 실제 파일 경로 확인
        for split, selected_files in [
            ("train", train_files),
            ("val", val_files)
        ]:

            for filename in selected_files:

                path = class_dir / filename

                if not path.exists():
                    raise FileNotFoundError(
                        f"Missing file: {path}"
                    )

                motion = load_raw_keypoints(path)

                sequences = create_sequences(motion)

                if not sequences:

                    print(
                        f"  Skipped (too short): {filename}"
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

                print(
                    f"  [{split}] {filename}: "
                    f"{len(sequences)} sequences"
                )

    # -----------------------------------------------------
    # NumPy 배열 변환
    # -----------------------------------------------------

    if not X_train or not X_val:

        raise RuntimeError(
            "No valid training or validation sequences."
        )

    X_train = np.asarray(
        X_train,
        dtype=np.float32
    )

    X_val = np.asarray(
        X_val,
        dtype=np.float32
    )

    y_train = np.asarray(
        y_train,
        dtype=np.int64
    )

    y_val = np.asarray(
        y_val,
        dtype=np.int64
    )

    # -----------------------------------------------------
    # 데이터 검증
    # -----------------------------------------------------

    expected_shape = (SEQ_LENGTH, 99)

    if X_train.shape[1:] != expected_shape:
        raise ValueError(
            f"Unexpected train shape: {X_train.shape}"
        )

    if X_val.shape[1:] != expected_shape:
        raise ValueError(
            f"Unexpected validation shape: {X_val.shape}"
        )

    if not np.isfinite(X_train).all():
        raise ValueError("X_train contains NaN or Inf")

    if not np.isfinite(X_val).all():
        raise ValueError("X_val contains NaN or Inf")

    # -----------------------------------------------------
    # 데이터 저장
    # -----------------------------------------------------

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

    # -----------------------------------------------------
    # 최종 결과 출력
    # -----------------------------------------------------

    print("\n" + "=" * 60)
    print("BASELINE DATASET CREATED SUCCESSFULLY")
    print("=" * 60)

    print("\n[Dataset Shape]")

    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print("X_val:  ", X_val.shape)
    print("y_val:  ", y_val.shape)

    print("\n[Class Labels]")

    print(labels)

    print("\n[Class Distribution]")

    for class_name, label in labels.items():

        train_count = int(
            np.sum(y_train == label)
        )

        val_count = int(
            np.sum(y_val == label)
        )

        print(
            f"{class_name:25s} "
            f"Train: {train_count:3d} | "
            f"Val: {val_count:3d}"
        )

    print("\nSaved to:")
    print(OUTPUT_DIR)


# =========================================================
# 6. 실행
# =========================================================

if __name__ == "__main__":

    build_dataset()