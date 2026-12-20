from pathlib import Path
import numpy as np
import pandas as pd

# ==========================================
# 1. 경로 및 기본 설정
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

TRAIN_DIR = PROJECT_DIR / "data" / "raw_keypoints"
TEST_DIR = PROJECT_DIR / "data" / "test_keypoints1"

RESULT_DIR = PROJECT_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "arnold_press",
    "front_raise",
    "lateral_raise",
    "seated_shoulder_press"
]

# 고정 분할 기준
TRAIN_PREFIXES = ("1_", "2_", "3_", "5_")
VAL_PREFIX = "4_"


# ==========================================
# 2. 키포인트 파일 불러오기
# ==========================================

def load_keypoints(file_path):
    """
    NPZ 형식:
    [frame_idx, landmark_idx, x, y, z, visibility]

    NPY 형식:
    (frames, 33, 3)
    """

    if file_path.suffix == ".npz":
        data = np.load(file_path)

        # NPZ 안의 배열 불러오기
        if "keypoints" in data.files:
            arr = data["keypoints"]
        else:
            arr = data[data.files[0]]

        frame_ids = np.unique(arr[:, 0].astype(int))

        frames = []

        for frame_id in frame_ids:
            frame_data = arr[arr[:, 0].astype(int) == frame_id]

            # landmark 번호 순서대로 정렬
            frame_data = frame_data[
                np.argsort(frame_data[:, 1])
            ]

            # XYZ 좌표만 사용
            xyz = frame_data[:, 2:5]

            if xyz.shape == (33, 3):
                frames.append(xyz)

        return np.asarray(frames, dtype=np.float32)

    elif file_path.suffix == ".npy":
        arr = np.load(file_path)

        if arr.ndim == 3 and arr.shape[1:] == (33, 3):
            return arr.astype(np.float32)

        raise ValueError(
            f"NPY 데이터 형식이 예상과 다릅니다: "
            f"{file_path}, shape={arr.shape}"
        )

    else:
        raise ValueError(f"지원하지 않는 파일 형식: {file_path}")


# ==========================================
# 3. 파일에서 운동 클래스 찾기
# ==========================================

def get_class_name(file_path):
    path_text = str(file_path).lower()

    for class_name in CLASSES:
        if class_name in path_text:
            return class_name

    return None


# ==========================================
# 4. 학습 데이터 파일 수집
# ==========================================

def collect_train_val_files():
    train_files = []
    val_files = []

    files = list(TRAIN_DIR.rglob("*.npz"))
    files += list(TRAIN_DIR.rglob("*.npy"))

    for file_path in files:
        class_name = get_class_name(file_path)

        if class_name is None:
            print(f"[클래스 확인 불가] {file_path}")
            continue

        filename = file_path.name

        if filename.startswith(TRAIN_PREFIXES):
            train_files.append((file_path, class_name, "train"))

        elif filename.startswith(VAL_PREFIX):
            val_files.append((file_path, class_name, "validation"))

    return train_files, val_files


# ==========================================
# 5. 독립 테스트 데이터 수집
# ==========================================

def collect_test_files():
    test_files = []

    files = list(TEST_DIR.rglob("*.npz"))
    files += list(TEST_DIR.rglob("*.npy"))

    for file_path in files:
        class_name = get_class_name(file_path)

        if class_name is not None:
            test_files.append(
                (file_path, class_name, "test")
            )

    return test_files


# ==========================================
# 6. 학습 데이터 기준 통계 계산
# ==========================================

def calculate_train_statistics(train_files):

    train_data = {}

    for class_name in CLASSES:

        class_frames = []

        for file_path, file_class, split in train_files:

            if file_class != class_name:
                continue

            motion = load_keypoints(file_path)

            if len(motion) > 0:
                class_frames.append(motion)

        if not class_frames:
            print(f"[경고] {class_name} 학습 데이터가 없습니다.")
            continue

        # 모든 학습 영상의 프레임을 합침
        all_frames = np.concatenate(
            class_frames,
            axis=0
        )

        # (전체 프레임, 33개 관절, XYZ)
        train_mean = np.mean(all_frames, axis=0)
        train_std = np.std(all_frames, axis=0)

        # 0으로 나누는 문제 방지
        train_std = np.maximum(train_std, 1e-6)

        train_data[class_name] = {
            "mean": train_mean,
            "std": train_std
        }

    return train_data


# ==========================================
# 7. 영상별 관절 분포 비교
# ==========================================

def analyze_video(
    file_path,
    class_name,
    split,
    train_data
):

    motion = load_keypoints(file_path)

    if len(motion) == 0:
        print(f"[빈 데이터] {file_path}")
        return []

    train_mean = train_data[class_name]["mean"]
    train_std = train_data[class_name]["std"]

    # 영상 내 각 관절의 평균 및 표준편차
    video_mean = np.mean(motion, axis=0)
    video_std = np.std(motion, axis=0)

    # 학습 데이터 평균으로부터 얼마나 떨어져 있는지 계산
    z_score = np.abs(
        (video_mean - train_mean) / train_std
    )

    rows = []

    coordinates = ["x", "y", "z"]

    for landmark_idx in range(33):

        for coord_idx, coord_name in enumerate(coordinates):

            rows.append({
                "class": class_name,
                "split": split,
                "video": file_path.name,
                "landmark_idx": landmark_idx,
                "coordinate": coord_name,

                "train_mean": train_mean[
                    landmark_idx, coord_idx
                ],

                "train_std": train_std[
                    landmark_idx, coord_idx
                ],

                "video_mean": video_mean[
                    landmark_idx, coord_idx
                ],

                "video_std": video_std[
                    landmark_idx, coord_idx
                ],

                "abs_z_score": z_score[
                    landmark_idx, coord_idx
                ]
            })

    return rows


# ==========================================
# 8. 전체 분석 실행
# ==========================================

def main():

    print("=" * 60)
    print("관절별 XYZ 분포 비교 분석")
    print("=" * 60)

    train_files, val_files = collect_train_val_files()
    test_files = collect_test_files()

    print(f"\n학습 영상: {len(train_files)}개")
    print(f"검증 영상: {len(val_files)}개")
    print(f"테스트 영상: {len(test_files)}개")

    if not train_files:
        print("\n오류: 학습 파일을 찾지 못했습니다.")
        print("TRAIN_DIR와 파일명 규칙을 확인해 주세요.")
        return

    # 학습 데이터 통계 계산
    train_data = calculate_train_statistics(train_files)

    # 검증 + 테스트 영상 분석
    all_rows = []

    target_files = val_files + test_files

    for file_path, class_name, split in target_files:

        print(f"\n분석 중: {file_path.name}")

        rows = analyze_video(
            file_path,
            class_name,
            split,
            train_data
        )

        all_rows.extend(rows)

    if not all_rows:
        print("\n분석 결과가 없습니다.")
        return

    df = pd.DataFrame(all_rows)

    # 전체 결과 저장
    output_path = (
        RESULT_DIR / "landmark_distribution_summary.csv"
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print("분석 완료")
    print("=" * 60)

    print(f"\n결과 저장 위치:\n{output_path}")

    # ======================================
    # 테스트 영상별 차이가 큰 관절 출력
    # ======================================

    test_df = df[df["split"] == "test"]

    print("\n[테스트 영상별 차이가 큰 관절 TOP 5]")

    for video_name in test_df["video"].unique():

        video_df = test_df[
            test_df["video"] == video_name
        ]

        # 관절별 XYZ Z-score 평균
        landmark_summary = (
            video_df.groupby("landmark_idx")[
                "abs_z_score"
            ]
            .mean()
            .sort_values(ascending=False)
        )

        print(f"\n영상: {video_name}")

        for landmark_idx, score in landmark_summary.head(5).items():

            print(
                f"Landmark {landmark_idx:02d} "
                f"| 평균 Z-score: {score:.3f}"
            )

    # ======================================
    # 테스트 영상 전체에서 차이가 큰 관절
    # ======================================

    print("\n[클래스별 테스트 관절 차이 TOP 5]")

    for class_name in CLASSES:

        class_df = test_df[
            test_df["class"] == class_name
        ]

        if class_df.empty:
            continue

        landmark_summary = (
            class_df.groupby("landmark_idx")[
                "abs_z_score"
            ]
            .mean()
            .sort_values(ascending=False)
        )

        print(f"\n클래스: {class_name}")

        for landmark_idx, score in landmark_summary.head(5).items():

            print(
                f"Landmark {landmark_idx:02d} "
                f"| 평균 Z-score: {score:.3f}"
            )


if __name__ == "__main__":
    main()