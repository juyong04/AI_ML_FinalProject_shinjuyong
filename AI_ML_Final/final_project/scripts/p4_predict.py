
from pathlib import Path
import sys
import json
import csv
import argparse

import numpy as np
import pandas as pd
import torch

# =========================================================
# 1. 프로젝트 경로 설정
# =========================================================

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from importlib import import_module

# 학습에 사용한 동일한 MLP 모델 불러오기
ActionMLP = import_module("p3_train_mlp").ActionMLP

MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"

# [수정 1] 테스트 키포인트 폴더 지정
TEST_KEYPOINT_DIR = ROOT / "data" / "test_keypoints1"

# 결과 저장 폴더
OUTPUT_DIR = ROOT / "data" / "output"

# 학습 때 사용한 시퀀스 설정 유지
SEQ_LENGTH = 30
STRIDE = 15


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

            # [수정 2] 프레임마다 랜드마크 33개인지 검사
            if pts.shape != (33, 3):
                raise ValueError(
                    f"Invalid landmark shape in {path.name}, "
                    f"frame {frame}: {pts.shape}"
                )

            pts_seq.append(pts)

        motion = np.asarray(pts_seq, dtype=np.float32)

        if not np.isfinite(motion).all():
            raise ValueError(
                f"Non-finite values found in {path.name}"
            )

        return motion

    else:
        raise ValueError(
            f"Unsupported file format: {path.suffix}"
        )


# =========================================================
# 3. 시퀀스 생성
# =========================================================

def create_sequences(motion):

    """Convert (T, 33, 3) to (N, 30, 99)."""

    sequences = []

    for start in range(
        0,
        len(motion) - SEQ_LENGTH + 1,
        STRIDE
    ):

        clip = motion[start:start + SEQ_LENGTH]

        sequences.append(
            clip.reshape(SEQ_LENGTH, 99)
        )

    if not sequences:
        raise ValueError(
            "Video is shorter than 30 detected frames."
        )

    return np.asarray(sequences, dtype=np.float32)


# =========================================================
# 4. Unity CSV 저장
# =========================================================

def export_unity_csv(motion, output_path):

    rows = []

    T, n_bones, _ = motion.shape

    for t in range(T):

        for b in range(n_bones):

            x, y, z = motion[t, b]

            rows.append([
                t,
                b,
                x,
                y,
                z,
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(output_path, index=False)

    print(f"Unity CSV saved: {output_path}")


# =========================================================
# 5. [수정 3] 모델 불러오기
# =========================================================

def load_model(device):

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not LABEL_PATH.exists():
        raise FileNotFoundError(
            f"Labels not found: {LABEL_PATH}"
        )

    with open(
        LABEL_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        labels = json.load(f)

    id_to_label = {
        int(v): k
        for k, v in labels.items()
    }

    model = ActionMLP(
        num_classes=len(labels)
    ).to(device)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    return model, labels, id_to_label


# =========================================================
# 6. [수정 4] 테스트 영상 하나 예측
# =========================================================

def predict_video(
    keypoint_path,
    model,
    id_to_label,
    device,
    visualize=False
):

    # 키포인트 불러오기
    motion = load_raw_keypoints(keypoint_path)

    # 30프레임 시퀀스 생성
    sequences = create_sequences(motion)

    X = torch.from_numpy(sequences).to(device)

    # 모델 예측
    with torch.no_grad():

        logits = model(X)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    # 시퀀스별 확률 평균
    avg_probabilities = probabilities.mean(dim=0)

    predicted_id = avg_probabilities.argmax().item()

    predicted_label = id_to_label[predicted_id]

    confidence = avg_probabilities[predicted_id].item()

    # 결과 출력
    print("\n" + "=" * 55)
    print(f"Input: {keypoint_path.name}")
    print(f"Frames: {len(motion)}")
    print(f"Sequences: {len(sequences)}")

    print("\nPrediction probabilities:")

    for i, probability in enumerate(avg_probabilities):

        print(
            f"  {id_to_label[i]}: {probability.item():.4f}"
        )

    print(f"\nPredicted action: {predicted_label}")
    print(f"Confidence: {confidence:.4f}")

    # Unity CSV 저장
    output_path = (
        OUTPUT_DIR /
        f"{keypoint_path.stem}_{predicted_label}.csv"
    )

    export_unity_csv(
        motion,
        output_path
    )

    # 선택적으로 PoseViser 실행
    if visualize:

        from utils.viser_test import PoseViser

        vis = PoseViser(fps=30)

        vis.server.gui.add_text(
            "Predicted Action",
            initial_value=predicted_label,
            disabled=True
        )

        vis.server.gui.add_number(
            "Confidence",
            initial_value=float(confidence),
            disabled=True
        )

        vis.play_sequence(motion)

    return {
        "video": keypoint_path.name,
        "actual": keypoint_path.parent.name,
        "predicted": predicted_label,
        "confidence": confidence,
        "correct": (
            keypoint_path.parent.name == predicted_label
        )
    }


# =========================================================
# 7. [수정 5] 테스트 영상 4개 전체 예측
# =========================================================

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # 모델 불러오기
    model, labels, id_to_label = load_model(device)

    print("\nLoaded labels:", labels)

    if not TEST_KEYPOINT_DIR.exists():
        raise FileNotFoundError(
            f"Test folder not found: {TEST_KEYPOINT_DIR}"
        )

    results = []

    # 테스트 키포인트 폴더 순회
    for class_dir in sorted(TEST_KEYPOINT_DIR.iterdir()):

        if not class_dir.is_dir():
            continue

        keypoint_paths = sorted(
            class_dir.glob("*.npz")
        )

        for keypoint_path in keypoint_paths:

            try:

                result = predict_video(
                    keypoint_path,
                    model,
                    id_to_label,
                    device,
                    visualize=args.visualize
                )

                results.append(result)

            except Exception as e:

                print(
                    f"\n[ERROR] {keypoint_path.name}: {e}"
                )

    # =====================================================
    # 8. [수정 6] 전체 테스트 결과 요약
    # =====================================================

    print("\n" + "=" * 65)
    print("FINAL TEST RESULTS")
    print("=" * 65)

    correct_count = 0

    for result in results:

        status = (
            "CORRECT"
            if result["correct"]
            else "INCORRECT"
        )

        print(
            f'{result["video"]} | '
            f'Actual: {result["actual"]} | '
            f'Predicted: {result["predicted"]} | '
            f'Confidence: {result["confidence"]:.4f} | '
            f'{status}'
        )

        if result["correct"]:
            correct_count += 1

    if results:

        accuracy = correct_count / len(results)

        print("\nTotal videos:", len(results))
        print("Correct:", correct_count)
        print("Incorrect:", len(results) - correct_count)
        print(f"Test accuracy: {accuracy:.4f}")

        # 테스트 결과 CSV 저장
        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        result_path = (
            OUTPUT_DIR / "test_prediction_results.csv"
        )

        with open(
            result_path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "video",
                    "actual",
                    "predicted",
                    "confidence",
                    "correct"
                ]
            )

            writer.writeheader()
            writer.writerows(results)

        print(
            f"\nPrediction results saved: {result_path}"
        )

    else:

        print("No test results were generated.")


# =========================================================
# 9. 실행
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Visualize pose prediction using PoseViser"
    )

    args = parser.parse_args()

    main()
