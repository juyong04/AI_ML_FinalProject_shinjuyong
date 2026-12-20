
print("1. DEMO FILE START", flush=True)

from pathlib import Path
import tkinter as tk
from tkinter import filedialog
import traceback

import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp

from utils.viser_test import PoseViser


# ==================================================
# 1. 프로젝트 경로 및 기본 설정
# ==================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = (
    ROOT_DIR
    / "checkpoints"
    / "best_mlp_v4_body_local.pth"
)

CLASS_NAMES = [
    "Arnold Press",
    "Front Raise",
    "Lateral Raise",
    "Seated Shoulder Press",
]

# 테스트 영상 파일명으로 실제 운동 정답을 지정
GROUND_TRUTH_BY_FILENAME = {
    "arnold_press_test1": "Arnold Press",
    "front_raise_test1": "Front Raise",
    "lateral_raise_test1": "Lateral Raise",
    "seated_shoulder_press_test1": "Seated Shoulder Press",
}

SEQUENCE_LENGTH = 30
EPS = 1e-8

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==================================================
# 2. MLP 모델
# ==================================================

class ActionMLP(nn.Module):

    def __init__(self, input_size=960, num_classes=4):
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


def load_model():

    print("모델 불러오는 중...", flush=True)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"체크포인트 파일이 없습니다:\n{CHECKPOINT_PATH}"
        )

    model = ActionMLP().to(DEVICE)

    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(state_dict)
    model.eval()

    print("모델 로드 완료", flush=True)
    print(f"모델 경로: {CHECKPOINT_PATH}")
    print(f"사용 장치: {DEVICE}")

    return model


# ==================================================
# 3. 동영상 파일 선택
# ==================================================

def select_video():

    print("동영상 선택 창 실행...", flush=True)

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    video_path = filedialog.askopenfilename(
        title="운동 동영상 선택",
        filetypes=[
            ("Video files", "*.mp4 *.avi *.mov *.mkv"),
            ("All files", "*.*")
        ]
    )

    root.destroy()

    if not video_path:
        return None

    return video_path


# ==================================================
# 4. Body-local 특징 추출
# ==================================================

def unit(vector):

    norm = np.linalg.norm(vector)

    if norm < EPS:
        return None

    return vector / norm


def calculate_angle(a, b, c):

    ba = a - b
    bc = c - b

    n1 = np.linalg.norm(ba)
    n2 = np.linalg.norm(bc)

    if n1 < EPS or n2 < EPS:
        return 0.0

    cosine = np.dot(ba, bc) / (n1 * n2)

    angle = np.degrees(
        np.arccos(np.clip(cosine, -1.0, 1.0))
    )

    return float(angle)


def extract_body_local_features(motions):

    shoulder_mids = (
        motions[:, 11] + motions[:, 12]
    ) / 2.0

    hip_mids = (
        motions[:, 23] + motions[:, 24]
    ) / 2.0

    torso_lengths = np.linalg.norm(
        hip_mids - shoulder_mids,
        axis=1
    )

    valid_lengths = torso_lengths[
        torso_lengths > EPS
    ]

    if len(valid_lengths) == 0:
        raise ValueError("유효한 몸통 길이를 찾을 수 없습니다.")

    torso_scale = float(np.median(valid_lengths))

    base_features = []
    valid_indices = []

    for frame_idx, frame in enumerate(motions):

        left_shoulder = frame[11]
        right_shoulder = frame[12]

        shoulder_mid = (
            left_shoulder + right_shoulder
        ) / 2.0

        hip_mid = (
            frame[23] + frame[24]
        ) / 2.0

        # Local X
        axis_x = unit(
            right_shoulder - left_shoulder
        )

        if axis_x is None:
            continue

        # Local Y
        torso_vec = hip_mid - shoulder_mid

        y_orthogonal = (
            torso_vec
            - np.dot(torso_vec, axis_x) * axis_x
        )

        axis_y = unit(y_orthogonal)

        if axis_y is None:
            continue

        # Local Z
        axis_z = unit(
            np.cross(axis_x, axis_y)
        )

        if axis_z is None:
            continue

        # Y축 재직교화
        axis_y = unit(
            np.cross(axis_z, axis_x)
        )

        basis = np.stack(
            [axis_x, axis_y, axis_z],
            axis=0
        )

        # 4개 관절 각도
        angles = np.array([
            calculate_angle(
                frame[11], frame[13], frame[15]
            ),
            calculate_angle(
                frame[12], frame[14], frame[16]
            ),
            calculate_angle(
                frame[13], frame[11], frame[23]
            ),
            calculate_angle(
                frame[14], frame[12], frame[24]
            )
        ], dtype=np.float32) / 180.0

        # 팔꿈치와 손목의 상대 좌표
        relative_points = [
            (frame[13] - shoulder_mid) / torso_scale,
            (frame[14] - shoulder_mid) / torso_scale,
            (frame[15] - shoulder_mid) / torso_scale,
            (frame[16] - shoulder_mid) / torso_scale
        ]

        local_coords = []

        for point in relative_points:
            local_coords.extend(
                (basis @ point).tolist()
            )

        base = np.concatenate([
            angles,
            np.asarray(local_coords, dtype=np.float32)
        ])

        base_features.append(base)
        valid_indices.append(frame_idx)

    if len(base_features) == 0:
        raise ValueError("특징을 추출할 수 없습니다.")

    base_features = np.asarray(
        base_features,
        dtype=np.float32
    )

    # 프레임 간 변화량
    delta = np.zeros_like(base_features)

    if len(base_features) > 1:
        delta[1:] = (
            base_features[1:] - base_features[:-1]
        )

    features = np.concatenate(
        [base_features, delta],
        axis=1
    ).astype(np.float32)

    return features, valid_indices


# ==================================================
# 5. 동영상 랜드마크 추출
# ==================================================

def extract_video_landmarks(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("동영상을 열 수 없습니다.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30.0

    frames = []
    motions = []

    mp_pose = mp.solutions.pose

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        print("동영상 랜드마크 추출 중...", flush=True)

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            result = pose.process(rgb)

            frames.append(frame)

            if result.pose_world_landmarks:

                landmarks = result.pose_world_landmarks.landmark

                points = np.array([
                    [lm.x, lm.y, lm.z]
                    for lm in landmarks
                ], dtype=np.float32)

                motions.append(points)

            else:
                motions.append(None)

    cap.release()

    if len(frames) == 0:
        raise ValueError("동영상에 프레임이 없습니다.")

    valid_motions = []
    valid_frame_indices = []

    for idx, motion in enumerate(motions):

        if motion is not None:
            valid_motions.append(motion)
            valid_frame_indices.append(idx)

    if len(valid_motions) < SEQUENCE_LENGTH:
        raise ValueError(
            "유효한 포즈 프레임이 30개보다 적습니다."
        )

    print(
        f"포즈 검출 프레임: {len(valid_motions)}개",
        flush=True
    )

    return (
        frames,
        np.asarray(valid_motions, dtype=np.float32),
        valid_frame_indices,
        fps
    )


# ==================================================
# 6. 운동 동작 예측
# ==================================================

def predict_action(model, feature_window):

    input_data = torch.tensor(
        feature_window,
        dtype=torch.float32
    ).unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        logits = model(input_data)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    confidence, predicted = torch.max(
        probabilities,
        dim=1
    )

    return (
        CLASS_NAMES[predicted.item()],
        confidence.item()
    )


# ==================================================
# 7. 영상에 예측 결과 표시
# ==================================================

def draw_prediction(frame, label, confidence):

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (0, 0),
        (frame.shape[1], 100),
        (20, 20, 20),
        -1
    )

    frame = cv2.addWeighted(
        overlay,
        0.75,
        frame,
        0.25,
        0
    )

    cv2.putText(
        frame,
        "AI EXERCISE CLASSIFICATION",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    if label is None:
        text = "Analyzing..."
        confidence_text = ""
    else:
        text = f"Prediction: {label}"
        confidence_text = (
            f"Confidence: {confidence * 100:.1f}%"
        )

    cv2.putText(
        frame,
        text,
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 120),
        2
    )

    cv2.putText(
        frame,
        confidence_text,
        (frame.shape[1] - 270, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    return frame


def draw_prediction(frame, label, confidence, actual_label=None):

    overlay = frame.copy()

    if label is None or actual_label is None:
        is_correct = None
        status_color = (255, 255, 255)  # 판정 전 또는 정답 미등록
    elif label == actual_label:
        is_correct = True
        status_color = (0, 255, 0)      # 초록색: 정답
    else:
        is_correct = False
        status_color = (0, 0, 255)      # 빨간색: 오분류

    cv2.rectangle(
        overlay, (0, 0), (frame.shape[1], 135), (20, 20, 20), -1
    )
    frame = cv2.addWeighted(overlay, 0.75, frame, 0.25, 0)

    cv2.putText(
        frame, "AI EXERCISE CLASSIFICATION", (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
    )

    if label is None:
        prediction_text = "Prediction: Analyzing..."
        confidence_text = ""
        status_text = ""
    else:
        prediction_text = f"Prediction: {label}"
        confidence_text = f"Confidence: {confidence * 100:.1f}%"
        if is_correct is True:
            status_text = "CORRECT"
        elif is_correct is False:
            status_text = "INCORRECT"
        else:
            status_text = "Actual label unavailable"

    cv2.putText(
        frame, prediction_text, (20, 72),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2
    )
    cv2.putText(
        frame, confidence_text, (20, 108),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
    )

    if actual_label is not None:
        cv2.putText(
            frame, f"Actual: {actual_label}",
            (frame.shape[1] - 390, 108),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
        )

    if status_text:
        cv2.putText(
            frame, status_text, (frame.shape[1] - 220, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, status_color, 2
        )

    return frame


# 8. 메인 실행
# ==================================================

def main():

    print("2. MAIN FUNCTION START", flush=True)

    print("=" * 50)
    print("AI EXERCISE CLASSIFICATION DEMO")
    print("=" * 50)

    # 모델은 프로그램 실행 시 한 번만 로드
    model = load_model()

    # Viser도 한 번만 실행하여 여러 영상을 연속 재생
    print("Viser 실행 중...", flush=True)
    viser_view = PoseViser(fps=30.0)

    print(
        "3D 스켈레톤 주소: http://localhost:4242",
        flush=True
    )
    print(
        "영상이 끝나면 다음 영상 선택 창이 자동으로 열립니다.",
        flush=True
    )
    print("Q 또는 ESC를 누르면 전체 시연을 종료합니다.", flush=True)

    video_number = 0

    while True:

        # 다음 영상 선택
        video_path = select_video()

        if video_path is None:
            print("영상 선택이 취소되어 시연을 종료합니다.", flush=True)
            break

        video_number += 1
        print("=" * 50, flush=True)
        print(f"{video_number}번째 영상: {video_path}", flush=True)

        # 파일명에 등록된 실제 운동 종류를 정답으로 사용
        video_key = Path(video_path).stem.lower()
        actual_label = GROUND_TRUTH_BY_FILENAME.get(video_key)

        if actual_label is None:
            print(
                "주의: 정답 라벨이 등록되지 않은 영상입니다. "
                "정오분류 대신 예측 결과만 표시합니다.",
                flush=True
            )
        else:
            print(f"실제 정답: {actual_label}", flush=True)

        try:
            # 랜드마크 추출
            print("1. 랜드마크 추출 시작", flush=True)

            (
                frames,
                motions,
                valid_frame_indices,
                fps
            ) = extract_video_landmarks(video_path)

            print("2. 랜드마크 추출 완료", flush=True)
            print(f"전체 프레임 수: {len(frames)}")
            print(f"유효 랜드마크 수: {len(motions)}")
            print(f"FPS: {fps}")

            # 특징 추출
            (
                features,
                local_valid_indices
            ) = extract_body_local_features(motions)

            print(f"특징 데이터 크기: {features.shape}")

            # 원본 영상 프레임과 특징 인덱스 연결
            original_indices = [
                valid_frame_indices[i]
                for i in local_valid_indices
            ]

            frame_to_feature = {
                frame_idx: feature_idx
                for feature_idx, frame_idx in enumerate(original_indices)
            }

            # 예측 결과는 영상마다 초기화
            prediction_label = None
            prediction_confidence = 0.0

            # 랜드마크 인덱스 탐색을 빠르게 하기 위한 매핑
            frame_to_motion = {
                frame_idx: motion_idx
                for motion_idx, frame_idx in enumerate(valid_frame_indices)
            }

            print("동영상 시연 시작 (Q 또는 ESC로 전체 종료)", flush=True)

            last_display_frame = None
            stop_demo = False

            # 영상 재생
            for frame_idx, frame in enumerate(frames):

                if frame_idx in frame_to_feature:

                    feature_idx = frame_to_feature[frame_idx]
                    motion_idx = frame_to_motion[frame_idx]

                    # 3D 스켈레톤 업데이트
                    viser_view._update_frame(motions[motion_idx])

                    # 30프레임 확보 후 예측
                    if feature_idx >= SEQUENCE_LENGTH - 1:

                        start_idx = feature_idx - SEQUENCE_LENGTH + 1
                        end_idx = feature_idx + 1
                        feature_window = features[start_idx:end_idx]

                        (
                            prediction_label,
                            prediction_confidence
                        ) = predict_action(
                            model,
                            feature_window
                        )

                # 예측 결과 표시
                display_frame = draw_prediction(
                    frame.copy(),
                    prediction_label,
                    prediction_confidence,
                    actual_label
                )

                cv2.imshow(
                    "AI Exercise Classification Demo",
                    display_frame
                )

                last_display_frame = display_frame

                delay = max(1, int(1000 / fps))
                key = cv2.waitKey(delay) & 0xFF

                if key == ord("q") or key == 27:
                    stop_demo = True
                    break

            if stop_demo:
                print("사용자 입력으로 시연을 종료합니다.", flush=True)
                break

            # 영상이 끝나도 창을 즉시 닫지 않고 마지막 결과를 잠시 보여줌
            if last_display_frame is not None:
                end_screen = last_display_frame.copy()
                cv2.putText(
                    end_screen,
                    "Video finished - Select the next video",
                    (20, end_screen.shape[0] - 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2
                )
                cv2.imshow(
                    "AI Exercise Classification Demo",
                    end_screen
                )
                cv2.waitKey(1500)

            print(
                "영상 재생 완료. 다음 운동 영상을 선택하세요.",
                flush=True
            )

        except Exception as e:
            print("영상 처리 중 오류 발생!", flush=True)
            print(type(e).__name__, str(e), flush=True)
            traceback.print_exc()
            print("다른 영상을 선택해 계속 진행할 수 있습니다.", flush=True)

        # 다음 반복에서 파일 선택 창이 다시 열림

    cv2.destroyAllWindows()
    print("시연 종료", flush=True)


# ==================================================
# 9. 프로그램 시작
# ==================================================

if __name__ == "__main__":
    print("3. CALLING MAIN", flush=True)
    main()
