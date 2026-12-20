import cv2
import numpy as np
import mediapipe as mp

from pathlib import Path
import traceback
import argparse


# =========================================================
# 1. 경로 설정
# =========================================================

ROOT = Path(__file__).resolve().parent.parent

# 학습 및 검증용 원본 영상 / 키포인트
RAW_VIDEO_DIR = ROOT / "data" / "raw_videos"
RAW_KEYPOINT_DIR = ROOT / "data" / "raw_keypoints"

# 별도 테스트용 원본 영상 / 키포인트
TEST_VIDEO_DIR = ROOT / "data" / "test_videos1"
TEST_KEYPOINT_DIR = ROOT / "data" / "test_keypoints1"


# =========================================================
# 2. MediaPipe 설정
# =========================================================

mp_pose = mp.solutions.pose

POSE_CONFIG = {
    "static_image_mode": False,
    "model_complexity": 2,
    "smooth_landmarks": True,
    "enable_segmentation": False,
    "min_detection_confidence": 0.5,
    "min_tracking_confidence": 0.5,
}


# =========================================================
# 3. 영상 하나에서 World Landmarks 추출
# =========================================================

def extract_keypoints(video_path, output_path, overwrite=False):

    cap = None
    pose = None

    rows = []
    total_frames = 0
    detected_frames = 0

    try:
        if output_path.exists() and not overwrite:
            print(f"[SKIP] Already exists: {output_path}")
            return "skipped"

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError("영상을 열 수 없습니다.")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"\nProcessing: {video_path.name}")
        print(f"Total frames: {total_frames}")

        pose = mp_pose.Pose(**POSE_CONFIG)

        frame_idx = 0

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image)

            # 과제의 3D Keypoints 입력에 맞춰 World Landmarks 사용
            if results.pose_world_landmarks:
                detected_frames += 1

                for landmark_idx, landmark in enumerate(
                    results.pose_world_landmarks.landmark
                ):
                    rows.append([
                        frame_idx,
                        landmark_idx,
                        landmark.x,
                        landmark.y,
                        landmark.z,
                        landmark.visibility
                    ])

            frame_idx += 1

        if len(rows) == 0:
            raise RuntimeError(
                "영상에서 World Landmarks를 한 번도 감지하지 못했습니다."
            )

        data = np.asarray(rows, dtype=np.float32)

        output_path.parent.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            output_path,
            data=data
        )

        print(f"Detected frames: {detected_frames}/{frame_idx}")
        print(f"Saved keypoints: {output_path}")

        return "success"

    except Exception as e:
        print(f"\n[ERROR] {video_path.name}: {e}")
        traceback.print_exc()
        return "failed"

    finally:
        if cap is not None:
            cap.release()

        if pose is not None:
            try:
                pose.close()
            except Exception as e:
                print(f"[WARNING] MediaPipe 종료 중 오류: {e}")


# =========================================================
# 4. 학습 및 검증용 영상 전체 처리
# =========================================================

def main_train(overwrite=False):

    print("=" * 60)
    print("TRAIN / VALIDATION WORLD KEYPOINT EXTRACTION")
    print("=" * 60)

    if not RAW_VIDEO_DIR.exists():
        print(f"[ERROR] 영상 폴더가 없습니다: {RAW_VIDEO_DIR}")
        return

    class_dirs = sorted(
        folder for folder in RAW_VIDEO_DIR.iterdir()
        if folder.is_dir()
    )

    if not class_dirs:
        print("[ERROR] 클래스 폴더가 없습니다.")
        return

    print("\nDetected classes:")
    for class_dir in class_dirs:
        print(f" - {class_dir.name}")

    success_count = 0
    skipped_count = 0
    failed_count = 0

    for class_dir in class_dirs:
        class_name = class_dir.name
        video_paths = sorted(class_dir.glob("*.mp4"))

        print("\n" + "=" * 60)
        print(f"Class: {class_name}")
        print(f"Number of videos: {len(video_paths)}")
        print("=" * 60)

        output_dir = RAW_KEYPOINT_DIR / class_name
        output_dir.mkdir(parents=True, exist_ok=True)

        for video_path in video_paths:
            output_path = output_dir / f"{video_path.stem}.npz"

            result = extract_keypoints(
                video_path,
                output_path,
                overwrite=overwrite
            )

            if result == "success":
                success_count += 1
            elif result == "skipped":
                skipped_count += 1
            else:
                failed_count += 1

    print("\n" + "=" * 60)
    print("TRAIN / VALIDATION EXTRACTION SUMMARY")
    print("=" * 60)
    print(f"Success : {success_count}")
    print(f"Skipped : {skipped_count}")
    print(f"Failed  : {failed_count}")
    print(f"Output  : {RAW_KEYPOINT_DIR}")
    print("=" * 60)


# =========================================================
# 5. 별도 테스트 영상 전체 처리
# =========================================================

def main_test(overwrite=False):

    print("=" * 60)
    print("TEST WORLD KEYPOINT EXTRACTION")
    print("=" * 60)

    if not TEST_VIDEO_DIR.exists():
        print(f"[ERROR] 테스트 영상 폴더가 없습니다: {TEST_VIDEO_DIR}")
        return

    # 테스트 파일명과 실제 정답 클래스 연결
    class_mapping = {
        "arnold_press_test1": "arnold_press",
        "front_raise_test1": "front_raise",
        "lateral_raise_test1": "lateral_raise",
        "seated_shoulder_press_test1": "seated_shoulder_press"
    }

    video_paths = sorted(TEST_VIDEO_DIR.glob("*.mp4"))

    if not video_paths:
        print("[ERROR] 테스트 MP4 영상이 없습니다.")
        return

    success_count = 0
    skipped_count = 0
    failed_count = 0

    for video_path in video_paths:
        class_name = class_mapping.get(video_path.stem)

        if class_name is None:
            print(f"[SKIP] 등록되지 않은 파일명: {video_path.name}")
            skipped_count += 1
            continue

        print("\n" + "=" * 60)
        print(f"Class: {class_name}")
        print(f"Video: {video_path.name}")
        print("=" * 60)

        output_dir = TEST_KEYPOINT_DIR / class_name
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / f"{video_path.stem}.npz"

        result = extract_keypoints(
            video_path,
            output_path,
            overwrite=overwrite
        )

        if result == "success":
            success_count += 1
        elif result == "skipped":
            skipped_count += 1
        else:
            failed_count += 1

    print("\n" + "=" * 60)
    print("TEST EXTRACTION SUMMARY")
    print("=" * 60)
    print(f"Success : {success_count}")
    print(f"Skipped : {skipped_count}")
    print(f"Failed  : {failed_count}")
    print(f"Output  : {TEST_KEYPOINT_DIR}")
    print("=" * 60)


# =========================================================
# 6. 실행 옵션
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Extract MediaPipe Pose World Landmarks"
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="Extract separate test videos"
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing NPZ files with newly extracted World Landmarks"
    )

    args = parser.parse_args()

    if args.test:
        main_test(overwrite=args.overwrite)
    else:
        main_train(overwrite=args.overwrite)
