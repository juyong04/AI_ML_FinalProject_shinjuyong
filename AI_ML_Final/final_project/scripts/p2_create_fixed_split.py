
import json
import random
from pathlib import Path

# ==========================================
# 1. 기본 설정
# ==========================================

INPUT_DIR = Path("data/raw_keypoints")
OUTPUT_PATH = Path("data/fixed_split.json")

VAL_RATIO = 0.2
SEED = 42

random.seed(SEED)


# ==========================================
# 2. 클래스별 영상 분할
# ==========================================

def main():

    fixed_split = {}

    class_dirs = sorted([
        path for path in INPUT_DIR.iterdir()
        if path.is_dir()
    ])

    if not class_dirs:
        raise RuntimeError(
            f"클래스 폴더를 찾을 수 없습니다: {INPUT_DIR}"
        )

    print("========== Fixed Split Creation ==========")

    for class_dir in class_dirs:

        class_name = class_dir.name

        npz_files = sorted([
            path.name
            for path in class_dir.glob("*.npz")
        ])

        if len(npz_files) < 2:
            raise RuntimeError(
                f"{class_name}: 영상이 2개 미만입니다."
            )

        # 클래스별로 동일한 랜덤 시드 사용
        rng = random.Random(SEED)

        shuffled_files = npz_files.copy()
        rng.shuffle(shuffled_files)

        val_count = max(
            1,
            round(len(shuffled_files) * VAL_RATIO)
        )

        val_files = sorted(shuffled_files[:val_count])
        train_files = sorted(shuffled_files[val_count:])

        fixed_split[class_name] = {
            "train": train_files,
            "val": val_files
        }

        print(f"\n[{class_name}]")
        print("Train:", train_files)
        print("Validation:", val_files)

    # ======================================
    # 3. JSON 저장
    # ======================================

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            fixed_split,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("\n========== Fixed Split Completed ==========")

    print("Saved:", OUTPUT_PATH)

    print("Total classes:", len(fixed_split))

    total_train = sum(
        len(item["train"])
        for item in fixed_split.values()
    )

    total_val = sum(
        len(item["val"])
        for item in fixed_split.values()
    )

    print("Total train videos:", total_train)
    print("Total validation videos:", total_val)


if __name__ == "__main__":
    main()
