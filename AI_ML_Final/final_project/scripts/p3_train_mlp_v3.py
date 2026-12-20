
from pathlib import Path
import json
import random

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader


# ==========================================
# 1. 기본 설정
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "dataset_v3"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
RESULT_DIR = PROJECT_DIR / "results"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "mlp_v3"

INPUT_SIZE = 30 * 32
NUM_CLASSES = 4

EPOCHS = 30
BATCH_SIZE = 16
LEARNING_RATE = 0.001

SEED = 42

DEVICE = torch.device("cpu")


# ==========================================
# 2. 랜덤 시드 고정
# ==========================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# 3. 데이터 불러오기
# ==========================================

def load_dataset():

    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")

    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    print("\n[Dataset Information]")

    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print("X_val:", X_val.shape)
    print("y_val:", y_val.shape)

    # 데이터 크기 확인
    assert X_train.shape[1:] == (30, 32)
    assert X_val.shape[1:] == (30, 32)

    # 모델 입력에 NaN 또는 무한대가 있는지 확인
    assert np.isfinite(X_train).all(), "X_train에 NaN 또는 Inf가 있습니다."
    assert np.isfinite(X_val).all(), "X_val에 NaN 또는 Inf가 있습니다."

    return X_train, y_train, X_val, y_val


# ==========================================
# 4. MLP 모델 정의
# ==========================================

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


# ==========================================
# 5. 학습 및 검증 함수
# ==========================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for X_batch, y_batch in loader:

        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(X_batch)

        loss = criterion(
            outputs,
            y_batch
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        correct += (
            predictions == y_batch
        ).sum().item()

        total += y_batch.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total

    return avg_loss, accuracy


def validate(
    model,
    loader,
    criterion
):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            outputs = model(X_batch)

            loss = criterion(
                outputs,
                y_batch
            )

            total_loss += (
                loss.item() * X_batch.size(0)
            )

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            correct += (
                predictions == y_batch
            ).sum().item()

            total += y_batch.size(0)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                y_batch.cpu().numpy()
            )

    avg_loss = total_loss / total
    accuracy = correct / total

    return (
        avg_loss,
        accuracy,
        np.array(all_predictions),
        np.array(all_labels)
    )


# ==========================================
# 6. 학습 결과 저장
# ==========================================

def save_history(history):

    history_path = (
        CHECKPOINT_DIR /
        "training_history_v3.json"
    )

    with open(
        history_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            history,
            f,
            ensure_ascii=False,
            indent=4
        )

    print(
        "\n학습 기록 저장:",
        history_path
    )


# ==========================================
# 7. 메인 학습
# ==========================================

def main():

    set_seed(SEED)

    print("=" * 60)
    print("V3 MLP Training Start")
    print("=" * 60)

    # 데이터 불러오기
    (
        X_train,
        y_train,
        X_val,
        y_val
    ) = load_dataset()

    # NumPy -> PyTorch Tensor
    X_train_tensor = torch.tensor(
        X_train,
        dtype=torch.float32
    )

    y_train_tensor = torch.tensor(
        y_train,
        dtype=torch.long
    )

    X_val_tensor = torch.tensor(
        X_val,
        dtype=torch.float32
    )

    y_val_tensor = torch.tensor(
        y_val,
        dtype=torch.long
    )

    # DataLoader
    train_dataset = TensorDataset(
        X_train_tensor,
        y_train_tensor
    )

    val_dataset = TensorDataset(
        X_val_tensor,
        y_val_tensor
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # 모델 생성
    model = ActionMLP(
        input_size=INPUT_SIZE,
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    # Loss
    criterion = nn.CrossEntropyLoss()

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # 학습 기록
    history = []

    best_val_accuracy = 0.0
    best_epoch = 0

    checkpoint_path = (
        CHECKPOINT_DIR /
        "best_mlp_v3.pth"
    )

    # ======================================
    # Epoch 반복
    # ======================================

    for epoch in range(1, EPOCHS + 1):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        (
            val_loss,
            val_accuracy,
            _,
            _
        ) = validate(
            model,
            val_loader,
            criterion
        )

        # 기록
        epoch_result = {

            "epoch": epoch,

            "train_loss": float(train_loss),
            "train_accuracy": float(train_accuracy),

            "val_loss": float(val_loss),
            "val_accuracy": float(val_accuracy)

        }

        history.append(epoch_result)

        # 출력
        print(
            f"Epoch [{epoch:02d}/{EPOCHS}] "
            f"| Train Loss: {train_loss:.4f} "
            f"| Train Acc: {train_accuracy * 100:.2f}% "
            f"| Val Loss: {val_loss:.4f} "
            f"| Val Acc: {val_accuracy * 100:.2f}%"
        )

        # ==================================
        # 최고 검증 정확도 모델 저장
        # ==================================

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy
            best_epoch = epoch

            torch.save(
                model.state_dict(),
                checkpoint_path
            )

    # ======================================
    # 최종 결과 출력
    # ======================================

    print("\n" + "=" * 60)
    print("V3 MLP Training Completed")
    print("=" * 60)

    print(
        f"Best Epoch: {best_epoch}"
    )

    print(
        f"Best Validation Accuracy: "
        f"{best_val_accuracy * 100:.2f}%"
    )

    print(
        f"Checkpoint: {checkpoint_path}"
    )

    # 학습 기록 저장
    save_history(history)

    # ======================================
    # 최고 모델 다시 불러와 검증
    # ======================================

    best_model = ActionMLP(
        input_size=INPUT_SIZE,
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    best_model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=True
        )
    )

    (
        best_val_loss,
        best_accuracy,
        predictions,
        labels
    ) = validate(
        best_model,
        val_loader,
        criterion
    )

    print("\n[Best Model Validation Result]")

    print(
        f"Validation Loss: {best_val_loss:.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{best_accuracy * 100:.2f}%"
    )

    # ======================================
    # 혼동행렬 저장
    # ======================================

    confusion_matrix = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=int
    )

    for actual, predicted in zip(
        labels,
        predictions
    ):

        confusion_matrix[
            actual,
            predicted
        ] += 1

    print("\n[Confusion Matrix]")
    print(confusion_matrix)

    np.savetxt(
        RESULT_DIR / "confusion_matrix_v3.csv",
        confusion_matrix,
        delimiter=",",
        fmt="%d"
    )

    # ======================================
    # 검증 예측 결과 저장
    # ======================================

    class_names = [
        "arnold_press",
        "front_raise",
        "lateral_raise",
        "seated_shoulder_press"
    ]

    prediction_results = []

    for actual, predicted in zip(
        labels,
        predictions
    ):

        prediction_results.append({

            "actual": class_names[int(actual)],

            "predicted": class_names[int(predicted)],

            "correct": bool(actual == predicted)

        })

    prediction_path = (
        RESULT_DIR /
        "validation_predictions_v3.json"
    )

    with open(
        prediction_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            prediction_results,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("\n저장된 파일")
    print("- checkpoints/best_mlp_v3.pth")
    print("- checkpoints/training_history_v3.json")
    print("- results/confusion_matrix_v3.csv")
    print("- results/validation_predictions_v3.json")


if __name__ == "__main__":

    main()
