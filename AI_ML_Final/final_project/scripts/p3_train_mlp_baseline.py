
from pathlib import Path
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


# =========================================================
# 1. 경로 및 학습 설정
# =========================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "dataset_baseline"
MODEL_DIR = ROOT / "checkpoints"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "best_mlp_baseline.pth"
HISTORY_PATH = MODEL_DIR / "training_history_baseline.json"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

INPUT_SIZE = 30 * 99
NUM_CLASSES = 4


# =========================================================
# 2. MLP 모델 정의
# =========================================================

class ActionMLP(nn.Module):

    def __init__(
        self,
        input_size=INPUT_SIZE,
        num_classes=NUM_CLASSES
    ):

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


# =========================================================
# 3. 학습 실행
# =========================================================

def main():

    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # -----------------------------------------------------
    # 데이터 불러오기
    # -----------------------------------------------------

    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")

    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    print("\n[Data Information]")

    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print("X_val:", X_val.shape)
    print("y_val:", y_val.shape)

    # 입력 데이터 형태 확인
    if X_train.shape[1:] != (30, 99):
        raise ValueError(
            f"Unexpected train shape: {X_train.shape}"
        )

    if X_val.shape[1:] != (30, 99):
        raise ValueError(
            f"Unexpected validation shape: {X_val.shape}"
        )

    # -----------------------------------------------------
    # TensorDataset 생성
    # -----------------------------------------------------

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )

    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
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

    # -----------------------------------------------------
    # 모델 생성
    # -----------------------------------------------------

    model = ActionMLP(
        input_size=INPUT_SIZE,
        num_classes=NUM_CLASSES
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0
    best_epoch = 0

    history = []

    # =====================================================
    # 4. Epoch 학습
    # =====================================================

    for epoch in range(EPOCHS):

        # -------------------------------------------------
        # Training
        # -------------------------------------------------

        model.train()

        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:

            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            logits = model(X)

            loss = criterion(logits, y)

            loss.backward()

            optimizer.step()

            train_loss += loss.item() * len(y)

            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # -------------------------------------------------
        # Validation
        # -------------------------------------------------

        model.eval()

        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():

            for X, y in val_loader:

                X = X.to(device)
                y = y.to(device)

                logits = model(X)

                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)

                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        # -------------------------------------------------
        # 성능 계산
        # -------------------------------------------------

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        # -------------------------------------------------
        # 학습 기록 저장용
        # -------------------------------------------------

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc
        })

        # -------------------------------------------------
        # 최고 검증 정확도 모델 저장
        # -------------------------------------------------

        if val_acc > best_val_acc:

            best_val_acc = val_acc
            best_epoch = epoch + 1

            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

    # =====================================================
    # 5. 학습 결과 저장
    # =====================================================

    with open(
        HISTORY_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            history,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 55)
    print("BASELINE TRAINING COMPLETED")
    print("=" * 55)

    print(f"Best Epoch: {best_epoch}")
    print(f"Best Validation Accuracy: {best_val_acc:.4f}")

    print("\nSaved Model:")
    print(MODEL_PATH)

    print("\nSaved Training History:")
    print(HISTORY_PATH)


if __name__ == "__main__":
    main()
