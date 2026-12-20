
import numpy as np
import torch
import torch.nn as nn
import json
import random

from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path

# ==========================================
# 1. 기본 설정
# ==========================================

DATA_DIR = Path("data/dataset_v2")
CHECKPOINT_DIR = Path("checkpoints")

CHECKPOINT_DIR.mkdir(exist_ok=True)

MODEL_PATH = CHECKPOINT_DIR / "best_mlp_v2.pth"
HISTORY_PATH = CHECKPOINT_DIR / "training_history_v2.json"

SEQ_LENGTH = 30
FEATURES_PER_FRAME = 214
INPUT_SIZE = SEQ_LENGTH * FEATURES_PER_FRAME

NUM_CLASSES = 4

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# 2. 시드 고정
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==========================================
# 3. 데이터 불러오기
# ==========================================

X_train = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy")

X_val = np.load(DATA_DIR / "X_val.npy")
y_val = np.load(DATA_DIR / "y_val.npy")

print("========== Dataset Information ==========")

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_val:", X_val.shape)
print("y_val:", y_val.shape)

assert X_train.shape[1:] == (SEQ_LENGTH, FEATURES_PER_FRAME)
assert X_val.shape[1:] == (SEQ_LENGTH, FEATURES_PER_FRAME)

# PyTorch Tensor 변환
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)

X_val = torch.tensor(X_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.long)

train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=generator
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ==========================================
# 4. MLP 모델 정의
# ==========================================

class ActionMLP(nn.Module):

    def __init__(self, input_size=6420, num_classes=4):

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


model = ActionMLP(
    input_size=INPUT_SIZE,
    num_classes=NUM_CLASSES
).to(DEVICE)


# ==========================================
# 5. 손실함수 및 최적화 함수
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================
# 6. 학습 준비
# ==========================================

best_val_accuracy = 0.0
best_epoch = 0

history = []

print("\n========== V2 Model Training ==========")

print("Device:", DEVICE)
print("Input size:", INPUT_SIZE)
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)
print("Learning rate:", LEARNING_RATE)


# ==========================================
# 7. 학습 및 검증
# ==========================================

for epoch in range(EPOCHS):

    # ------------------------------
    # Training
    # ------------------------------

    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(X_batch)

        loss = criterion(outputs, y_batch)

        loss.backward()

        optimizer.step()

        train_loss += loss.item() * X_batch.size(0)

        predictions = torch.argmax(outputs, dim=1)

        train_correct += (
            predictions == y_batch
        ).sum().item()

        train_total += y_batch.size(0)

    train_loss /= train_total

    train_accuracy = train_correct / train_total


    # ------------------------------
    # Validation
    # ------------------------------

    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for X_batch, y_batch in val_loader:

            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            outputs = model(X_batch)

            loss = criterion(outputs, y_batch)

            val_loss += loss.item() * X_batch.size(0)

            predictions = torch.argmax(outputs, dim=1)

            val_correct += (
                predictions == y_batch
            ).sum().item()

            val_total += y_batch.size(0)

    val_loss /= val_total

    val_accuracy = val_correct / val_total


    # ------------------------------
    # 결과 저장
    # ------------------------------

    epoch_result = {

        "epoch": epoch + 1,

        "train_loss": train_loss,
        "train_accuracy": train_accuracy,

        "val_loss": val_loss,
        "val_accuracy": val_accuracy
    }

    history.append(epoch_result)


    # ------------------------------
    # 최고 성능 모델 저장
    # ------------------------------

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        best_epoch = epoch + 1

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )


    # ------------------------------
    # 학습 결과 출력
    # ------------------------------

    print(
        f"Epoch [{epoch + 1:02d}/{EPOCHS}] "

        f"Train Loss: {train_loss:.4f} "

        f"Train Acc: {train_accuracy:.4f} | "

        f"Val Loss: {val_loss:.4f} "

        f"Val Acc: {val_accuracy:.4f}"
    )


# ==========================================
# 8. 학습 결과 저장
# ==========================================

with open(
    HISTORY_PATH,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        history,
        f,
        ensure_ascii=False,
        indent=4
    )


# ==========================================
# 9. 최종 결과
# ==========================================

print("\n========== Training Completed ==========")

print("Best epoch:", best_epoch)

print(
    f"Best validation accuracy: "
    f"{best_val_accuracy * 100:.2f}%"
)

print("Best model saved:", MODEL_PATH)

print("Training history saved:", HISTORY_PATH)
