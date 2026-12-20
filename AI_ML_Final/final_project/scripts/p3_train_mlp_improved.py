
from pathlib import Path
import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# =========================================================
# 1. 경로 및 학습 설정
# =========================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "dataset_improved"
CHECKPOINT_DIR = ROOT / "checkpoints"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = CHECKPOINT_DIR / "best_mlp_improved.pth"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

SEQ_LENGTH = 30
FEATURES_PER_FRAME = 202
INPUT_SIZE = SEQ_LENGTH * FEATURES_PER_FRAME

SEED = 42


# =========================================================
# 2. 재현성을 위한 Seed 설정
# =========================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# =========================================================
# 3. 데이터 불러오기
# =========================================================

X_train = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy")

X_val = np.load(DATA_DIR / "X_val.npy")
y_val = np.load(DATA_DIR / "y_val.npy")

with open(
    DATA_DIR / "labels.json",
    "r",
    encoding="utf-8"
) as f:

    labels = json.load(f)

num_classes = len(labels)

print("\nDataset Information")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val:", X_val.shape)
print("y_val:", y_val.shape)
print("Labels:", labels)


# =========================================================
# 4. 데이터 형태 확인
# =========================================================

assert X_train.shape[1:] == (
    SEQ_LENGTH,
    FEATURES_PER_FRAME
)

assert X_val.shape[1:] == (
    SEQ_LENGTH,
    FEATURES_PER_FRAME
)

assert np.isfinite(X_train).all()
assert np.isfinite(X_val).all()

# PyTorch Tensor 변환
X_train = torch.tensor(
    X_train,
    dtype=torch.float32
)

y_train = torch.tensor(
    y_train,
    dtype=torch.long
)

X_val = torch.tensor(
    X_val,
    dtype=torch.float32
)

y_val = torch.tensor(
    y_val,
    dtype=torch.long
)


# =========================================================
# 5. DataLoader 생성
# =========================================================

train_dataset = TensorDataset(
    X_train,
    y_train
)

val_dataset = TensorDataset(
    X_val,
    y_val
)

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


# =========================================================
# 6. MLP 모델 정의
# =========================================================

class ActionMLP(nn.Module):

    def __init__(
        self,
        input_size=30 * 202,
        num_classes=4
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


model = ActionMLP(
    input_size=INPUT_SIZE,
    num_classes=num_classes
).to(device)


# =========================================================
# 7. Loss Function 및 Optimizer
# =========================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# =========================================================
# 8. 학습 및 검증
# =========================================================

best_val_acc = 0.0

history = []

for epoch in range(EPOCHS):

    # -------------------------
    # Training
    # -------------------------

    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for inputs, targets in train_loader:

        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, targets)

        loss.backward()

        optimizer.step()

        train_loss += loss.item() * inputs.size(0)

        predictions = outputs.argmax(dim=1)

        train_correct += (
            predictions == targets
        ).sum().item()

        train_total += targets.size(0)

    train_loss /= train_total
    train_acc = train_correct / train_total


    # -------------------------
    # Validation
    # -------------------------

    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for inputs, targets in val_loader:

            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)

            loss = criterion(outputs, targets)

            val_loss += loss.item() * inputs.size(0)

            predictions = outputs.argmax(dim=1)

            val_correct += (
                predictions == targets
            ).sum().item()

            val_total += targets.size(0)

    val_loss /= val_total
    val_acc = val_correct / val_total


    # -------------------------
    # 결과 출력 및 저장
    # -------------------------

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc:.3f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.3f}"
    )

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_acc": train_acc,
        "val_loss": val_loss,
        "val_acc": val_acc
    })

    if val_acc > best_val_acc:

        best_val_acc = val_acc

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "input_size": INPUT_SIZE,
                "num_classes": num_classes,
                "labels": labels,
                "epoch": epoch + 1,
                "best_val_acc": best_val_acc
            },
            MODEL_PATH
        )


# =========================================================
# 9. 학습 결과 저장
# =========================================================

history_path = (
    CHECKPOINT_DIR / "training_history_improved.json"
)

with open(
    history_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        history,
        f,
        indent=2,
        ensure_ascii=False
    )


print("\n" + "=" * 60)
print("IMPROVED MODEL TRAINING COMPLETED")
print("=" * 60)

print(f"Best validation accuracy: {best_val_acc:.3f}")

print("Best model saved:", MODEL_PATH)

print("Training history saved:", history_path)

print("=" * 60)
