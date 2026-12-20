"""
P8: Train an MLP on the body-local 32-feature dataset.

Input:
  data/dataset_v4_body_local/X_train.npy
  data/dataset_v4_body_local/y_train.npy
  data/dataset_v4_body_local/X_val.npy
  data/dataset_v4_body_local/y_val.npy

Output:
  checkpoints/best_mlp_v4_body_local.pth
  checkpoints/training_history_v4_body_local.json
  results/confusion_matrix_v4_body_local.csv
  results/validation_predictions_v4_body_local.json
"""

from pathlib import Path
import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "dataset_v4_body_local"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
NUM_CLASSES = 4
CLASS_NAMES = [
    "arnold_press",
    "front_raise",
    "lateral_raise",
    "seated_shoulder_press",
]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ActionMLP(nn.Module):
    def __init__(self, input_size=960, num_classes=4):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


def load_dataset():
    required = [
        "X_train.npy", "y_train.npy",
        "X_val.npy", "y_val.npy",
    ]
    for filename in required:
        path = DATA_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

    X_train = np.load(DATA_DIR / "X_train.npy").astype(np.float32)
    y_train = np.load(DATA_DIR / "y_train.npy").astype(np.int64)
    X_val = np.load(DATA_DIR / "X_val.npy").astype(np.float32)
    y_val = np.load(DATA_DIR / "y_val.npy").astype(np.int64)

    if X_train.ndim != 3 or X_val.ndim != 3:
        raise ValueError("X_train and X_val must have shape (N, 30, 32).")
    if X_train.shape[1:] != (30, 32) or X_val.shape[1:] != (30, 32):
        raise ValueError(
            f"Expected (N, 30, 32), got {X_train.shape} and {X_val.shape}"
        )
    if len(X_train) != len(y_train) or len(X_val) != len(y_val):
        raise ValueError("Feature and label counts do not match.")
    if not np.isfinite(X_train).all() or not np.isfinite(X_val).all():
        raise ValueError("Dataset contains NaN or infinite values.")

    return X_train, y_train, X_val, y_val


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            logits = model(inputs)
            loss = criterion(logits, labels)

            total_loss += loss.item() * inputs.size(0)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)
    accuracy = accuracy_score(all_labels, all_preds)
    return avg_loss, accuracy, all_labels, all_preds, all_probs


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    X_train, y_train, X_val, y_val = load_dataset()

    print("\nDataset loaded:")
    print(f"X_train: {X_train.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"X_val:   {X_val.shape}")
    print(f"y_val:   {y_val.shape}")

    train_dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train),
    )
    val_dataset = TensorDataset(
        torch.from_numpy(X_val),
        torch.from_numpy(y_val),
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    input_size = X_train.shape[1] * X_train.shape[2]
    model = ActionMLP(input_size=input_size, num_classes=NUM_CLASSES).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_accuracy = -1.0
    best_epoch = 0
    history = []

    checkpoint_path = CHECKPOINT_DIR / "best_mlp_v4_body_local.pth"
    history_path = CHECKPOINT_DIR / "training_history_v4_body_local.json"

    print("\nTraining started...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        train_labels = []
        train_preds = []

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            preds = torch.argmax(logits, dim=1)
            train_labels.extend(labels.detach().cpu().numpy().tolist())
            train_preds.extend(preds.detach().cpu().numpy().tolist())

        train_loss = running_loss / len(train_loader.dataset)
        train_accuracy = accuracy_score(train_labels, train_preds)

        val_loss, val_accuracy, _, _, _ = evaluate(
            model, val_loader, criterion, device
        )

        row = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_accuracy": float(train_accuracy),
            "val_loss": float(val_loss),
            "val_accuracy": float(val_accuracy),
        }
        history.append(row)

        print(
            f"Epoch [{epoch:02d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy * 100:.2f}%"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint_path)

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    # Reload the best validation-accuracy checkpoint for final validation outputs.
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    val_loss, val_accuracy, labels, preds, probs = evaluate(
        model, val_loader, criterion, device
    )

    cm = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
    cm_path = RESULTS_DIR / "confusion_matrix_v4_body_local.csv"
    np.savetxt(cm_path, cm, delimiter=",", fmt="%d")

    prediction_rows = []
    for i, (true_label, pred_label, prob) in enumerate(zip(labels, preds, probs)):
        prediction_rows.append({
            "sequence_index": i,
            "true_label": int(true_label),
            "true_class": CLASS_NAMES[int(true_label)],
            "predicted_label": int(pred_label),
            "predicted_class": CLASS_NAMES[int(pred_label)],
            "predicted_probability": float(max(prob)),
            "probabilities": {
                CLASS_NAMES[j]: float(prob[j]) for j in range(NUM_CLASSES)
            },
        })

    prediction_path = RESULTS_DIR / "validation_predictions_v4_body_local.json"
    with open(prediction_path, "w", encoding="utf-8") as f:
        json.dump(prediction_rows, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("P8 BODY-LOCAL MLP TRAINING COMPLETED")
    print("=" * 60)
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation accuracy: {best_val_accuracy * 100:.2f}%")
    print(f"Reloaded checkpoint validation accuracy: {val_accuracy * 100:.2f}%")
    print(f"Reloaded checkpoint validation loss: {val_loss:.4f}")

    print("\nConfusion Matrix (rows=true, columns=predicted):")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(
        labels,
        preds,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        zero_division=0,
    ))

    print("\nSaved files:")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"History:    {history_path}")
    print(f"Confusion:  {cm_path}")
    print(f"Predictions:{prediction_path}")


if __name__ == "__main__":
    main()
