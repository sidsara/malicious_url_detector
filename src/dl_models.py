"""Optional deep learning models implemented with PyTorch."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import config
from .utils import dependency_available, save_artifact

LOGGER = logging.getLogger(__name__)


@dataclass
class DLModelResult:
    """Result bundle for a deep learning model."""

    name: str
    model_path: str
    predictions: np.ndarray
    probabilities: np.ndarray
    history: dict[str, list[float]]
    test_accuracy: float
    test_f1_macro: float


def train_dl_models(
    X_train: Any,
    X_val: Any,
    y_train: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
) -> list[DLModelResult]:
    """Train optional DL models when PyTorch is available.

    This implementation degrades gracefully and returns an empty list when torch
    is not installed in the current environment.
    """
    if not dependency_available("torch"):
        LOGGER.warning("PyTorch is not installed; skipping deep learning models.")
        return []

    import torch
    import torch.nn as nn
    from sklearn.metrics import accuracy_score, f1_score
    from torch.utils.data import DataLoader, TensorDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_train_tensor = torch.tensor(np.asarray(X_train), dtype=torch.float32)
    X_val_tensor = torch.tensor(np.asarray(X_val), dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(X_train_tensor, y_train_tensor),
        batch_size=config.DL_BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(X_val_tensor, y_val_tensor),
        batch_size=config.DL_BATCH_SIZE,
        shuffle=False,
    )

    class MLP(nn.Module):
        """Simple MLP baseline for dense feature vectors."""

        def __init__(self, input_dim: int, output_dim: int) -> None:
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(input_dim, 512),
                nn.ReLU(),
                nn.BatchNorm1d(512),
                nn.Dropout(0.3),
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.BatchNorm1d(256),
                nn.Dropout(0.3),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Linear(128, output_dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Forward pass."""
            return self.layers(x)

    models = {"MLP": MLP(X_train_tensor.shape[1], num_classes)}
    outputs: list[DLModelResult] = []

    for name, model in models.items():
        LOGGER.info("Training DL model: %s", name)
        model = model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
        criterion = nn.CrossEntropyLoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2)

        history = {"train_loss": [], "val_loss": [], "val_accuracy": []}
        best_accuracy = -1.0
        best_state = None
        patience = 0

        for _epoch in range(config.DL_EPOCHS):
            model.train()
            batch_losses: list[float] = []
            for features, labels in train_loader:
                features = features.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()
                logits = model(features)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                batch_losses.append(float(loss.item()))

            model.eval()
            val_losses: list[float] = []
            all_probs: list[np.ndarray] = []
            all_preds: list[np.ndarray] = []
            with torch.no_grad():
                for features, labels in val_loader:
                    features = features.to(device)
                    labels = labels.to(device)
                    logits = model(features)
                    loss = criterion(logits, labels)
                    probs = torch.softmax(logits, dim=1)
                    preds = probs.argmax(dim=1)
                    val_losses.append(float(loss.item()))
                    all_probs.append(probs.cpu().numpy())
                    all_preds.append(preds.cpu().numpy())

            pred_array = np.concatenate(all_preds)
            prob_array = np.concatenate(all_probs)
            val_accuracy = float(accuracy_score(y_val, pred_array))
            scheduler.step(val_accuracy)

            history["train_loss"].append(float(np.mean(batch_losses)))
            history["val_loss"].append(float(np.mean(val_losses)))
            history["val_accuracy"].append(val_accuracy)

            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                best_state = model.state_dict()
                patience = 0
            else:
                patience += 1
                if patience >= config.DL_PATIENCE:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model_path = str(config.MODELS_DIR / f"{name.lower()}.pt")
        torch.save(model.state_dict(), model_path)
        save_artifact(history, config.MODELS_DIR / f"{name.lower()}_history.pkl")

        model.eval()
        with torch.no_grad():
            logits = model(X_val_tensor.to(device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

        outputs.append(
            DLModelResult(
                name=name,
                model_path=model_path,
                predictions=preds,
                probabilities=probs,
                history=history,
                test_accuracy=float(accuracy_score(y_val, preds)),
                test_f1_macro=float(f1_score(y_val, preds, average="macro")),
            )
        )

    return outputs

