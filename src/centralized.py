"""Centralized CNN baseline using the same PathMNIST training split."""
from __future__ import annotations

import time
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn

from src.data import load_pathmnist, make_loader
from src.model import PathMNISTCNN


def main():
    seed, epochs, batch_size, learning_rate = 42, 5, 64, 1e-3
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_train, y_train, x_test, y_test = load_pathmnist()
    train_loader = make_loader(x_train, y_train, batch_size=batch_size, shuffle=True)
    test_loader = make_loader(x_test, y_test, batch_size=batch_size, shuffle=False)

    model = PathMNISTCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    started = time.time()
    for epoch in range(epochs):
        model.train()
        running_loss, seen = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(labels)
            seen += len(labels)
        print(f"epoch={epoch + 1} train_loss={running_loss / max(seen, 1):.4f}")

    model.eval()
    truth, predictions = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(device))
            predictions.extend(logits.argmax(1).cpu().numpy().tolist())
            truth.extend(labels.numpy().tolist())
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predictions, average="macro", zero_division=0
    )
    print({
        "accuracy": accuracy_score(truth, predictions),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "training_seconds": round(time.time() - started, 2),
    })


if __name__ == "__main__":
    main()
