"""Flower NumPyClient for local PathMNIST training."""
from __future__ import annotations

import numpy as np
import torch
import flwr as fl
from torch import nn
from torch.utils.data import DataLoader

from src.model import PathMNISTCNN


def get_parameters(model: nn.Module) -> list[np.ndarray]:
    return [value.detach().cpu().numpy().copy()
            for value in model.state_dict().values()]


def set_parameters(model: nn.Module, parameters: list[np.ndarray]) -> None:
    state = model.state_dict()
    keys = list(state.keys())
    if len(keys) != len(parameters):
        raise ValueError("Received parameter count does not match model")
    updated = {key: torch.as_tensor(value, dtype=state[key].dtype)
               for key, value in zip(keys, parameters)}
    model.load_state_dict(updated, strict=True)


def train_model(model: nn.Module, loader: DataLoader, epochs: int,
                learning_rate: float, device: torch.device) -> float:
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    total_loss, total_items = 0.0, 0
    for _ in range(epochs):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)
            total_items += len(labels)
    return total_loss / max(total_items, 1)


class PathMNISTClient(fl.client.NumPyClient):
    def __init__(self, train_loader: DataLoader, test_loader: DataLoader,
                 local_epochs: int = 1, learning_rate: float = 1e-3,
                 proximal_mu: float = 0.0) -> None:
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.proximal_mu = proximal_mu
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = PathMNISTCNN().to(self.device)

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters)
        global_params = [p.detach().clone() for p in self.model.parameters()]
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss()
        total_loss, total_items = 0.0, 0
        for _ in range(self.local_epochs):
            for images, labels in self.train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(images)
                loss = criterion(logits, labels)
                if self.proximal_mu > 0:
                    penalty = sum(torch.sum((p - g) ** 2)
                                  for p, g in zip(self.model.parameters(), global_params))
                    loss = loss + (self.proximal_mu / 2.0) * penalty
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(labels)
                total_items += len(labels)
        avg_loss = total_loss / max(total_items, 1)
        return get_parameters(self.model), len(self.train_loader.dataset), {
            "train_loss": float(avg_loss)
        }

    def evaluate(self, parameters, config):
        set_parameters(self.model, parameters)
        self.model.eval()
        criterion = nn.CrossEntropyLoss()
        loss_sum, correct, count = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in self.test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                logits = self.model(images)
                loss_sum += float(criterion(logits, labels).item()) * len(labels)
                correct += int((logits.argmax(dim=1) == labels).sum().item())
                count += len(labels)
        return loss_sum / max(count, 1), count, {"accuracy": correct / max(count, 1)}
