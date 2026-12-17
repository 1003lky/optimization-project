"""Frozen MNIST classifier for secondary class-frequency diagnostics."""

import os
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class DigitClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 16, 5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
        )
        self.head = nn.Linear(64, 10)

    def forward(self, x):
        return self.head(self.backbone(x))


def _scale(images, device):
    if images.dtype != torch.uint8:
        raise ValueError("MNIST images must use uint8 intensities in [0, 255]")
    return images.to(device=device, dtype=torch.float32) / 127.5 - 1


@torch.inference_mode()
def _accuracy(model, images, labels, device):
    correct = 0
    for start in range(0, len(images), 512):
        logits = model(_scale(images[start : start + 512], device))
        correct += (logits.argmax(1) == labels[start : start + 512].to(device)).sum().item()
    return correct / len(images)


def fit_or_load(data_dir, weights_path, device):
    """Fit on the training split once; return the frozen model and its test accuracy."""
    device = torch.device(device)
    weights_path = Path(weights_path)
    gpu_ids = (
        []
        if device.type != "cuda"
        else [torch.cuda.current_device() if device.index is None else device.index]
    )
    with torch.random.fork_rng(devices=gpu_ids):
        torch.manual_seed(58117)
        model = DigitClassifier().to(device)
        if weights_path.exists():
            saved = torch.load(weights_path, map_location="cpu", weights_only=True)
            model.load_state_dict(saved["weights"])
            model.validation_accuracy = saved["validation_accuracy"]
            model.test_accuracy = saved["test_accuracy"]
        else:
            from pilot_data import load_digits

            train_x, train_y, val_x, val_y, test_x, test_y = load_digits(data_dir, device)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            model.train()
            for _ in range(3):
                order = torch.randperm(len(train_x), device=train_x.device)
                for indices in order.split(256):
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(_scale(train_x[indices], device))
                    loss = F.cross_entropy(
                        logits, train_y[indices].to(device=device, dtype=torch.long)
                    )
                    loss.backward()
                    optimizer.step()
            model.eval()
            model.validation_accuracy = _accuracy(model, val_x, val_y, device)
            model.test_accuracy = _accuracy(model, test_x, test_y, device)
            weights_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=weights_path.parent, delete=False) as temporary:
                temp_path = Path(temporary.name)
            try:
                torch.save(
                    {
                        "weights": model.state_dict(),
                        "validation_accuracy": model.validation_accuracy,
                        "test_accuracy": model.test_accuracy,
                    },
                    temp_path,
                )
                os.replace(temp_path, weights_path)
            finally:
                temp_path.unlink(missing_ok=True)
    return model.eval().requires_grad_(False), model.test_accuracy
