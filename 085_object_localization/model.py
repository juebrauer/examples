"""CNN, Training und Inferenz. Dieses Modul kennt keine Benutzeroberfläche."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data import TRAIN_SEED, VALIDATION_SEED, fingerprint, make_dataset


@dataclass
class TrainingConfig:
    epochs: int = 35
    samples: int = 2500
    batch_size: int = 64
    learning_rate: float = 0.001


class Localizer(nn.Module):
    """forward(Bilder, Klassen-IDs) → (Boxen, Präsenz-Logits).

    Anders als Global Average Pooling bewahrt Flatten die räumliche Position
    der Merkmale. Intern gibt es einen Kandidaten je Klasse; die One-Hot-Anfrage
    wählt daraus genau eine Box aus. So erhält jede Klasse direkte Gradienten.
    """

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 8 * 8, 256), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 3 * 5),
        )

    def decode(self, output):
        coordinates = output[:, :4].sigmoid()
        # Auch vor dem Training sind links <= rechts und oben <= unten.
        low = torch.minimum(coordinates[:, :2], coordinates[:, 2:])
        high = torch.maximum(coordinates[:, :2], coordinates[:, 2:])
        return torch.cat((low, high), dim=1), output[:, 4]

    def forward(self, images, class_ids):
        candidates = self.head(self.encoder(images)).reshape(-1, 3, 5)
        query = nn.functional.one_hot(class_ids, num_classes=3).float()
        selected = (candidates * query.unsqueeze(-1)).sum(dim=1)
        return self.decode(selected)

    def all_classes(self, images):
        # Ein CNN-Durchlauf je Bild, dann drei verschiedene Klassen-Anfragen.
        candidates = self.head(self.encoder(images)).reshape(-1, 5)
        return self.decode(candidates)


def image_tensor(images):
    # Dunkle Formen werden zu positiven Werten; heller Hintergrund wird 0.
    array = np.stack(images).astype(np.float32)
    return torch.from_numpy((245 - array) / 245).unsqueeze(1)


def scene_tensors(scenes):
    return TensorDataset(
        image_tensor([scene.image for scene in scenes]),
        torch.from_numpy(np.stack([scene.boxes for scene in scenes])),
        torch.from_numpy(np.stack([scene.present for scene in scenes])),
    )


def batch_loss(boxes, logits, targets, present):
    targets, present = targets.reshape(-1, 4), present.reshape(-1)
    # Für fehlende Objekte gibt es keine sinnvolle Zielbox: Fehler ausmaskieren.
    box_error = (boxes - targets).square().mean(dim=1)
    box_loss = (box_error * present).sum() / present.sum().clamp(min=1)
    presence_loss = nn.functional.binary_cross_entropy_with_logits(logits, present)
    return 20 * box_loss + presence_loss


def mean_iou(boxes, targets, present):
    targets, present = targets.reshape(-1, 4), present.reshape(-1).bool()
    intersection = (torch.minimum(boxes[:, 2:], targets[:, 2:])
                    - torch.maximum(boxes[:, :2], targets[:, :2])).clamp(min=0).prod(1)
    area_a = (boxes[:, 2:] - boxes[:, :2]).prod(1)
    area_b = (targets[:, 2:] - targets[:, :2]).prod(1)
    iou = intersection / (area_a + area_b - intersection).clamp(min=1e-8)
    return iou[present].sum().item(), present.sum().item()


def train(config, on_epoch, should_stop, on_data=lambda fingerprints: None):
    """Callbacks halten Qt aus dem Modellcode heraus. Abbruch nach jedem Batch.

    Validierungsbilder dienen nur der Messung, niemals dem Gradientenupdate.
    Die interaktiven Testbilder werden nochmals separat von der UI erzeugt.
    """
    torch.manual_seed(TRAIN_SEED)
    training = make_dataset(config.samples, TRAIN_SEED, should_stop)
    validation = make_dataset(256, VALIDATION_SEED, should_stop)
    if should_stop():
        return
    on_data({fingerprint(s.image) for s in training + validation})
    train_loader = DataLoader(scene_tensors(training), config.batch_size, shuffle=True)
    val_loader = DataLoader(scene_tensors(validation), config.batch_size)
    model = Localizer()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for images, targets, present in train_loader:
            if should_stop():
                return
            optimizer.zero_grad()
            boxes, logits = model.all_classes(images)
            loss = batch_loss(boxes, logits, targets, present)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(images)
            seen += len(images)

        model.eval()
        iou_sum = object_count = correct = query_count = 0
        with torch.no_grad():
            for images, targets, present in val_loader:
                if should_stop():
                    return
                boxes, logits = model.all_classes(images)
                iou, count = mean_iou(boxes, targets, present)
                iou_sum += iou
                object_count += count
                correct += ((logits >= 0) == present.reshape(-1).bool()).sum().item()
                query_count += present.numel()
        on_epoch({
            "epoch": epoch, "loss": total_loss / seen,
            "iou": iou_sum / max(object_count, 1),
            "presence_accuracy": correct / query_count,
            # Die UI liest eine unabhängige Kopie, während das Original weiterlernt.
            "model": deepcopy(model).eval(),
        })


def predict(model, image, class_id):
    """Eine Anfrage: Graustufenbild + gewünschte Klasse → Box + Präsenzwert."""
    model.eval()
    with torch.no_grad():
        boxes, logits = model(image_tensor([image]), torch.tensor([class_id]))
    return boxes[0].numpy(), float(logits[0].sigmoid())
