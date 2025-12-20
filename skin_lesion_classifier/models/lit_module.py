from __future__ import annotations

from typing import Any, Dict, Optional

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassAUROC,
    MulticlassF1Score,
    MulticlassRecall,
)
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


class SkinLesionLitModule(pl.LightningModule):
    def __init__(
        self,
        backbone: str,
        pretrained: bool,
        num_classes: int,
        optimizer: Dict[str, Any],
        schedule: Dict[str, Any],
        freeze: Dict[str, Any],
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.backbone_name = backbone
        self.pretrained = bool(pretrained)
        self.num_classes = int(num_classes)

        self.optimizer_cfg = optimizer
        self.schedule_cfg = schedule
        self.freeze_cfg = freeze

        self.model = self._build_model()

        self.train_acc = MulticlassAccuracy(num_classes=self.num_classes, average="micro")
        self.val_acc = MulticlassAccuracy(num_classes=self.num_classes, average="micro")
        self.val_macro_f1 = MulticlassF1Score(num_classes=self.num_classes, average="macro")
        self.val_bal_acc = MulticlassRecall(num_classes=self.num_classes, average="macro")
        self.val_auroc = MulticlassAUROC(num_classes=self.num_classes, average="macro")

        self._class_weights: Optional[torch.Tensor] = None
        self._frozen = False

    def set_class_weights(self, class_weights: torch.Tensor) -> None:
        self._class_weights = class_weights.detach().clone()

    def _build_model(self) -> nn.Module:
        if self.backbone_name == "baseline_cnn":
            return self._build_baseline_cnn()

        if self.backbone_name == "efficientnet_b0":
            weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if self.pretrained else None
            net = efficientnet_b0(weights=weights)
            in_features = net.classifier[1].in_features
            net.classifier[1] = nn.Linear(in_features, self.num_classes)
            return net

        raise ValueError(f"Unknown backbone: {self.backbone_name}")

    def _build_baseline_cnn(self) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, self.num_classes),
        )

    def _maybe_freeze_backbone(self) -> None:
        freeze_epochs = int(self.freeze_cfg.get("freeze_epochs", 0))
        if freeze_epochs <= 0:
            return

        if self.current_epoch < freeze_epochs:
            if not self._frozen:
                for name, param in self.model.named_parameters():
                    if "classifier" in name:
                        param.requires_grad = True
                    else:
                        param.requires_grad = False
                self._frozen = True
        else:
            if self._frozen:
                for param in self.model.parameters():
                    param.requires_grad = True
                self._frozen = False

    def on_train_epoch_start(self) -> None:
        self._maybe_freeze_backbone()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self._class_weights is not None:
            weights = self._class_weights.to(device=logits.device)
            return F.cross_entropy(logits, targets, weight=weights)
        return F.cross_entropy(logits, targets)

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        images, labels = batch
        logits = self(images)
        loss = self._loss(logits, labels)

        preds = torch.argmax(logits, dim=1)
        acc = self.train_acc(preds, labels)

        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_acc", acc, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        images, labels = batch
        logits = self(images)
        loss = self._loss(logits, labels)

        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log(
            "val_acc", self.val_acc(preds, labels), on_step=False, on_epoch=True, prog_bar=True
        )
        self.log(
            "val_macro_f1",
            self.val_macro_f1(preds, labels),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        self.log(
            "val_bal_acc",
            self.val_bal_acc(preds, labels),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        self.log(
            "val_auroc",
            self.val_auroc(probs, labels),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

    def configure_optimizers(self) -> Any:
        lr = float(self.optimizer_cfg.get("lr", 3e-4))
        weight_decay = float(self.optimizer_cfg.get("weight_decay", 1e-4))

        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)

        if bool(self.schedule_cfg.get("enable", True)):
            t_max = int(self.schedule_cfg.get("t_max_epochs", 3))
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
            }

        return optimizer
