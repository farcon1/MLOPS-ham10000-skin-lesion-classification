from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import pytorch_lightning as pl
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import transforms

from skin_lesion_classifier.constants import CLASS_ORDER
from skin_lesion_classifier.data.dataset import HAM10000Dataset


class HAM10000DataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_dir: str,
        index_csv_path: str,
        splits_json_path: str,
        hf_dataset_id: str,
        image_size: int,
        batch_size: int,
        num_workers: int,
        split: Dict[str, Any],
        limit: Dict[str, Any],
    ) -> None:
        super().__init__()
        self.data_dir = Path(data_dir)
        self.index_csv_path = Path(index_csv_path)
        self.splits_json_path = Path(splits_json_path)

        self.hf_dataset_id = hf_dataset_id
        self.image_size = int(image_size)
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)

        self.split_cfg = split
        self.limit_cfg = limit

        self._train_df: Optional[pd.DataFrame] = None
        self._val_df: Optional[pd.DataFrame] = None
        self._test_df: Optional[pd.DataFrame] = None

        self.class_weights: Optional[torch.Tensor] = None

        self.train_transform = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.2),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

        self.eval_transform = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    def setup(self, stage: Optional[str] = None) -> None:
        if not self.index_csv_path.exists():
            raise FileNotFoundError(
                f"Index CSV not found: {self.index_csv_path}. "
                "Run data stage via: dvc repro get_data"
            )

        full_df = pd.read_csv(self.index_csv_path)
        if full_df.empty:
            raise ValueError("Index CSV is empty. Data download/prep failed.")

        train_ratio = float(self.split_cfg["train"])
        val_ratio = float(self.split_cfg["val"])
        test_ratio = float(self.split_cfg["test"])
        random_state = int(self.split_cfg["random_state"])

        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("Split ratios must sum to 1.0")

        train_df, temp_df = train_test_split(
            full_df,
            test_size=(1.0 - train_ratio),
            random_state=random_state,
            shuffle=True,
            stratify=full_df["label_index"],
        )

        val_relative = val_ratio / (val_ratio + test_ratio)
        val_df, test_df = train_test_split(
            temp_df,
            test_size=(1.0 - val_relative),
            random_state=random_state,
            shuffle=True,
            stratify=temp_df["label_index"],
        )

        train_df, val_df, test_df = self._apply_limits(train_df, val_df, test_df, random_state)

        self._train_df = train_df.reset_index(drop=True)
        self._val_df = val_df.reset_index(drop=True)
        self._test_df = test_df.reset_index(drop=True)

        self.class_weights = self._compute_class_weights(self._train_df)

    def _apply_limits(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        random_state: int,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        if not bool(self.limit_cfg.get("enable", False)):
            return train_df, val_df, test_df

        train_n = int(self.limit_cfg.get("train_samples", len(train_df)))
        val_n = int(self.limit_cfg.get("val_samples", len(val_df)))
        test_n = int(self.limit_cfg.get("test_samples", len(test_df)))

        train_df_l = train_df.sample(n=min(train_n, len(train_df)), random_state=random_state)
        val_df_l = val_df.sample(n=min(val_n, len(val_df)), random_state=random_state)
        test_df_l = test_df.sample(n=min(test_n, len(test_df)), random_state=random_state)

        return train_df_l, val_df_l, test_df_l

    def _compute_class_weights(self, train_df: pd.DataFrame) -> torch.Tensor:
        counts = train_df["label_index"].value_counts().to_dict()
        total = float(len(train_df))
        num_classes = len(CLASS_ORDER)

        weights = []
        for class_idx in range(num_classes):
            class_count = float(counts.get(class_idx, 1.0))
            weights.append(total / (num_classes * class_count))

        weights_t = torch.tensor(weights, dtype=torch.float32)
        weights_t = weights_t / weights_t.sum() * num_classes
        return weights_t

    def train_dataloader(self) -> DataLoader:
        if self._train_df is None:
            raise RuntimeError("Call setup() before requesting dataloaders.")
        dataset = HAM10000Dataset(self._train_df, self.data_dir, transform=self.train_transform)
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    def val_dataloader(self) -> DataLoader:
        if self._val_df is None:
            raise RuntimeError("Call setup() before requesting dataloaders.")
        dataset = HAM10000Dataset(self._val_df, self.data_dir, transform=self.eval_transform)
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    def test_dataloader(self) -> DataLoader:
        if self._test_df is None:
            raise RuntimeError("Call setup() before requesting dataloaders.")
        dataset = HAM10000Dataset(self._test_df, self.data_dir, transform=self.eval_transform)
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
