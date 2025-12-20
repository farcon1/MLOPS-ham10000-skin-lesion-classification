from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


@dataclass(frozen=True)
class SampleRecord:
    image_path: Path
    label_index: int


class HAM10000Dataset(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        root_dir: Path,
        transform: Optional[Callable] = None,
    ) -> None:
        self.root_dir = root_dir
        self.transform = transform

        required_cols = {"rel_path", "label_index"}
        if not required_cols.issubset(set(dataframe.columns)):
            raise ValueError(f"Index CSV must contain columns: {sorted(required_cols)}")

        self.samples = [
            SampleRecord(
                image_path=(root_dir / rel_path).resolve(),
                label_index=int(label_index),
            )
            for rel_path, label_index in zip(dataframe["rel_path"], dataframe["label_index"])
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        record = self.samples[index]

        image = Image.open(record.image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        label = torch.tensor(record.label_index, dtype=torch.long)
        return image, label
