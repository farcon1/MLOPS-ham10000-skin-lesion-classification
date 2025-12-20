from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Tuple

import pandas as pd
from datasets import Dataset, DatasetDict
from datasets import Image as HFImage
from datasets import concatenate_datasets, load_dataset
from PIL import Image

from skin_lesion_classifier.constants import CLASS_TO_INDEX, LABEL_ALIASES


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _detect_columns(ds: Dataset) -> Tuple[str, str]:
    image_col = None
    label_col = None

    for col, feature in ds.features.items():
        if isinstance(feature, HFImage):
            image_col = col
            break
        if isinstance(feature, dict) and set(feature.keys()) >= {"bytes", "path"}:
            image_col = col
            break
    for col, feature in ds.features.items():
        if col.lower() in {"label", "labels", "dx", "diagnosis", "class"}:
            label_col = col
            break
    if label_col is None:
        for col in ds.features.keys():
            if col != image_col:
                label_col = col
                break

    if image_col is None:
        raise RuntimeError(f"Could not detect image column. Features: {ds.features}")
    if label_col is None:
        raise RuntimeError(f"Could not detect label column. Features: {ds.features}")

    return image_col, label_col


def _label_to_index(ds: Dataset, label_col: str, label_value) -> int:
    feature = ds.features[label_col]

    label_str = None
    if hasattr(feature, "int2str") and isinstance(label_value, int):
        label_str = feature.int2str(label_value)
    else:
        label_str = str(label_value)

    label_str = label_str.strip().lower()
    label_str = LABEL_ALIASES.get(label_str, label_str.upper())

    if label_str in CLASS_TO_INDEX:
        return CLASS_TO_INDEX[label_str]

    full_map = {
        "melanocytic nevi": "NV",
        "melanoma": "MEL",
        "benign keratosis-like lesions": "BKL",
        "dermatofibroma": "DF",
        "vascular lesions": "VASC",
        "actinic keratoses": "AKIEC",
        "basal cell carcinoma": "BCC",
    }
    mapped = full_map.get(label_str, label_str)
    if mapped in CLASS_TO_INDEX:
        return CLASS_TO_INDEX[mapped]

    raise ValueError(f"Unknown label: {label_value} -> '{label_str}'")


def _to_pil(image_obj) -> Image.Image:
    if isinstance(image_obj, Image.Image):
        return image_obj.convert("RGB")

    if isinstance(image_obj, dict):
        image_bytes = image_obj.get("bytes")
        image_path = image_obj.get("path")

        if image_bytes is not None:
            return Image.open(BytesIO(image_bytes)).convert("RGB")
        if image_path:
            return Image.open(image_path).convert("RGB")

    raise TypeError(f"Unsupported image type: {type(image_obj)}")


def download_data_main() -> None:
    project_root = _project_root()

    out_dir = project_root / "data" / "ham10000"
    index_csv = project_root / "data" / "ham10000_index.csv"
    splits_json = project_root / "data" / "ham10000_splits.json"

    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_id = "kuchikihater/HAM10000"
    ds_any = load_dataset(dataset_id)

    if isinstance(ds_any, DatasetDict):
        parts = [ds_any[name] for name in ds_any.keys()]
        ds = concatenate_datasets(parts)
    else:
        ds = ds_any

    image_col, label_col = _detect_columns(ds)

    records = []
    for idx in range(len(ds)):
        row = ds[idx]
        pil_img = _to_pil(row[image_col])
        label_index = _label_to_index(ds, label_col, row[label_col])

        rel_path = Path("images") / f"{idx:05d}.jpg"
        abs_path = out_dir / rel_path
        abs_path.parent.mkdir(parents=True, exist_ok=True)

        pil_img.save(abs_path, format="JPEG", quality=95, optimize=True)

        records.append({"rel_path": str(rel_path), "label_index": int(label_index)})

    df = pd.DataFrame(records)
    df.to_csv(index_csv, index=False)

    meta = {
        "dataset_id": dataset_id,
        "image_col": image_col,
        "label_col": label_col,
        "num_samples": int(len(df)),
    }
    splits_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Downloaded dataset to: {out_dir}")
    print(f"Index CSV: {index_csv}")
    print(f"Meta JSON: {splits_json}")
