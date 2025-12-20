from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig
from PIL import Image
from torchvision import transforms

from skin_lesion_classifier.constants import CLASS_ORDER
from skin_lesion_classifier.data.dvc_manager import dvc_repro_get_data
from skin_lesion_classifier.models.lit_module import SkinLesionLitModule


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _configs_dir() -> Path:
    return _project_root() / "configs"


def _normalize_overrides(overrides: Sequence[str] | None) -> list[str]:
    if not overrides:
        return []
    cleaned: list[str] = []
    for item in overrides:
        text = str(item).strip()
        if not text:
            continue
        if "," in text and ('"' not in text) and ("'" not in text):
            parts = [p.strip() for p in text.split(",") if p.strip()]
            cleaned.extend(parts)
        else:
            cleaned.append(text)

    return cleaned


def _build_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )


def _select_device(cfg: DictConfig) -> torch.device:
    accelerator = "auto"
    devices = 1

    if "trainer" in cfg and cfg.trainer is not None:
        accelerator = str(cfg.trainer.get("accelerator", "auto"))
        devices = int(cfg.trainer.get("devices", 1))

    use_cuda = accelerator in {"gpu", "cuda"} and torch.cuda.is_available() and devices >= 1
    return torch.device("cuda:0" if use_cuda else "cpu")


def infer_main(*overrides: str, config_name: str = "infer") -> None:
    project_root = _project_root()
    dvc_repro_get_data(project_root)
    overrides_list: List[str] = _normalize_overrides(overrides)
    with initialize_config_dir(version_base=None, config_dir=str(_configs_dir())):
        cfg: DictConfig = compose(config_name=config_name, overrides=overrides_list)

    if "infer" not in cfg or cfg.infer is None:
        raise ValueError("Config must contain 'infer' section (see configs/infer.yaml).")

    ckpt_path = str(cfg.infer.get("ckpt_path", "")).strip()
    image_path = str(cfg.infer.get("image_path", "")).strip()
    topk = int(cfg.infer.get("topk", 7))

    if not ckpt_path:
        raise ValueError("infer.ckpt_path is required")
    if not image_path:
        raise ValueError("infer.image_path is required")

    ckpt = Path(ckpt_path)
    if not ckpt.is_file():
        alt_ckpt = (project_root / ckpt_path).resolve()
        if alt_ckpt.is_file():
            ckpt = alt_ckpt
        else:
            raise FileNotFoundError(f"Checkpoint not found: {ckpt} (also tried {alt_ckpt})")

    image_file = Path(image_path)
    if not image_file.is_file():
        alt_img = (project_root / image_path).resolve()
        if alt_img.is_file():
            image_file = alt_img
        else:
            raise FileNotFoundError(f"Input image not found: {image_file} (also tried {alt_img})")

    device = _select_device(cfg)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("medium")

    model = SkinLesionLitModule.load_from_checkpoint(str(ckpt), map_location=device)
    model.eval()
    model.to(device)

    image_size = 224
    if "datamodule" in cfg and cfg.datamodule is not None:
        image_size = int(cfg.datamodule.get("image_size", image_size))

    transform = _build_transform(image_size)

    pil_img = Image.open(image_file).convert("RGB")
    tensor = transform(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu()

    pairs = [(CLASS_ORDER[i], float(probs[i])) for i in range(len(CLASS_ORDER))]
    pairs.sort(key=lambda x: x[1], reverse=True)

    print(f"device: {device}")
    print(f"ckpt: {ckpt}")
    print(f"input: {image_file}")
    print("topk:")
    for cls, p in pairs[: max(1, min(topk, len(pairs)))]:
        print(f"  {cls}: {p:.6f}")
