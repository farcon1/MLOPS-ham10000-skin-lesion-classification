from __future__ import annotations

from pathlib import Path
from typing import Any, List, Sequence

import pytorch_lightning as pl
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint

from skin_lesion_classifier.data.datamodule import HAM10000DataModule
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


def _build_datamodule(cfg: DictConfig, project_root: Path) -> HAM10000DataModule:
    dm_cfg = cfg.datamodule

    data_dir = str((project_root / str(dm_cfg.data_dir)).resolve())
    index_csv_path = str((project_root / str(dm_cfg.index_csv_path)).resolve())
    splits_json_path = str((project_root / str(dm_cfg.splits_json_path)).resolve())

    split_cfg = OmegaConf.to_container(dm_cfg.split, resolve=True)
    limit_cfg = OmegaConf.to_container(dm_cfg.limit, resolve=True)

    return HAM10000DataModule(
        data_dir=data_dir,
        index_csv_path=index_csv_path,
        splits_json_path=splits_json_path,
        hf_dataset_id=str(dm_cfg.hf_dataset_id),
        image_size=int(dm_cfg.image_size),
        batch_size=int(dm_cfg.batch_size),
        num_workers=int(dm_cfg.num_workers),
        split=split_cfg,
        limit=limit_cfg,
    )


def _build_logger(cfg: DictConfig) -> Any:
    if "logger" not in cfg or cfg.logger is None:
        return None
    logger_cfg = cfg.logger
    if isinstance(logger_cfg, DictConfig) and "_target_" in logger_cfg:
        return instantiate(logger_cfg)

    logger_type = str(logger_cfg.get("type", "")).lower()
    if logger_type == "mlflow":
        from pytorch_lightning.loggers import MLFlowLogger

        return MLFlowLogger(
            experiment_name=str(logger_cfg.experiment_name),
            tracking_uri=str(logger_cfg.tracking_uri),
        )

    return None


def _build_callbacks(cfg: DictConfig, project_root: Path) -> list[Any]:
    callbacks: list[Any] = []

    cb_cfg = cfg.get("callbacks", None)
    if cb_cfg is None:
        return callbacks

    ckpt_dir = project_root / "outputs" / "checkpoints"
    run_cfg = cfg.get("run", None)
    if run_cfg is not None:
        ckpt_dir = (project_root / str(run_cfg.get("ckpt_dir", "outputs/checkpoints"))).resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mc_cfg = cb_cfg.get("model_checkpoint", None)
    if mc_cfg is not None:
        callbacks.append(
            ModelCheckpoint(
                dirpath=str(ckpt_dir),
                monitor=str(mc_cfg.get("monitor", "val_macro_f1")),
                mode=str(mc_cfg.get("mode", "max")),
                save_top_k=int(mc_cfg.get("save_top_k", 1)),
                filename=str(mc_cfg.get("filename", "best-{epoch}-{val_macro_f1:.4f}")),
                auto_insert_metric_name=False,
            )
        )
    lr_cfg = cb_cfg.get("lr_monitor", None)
    if lr_cfg is not None:
        callbacks.append(
            LearningRateMonitor(
                logging_interval=str(lr_cfg.get("logging_interval", "epoch")),
            )
        )

    return callbacks


def _build_model(cfg: DictConfig) -> SkinLesionLitModule:
    model_cfg = cfg.model

    backbone = str(model_cfg.backbone)
    pretrained = bool(model_cfg.pretrained)
    num_classes = int(model_cfg.num_classes)

    optimizer_cfg = OmegaConf.to_container(model_cfg.optimizer, resolve=True)
    schedule_cfg = OmegaConf.to_container(model_cfg.schedule, resolve=True)
    freeze_cfg = OmegaConf.to_container(model_cfg.freeze, resolve=True)

    return SkinLesionLitModule(
        backbone=backbone,
        pretrained=pretrained,
        num_classes=num_classes,
        optimizer=optimizer_cfg,
        schedule=schedule_cfg,
        freeze=freeze_cfg,
    )


def train_main(*overrides: str, config_name: str = "train") -> None:
    project_root = _project_root()
    dvc_repro_get_data(project_root)
    overrides_list: List[str] = _normalize_overrides(overrides)
    with initialize_config_dir(version_base=None, config_dir=str(_configs_dir())):
        cfg: DictConfig = compose(config_name=config_name, overrides=overrides_list)
    seed_value = int(cfg.get("seed", 42))
    pl.seed_everything(seed_value, workers=True)

    deterministic = bool(cfg.trainer.get("deterministic", False))
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.use_deterministic_algorithms(False)

    accelerator = str(cfg.trainer.get("accelerator", "auto"))
    devices = int(cfg.trainer.get("devices", 1))
    if accelerator in {"gpu", "cuda"} and torch.cuda.is_available() and devices >= 1:
        torch.set_float32_matmul_precision("medium")

    output_dir = (project_root / "outputs").resolve()
    run_cfg = cfg.get("run", None)
    if run_cfg is not None:
        output_dir = (project_root / str(run_cfg.get("output_dir", "outputs"))).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    datamodule = _build_datamodule(cfg, project_root)

    model = _build_model(cfg)
    datamodule.setup("fit")
    if getattr(datamodule, "class_weights", None) is not None:
        model.set_class_weights(datamodule.class_weights)

    logger = _build_logger(cfg)

    callbacks = _build_callbacks(cfg, project_root)

    trainer_kwargs = OmegaConf.to_container(cfg.trainer, resolve=True)
    trainer_kwargs["default_root_dir"] = str(output_dir)

    trainer = pl.Trainer(
        **trainer_kwargs,
        logger=logger,
        callbacks=callbacks,
    )
    trainer.fit(model=model, datamodule=datamodule)
