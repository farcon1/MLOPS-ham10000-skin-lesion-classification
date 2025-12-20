# MLOPS-ham10000-skin-lesion-classification

Проект для классификации кожных поражений (HAM10000) с полноценным MLOps-пайплайном:

- управление окружением через Poetry
- получение/подготовка данных через DVC
- обучение модели через PyTorch Lightning
- логирование экспериментов через MLflow
- инференс через CLI

---

## Структура проекта

Ключевые элементы:

- `configs/` — Hydra-конфиги:

  - `train.yaml` — конфиг обучения
  - `infer.yaml` — конфиг инференса
  - `model/*.yaml` — конфиги моделей (например `efficientnet_b0`, `baseline_cnn`)
  - `datamodule/ham10000.yaml` — конфиг датамодуля (батч, image_size, сплиты и т.д.)
  - `logger/mlflow.yaml` — конфиг логгера MLflow

- `skin_lesion_classifier/` — исходники:

  - `commands.py` — CLI-роутер команд (train/infer/download_data)
  - `cli_impl/train.py` — реализация обучения
  - `cli_impl/infer.py` — реализация инференса
  - `cli_impl/download_data.py` — скачивание/индексация данных
  - `data/datamodule.py` — LightningDataModule `HAM10000DataModule`
  - `data/dvc_manager.py` — вызовы DVC стадий из кода
  - `models/lit_module.py` — LightningModule `SkinLesionLitModule`

- `dvc.yaml`, `dvc.lock` — DVC пайплайн
- `mlruns/`, `mlflow.db` — хранилище MLflow (локально)
- `outputs/checkpoints/` — чекпоинты лучших моделей
- `data/ham10000/...` — датасет и артефакты индексации:
  - `data/ham10000/images/*.jpg`
  - `data/ham10000_index.csv`
  - `data/ham10000_splits.json`

---

## Требования

### Python

- Python: `>=3.10,<3.13`

### Зависимости в системе

- Git
- Poetry
- (опционально) CUDA + драйвер NVIDIA (для обучения на GPU)

---

## Команды для настройки и запуска проекта

### Установка poetry

```powershell
poetry install
```

### Проверка качества кода

```powershell
poetry run pre-commit run -a
poetry run black --check .
poetry run isort --check-only .
poetry run flake8
```

### Проверка DVC

```powershell
poetry run dvc status
poetry run dvc repro get_data -f
```

### Запуск MLflow

```powershell
poetry run mlflow ui --backend-store-uri "sqlite:///mlflow.db" --host 127.0.0.1 --port 8080
```

### Smoke-тест обучения на CPU

```powershell
poetry run python -m skin_lesion_classifier.commands train trainer.accelerator=cpu trainer.devices=1
```

### Обучение на GPU

```powershell
poetry run python -m skin_lesion_classifier.commands train trainer.accelerator=gpu trainer.devices=1
```

### Обучение baseline_cnn

```powershell
poetry run python -m skin_lesion_classifier.commands train model=baseline_cnn trainer.accelerator=gpu trainer.devices=1
```

### Чекпоинты

```powershell
poetry run python -c "from pathlib import Path; p=Path('outputs/checkpoints'); print('exists:', p.exists()); print('ckpt_files:', [x.name for x in p.glob('*.ckpt')])"
```

### Inference на одном изображении (CPU)

```powershell
poetry run python -m skin_lesion_classifier.commands infer `
  infer.ckpt_path="outputs/checkpoints/best-epoch=1-val_macro_f1=0.3943.ckpt" `
  infer.image_path="data/ham10000/images/00016.jpg" `
  +trainer.accelerator=cpu +trainer.devices=1
```

### Inference на одном изображении (GPU)

```powershell
poetry run python -m skin_lesion_classifier.commands infer `
  infer.ckpt_path="outputs/checkpoints/best-epoch=1-val_macro_f1=0.3943.ckpt" `
  infer.image_path="data/ham10000/images/00016.jpg" `
  +trainer.accelerator=gpu +trainer.devices=1
```

### Полный прогон DVC-пайплайна

```powershell
poetry run dvc repro -f
```
