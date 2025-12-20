from __future__ import annotations

CLASS_ORDER = ["NV", "MEL", "BKL", "DF", "VASC", "AKIEC", "BCC"]

LABEL_ALIASES = {
    "nv": "NV",
    "mel": "MEL",
    "bkl": "BKL",
    "df": "DF",
    "vasc": "VASC",
    "akiec": "AKIEC",
    "bcc": "BCC",
}

CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_ORDER)}
INDEX_TO_CLASS = {idx: name for name, idx in CLASS_TO_INDEX.items()}
