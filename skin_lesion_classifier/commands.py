from __future__ import annotations

import fire

from skin_lesion_classifier.cli_impl.download_data import download_data_main
from skin_lesion_classifier.cli_impl.infer import infer_main
from skin_lesion_classifier.cli_impl.train import train_main


def main() -> None:
    fire.Fire(
        {
            "train": train_main,
            "infer": infer_main,
            "download_data": download_data_main,
        }
    )


if __name__ == "__main__":
    main()
