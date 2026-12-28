
"""Main entry point for ECG model training and evaluation."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch

import config

from dataset import ECGDataset
from train import Trainer, optimizer_and_scheduler
from model import ECGModel


def ecg(
    mode="train",
    task="ptbxl",
    epochs=20,
    batch_size=16,
    smoke=False
):

    # Reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    # Load base configuration
    cfg = config.update_config_dict(
        copy.deepcopy(config.cfg),
        config.task_cfg[task]
    )

    # Override training settings
    cfg["optimizer"]["n_epochs"] = epochs
    cfg["optimizer"]["batch_size"] = batch_size

    # Windows and Colab compatibility
    cfg["dataloader"]["n_dataloader_workers"] = 0

    # Select CPU or GPU
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nDevice: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Create output directory
    run_name = f"{task}_smoke" if smoke else task

    output = (
        Path(cfg["optimizer"]["save_path"])
        / run_name
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    # Preliminary training configuration
    if smoke:

        if mode != "train":
            raise ValueError(
                "Smoke mode is for training only."
            )

        cfg["optimizer"]["n_epochs"] = 1

        print("\nRunning preliminary training test")

    datasets = {}

    # TRAINING MODE
    if mode == "train":

        print("\nLoading training dataset")

        # Initially disable normalization so that
        # statistics can be calculated after subsetting
        data_cfg = copy.deepcopy(cfg["dataloader"])

        normalize = data_cfg["normalize_x"]

        data_cfg["normalize_x"] = False

        train_dataset = ECGDataset(
            data_cfg,
            split="train"
        )

        # Use a small subset for preliminary testing
        if smoke:

            train_dataset.filelist = (
                train_dataset.filelist.sample(
                    n=min(32, len(train_dataset)),
                    random_state=42
                )
                .reset_index(drop=True)
            )

            train_dataset.filenames = (
                train_dataset.filelist[
                    data_cfg["filekey"]
                ]
            )

        # Calculate normalization from training data only
        train_dataset.cfg["normalize_x"] = normalize

        if normalize:

            train_dataset.get_mean_and_std()

            cfg["dataloader"]["x_mean"] = (
                train_dataset.cfg["x_mean"]
            )

            cfg["dataloader"]["x_std"] = (
                train_dataset.cfg["x_std"]
            )

        datasets["train"] = train_dataset

        print("\nLoading validation dataset")

        # Validation uses training normalization statistics
        valid_dataset = ECGDataset(
            copy.deepcopy(cfg["dataloader"]),
            split="valid"
        )

        if smoke:

            valid_dataset.filelist = (
                valid_dataset.filelist.sample(
                    n=min(16, len(valid_dataset)),
                    random_state=42
                )
                .reset_index(drop=True)
            )

            valid_dataset.filenames = (
                valid_dataset.filelist[
                    cfg["dataloader"]["filekey"]
                ]
            )

        datasets["valid"] = valid_dataset

    # FINAL TESTING MODE
    elif mode == "eval":

        checkpoint_path = output / "best.pt"

        if not checkpoint_path.exists():

            raise FileNotFoundError(
                f"Trained model not found: {checkpoint_path}"
            )

        # Load the trained normalization statistics
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device
        )

        preprocessing = checkpoint.get(
            "preprocessing", {}
        )

        if cfg["dataloader"]["normalize_x"]:

            for key in ["x_mean", "x_std"]:

                if key not in preprocessing:

                    raise ValueError(
                        f"Checkpoint is missing {key}"
                    )

                cfg["dataloader"][key] = np.array(
                    preprocessing[key],
                    dtype=np.float32
                )

        print("\nLoading final testing dataset")

        # Fold 10 is loaded only in evaluation mode
        datasets["test"] = ECGDataset(
            copy.deepcopy(cfg["dataloader"]),
            split="test"
        )

    else:

        raise ValueError(
            "Mode must be 'train' or 'eval'"
        )

    # Create PyTorch DataLoaders
    dataloaders = {}

    for split, dataset in datasets.items():

        dataloaders[split] = (
            torch.utils.data.DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=(split == "train"),
                num_workers=cfg["dataloader"][
                    "n_dataloader_workers"
                ],
                drop_last=(split == "train"),
                pin_memory=(device.type == "cuda")
            )
        )

        print(
            f"{split.capitalize()} records: "
            f"{len(dataset)}"
        )

    # Initialize the existing SEER neural network
    model = ECGModel(
        cfg["model"],
        num_input_channels=12,
        num_outputs=len(
            cfg["dataloader"]["label_keys"]
        ),
        binary=cfg["dataloader"]["binary"]
    ).float()

    model.to(device)

    # Initialize the optimizer and scheduler
    optim, scheduler = optimizer_and_scheduler(
        cfg["optimizer"],
        model
    )

    # Connect everything to the trainer
    trainer = Trainer(
        cfg=cfg,
        device=device,
        model=model,
        optim=optim,
        scheduler=scheduler,
        datasets=datasets,
        dataloaders=dataloaders,
        output=str(output)
    )

    # Execute the selected mode
    if mode == "train":

        print("\nStarting model training")

        trainer.train()

    elif mode == "eval":

        print("\nLoading best-performing model")

        trainer.try_to_load("best.pt")

        print("\nFINAL TESTING: FOLD 10")

        trainer.run_eval_on_split(
            "test",
            report_performance=True
        )

    print(f"\nResults saved to: {output}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="H2ERA ECG training pipeline"
    )

    parser.add_argument(
        "--mode",
        choices=["train", "eval"],
        default="train"
    )

    parser.add_argument(
        "--task",
        default="ptbxl"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=20
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16
    )

    parser.add_argument(
        "--smoke",
        action="store_true"
    )

    args = parser.parse_args()

    ecg(
        mode=args.mode,
        task=args.task,
        epochs=args.epochs,
        batch_size=args.batch_size,
        smoke=args.smoke
    )
