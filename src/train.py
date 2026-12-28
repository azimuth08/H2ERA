
"""A trainer for ECG deep learning models."""

import os
import tqdm
import numpy as np
import pandas as pd
import torch

from dataset import ECGDataset
from sklearn.metrics import roc_auc_score


class Trainer:

    def __init__(
        self,
        cfg,
        device,
        model,
        optim,
        scheduler,
        datasets,
        dataloaders,
        output,
    ):
        self.cfg = cfg
        self.device = device
        self.model = model
        self.optim = optim
        self.scheduler = scheduler
        self.datasets = datasets
        self.dataloaders = dataloaders
        self.output = output

        os.makedirs(self.output, exist_ok=True)

    def train(self):

        n_epochs = self.cfg["optimizer"]["n_epochs"]

        epoch_resume, best_score = self.try_to_load()

        history = []

        for epoch in range(epoch_resume, n_epochs):

            print(f"\nEpoch {epoch + 1}/{n_epochs}")

            # Train using folds 1-8
            train_losses, _, _, train_score = self.run_epoch(
                "train"
            )

            # Validate using fold 9
            valid_losses, _, _, valid_score = self.run_epoch(
                "valid"
            )

            train_loss = np.mean(train_losses)
            valid_loss = np.mean(valid_losses)

            print(f"Training loss: {train_loss:.4f}")
            print(f"Training AUROC: {train_score:.4f}")

            print(f"Validation loss: {valid_loss:.4f}")
            print(f"Validation AUROC: {valid_score:.4f}")

            # Update learning rate
            if self.cfg["optimizer"]["reduce_on_plateau"]:
                self.scheduler.step(valid_loss)
            else:
                self.scheduler.step()

            current_lr = self.optim.param_groups[0]["lr"]

            print(f"Learning rate: {current_lr:.8f}")

            # Save training history
            history.append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_auc": train_score,
                "valid_loss": valid_loss,
                "valid_auc": valid_score,
                "learning_rate": current_lr,
            })

            history_path = os.path.join(
                self.output,
                "training_history.csv"
            )

            pd.DataFrame(history).to_csv(
                history_path,
                index=False
            )

            # Save the model checkpoint
            best_score = self.save_model(
                valid_losses,
                epoch,
                valid_score,
                best_score,
                save_all=self.cfg["optimizer"].get(
                    "save_all_checkpoints", False
                )
            )

            # Stop if the learning rate becomes too small
            if self.cfg["optimizer"]["reduce_on_plateau"]:

                minimum_lr = (
                    self.cfg["optimizer"]["lr"]
                    * self.cfg["optimizer"]["max_reduction"]
                )

                if current_lr < minimum_lr:

                    print("Training has plateaued.")

                    break

        # Load the best-performing model
        best_epoch, best_score = self.try_to_load(
            "best.pt"
        )

        print("\nTRAINING COMPLETE")

        print(f"Best epoch: {best_epoch}")
        print(f"Best validation AUROC: {best_score:.4f}")

        # Evaluate validation data only
        self.run_eval_on_split(
            "valid",
            report_performance=True
        )

        print("Fold 10 remains reserved for final testing.")

    def run_epoch(
        self,
        split,
        no_label=False,
        dataloader=None,
        training=None
    ):

        if dataloader is None:
            dataloader = self.dataloaders[split]

        if training is None:
            training = split == "train" and not no_label

        self.model.train(training)

        # Support CPU, GPU and multi-GPU execution
        model = (
            self.model.module
            if hasattr(self.model, "module")
            else self.model
        )

        losses = []
        ys = []
        yhs = []

        for D in tqdm.tqdm(dataloader):

            x = D[0].to(self.device)

            with torch.set_grad_enabled(training):

                # Forward propagation
                logits = self.model(x)

                if not no_label:

                    y = D[1].to(self.device)

                    # Calculate loss
                    loss = model.loss(logits, y)

                    if not torch.isfinite(loss):
                        raise ValueError(
                            "Non-finite loss detected"
                        )

                    if training:

                        self.optim.zero_grad()

                        # Backpropagation
                        loss.backward()

                        # Update model weights
                        self.optim.step()

                    losses.append(loss.item())

                    ys.extend(
                        y.detach().cpu().numpy()
                    )

                # Convert logits into prediction scores
                if model.binary:

                    predictions = torch.sigmoid(
                        logits
                    )

                else:

                    predictions = logits

                yhs.extend(
                    predictions.detach().cpu().numpy()
                )

        ys = np.array(ys)
        yhs = np.array(yhs)
        losses = np.array(losses)

        if no_label:

            score = 0.0

        elif model.binary:

            auc_scores = []

            for i in range(ys.shape[1]):

                # AUROC requires both positive
                # and negative examples
                if len(np.unique(ys[:, i])) == 2:

                    auc = roc_auc_score(
                        ys[:, i],
                        yhs[:, i]
                    )

                    auc_scores.append(auc)

            score = (
                float(np.mean(auc_scores))
                if auc_scores
                else float("nan")
            )

        else:

            score = model.score(
                ys,
                yhs,
                np.mean(losses)
            )

        return losses, ys, yhs, score

    def run_eval_on_split(
        self,
        split,
        report_performance=False
    ):

        print(f"\nRunning evaluation on {split}")

        losses, ys, yhs, score = self.run_epoch(
            split,
            training=False
        )

        labels = self.cfg["dataloader"]["label_keys"]

        results = pd.DataFrame({
            "fname": self.datasets[
                split
            ].filenames.to_numpy()
        })

        for i, label in enumerate(labels):

            results[f"{label}_actual"] = ys[:, i]

            results[f"{label}_predicted"] = yhs[:, i]

        results.to_csv(
            os.path.join(
                self.output,
                f"{split}_preds.csv"
            ),
            index=False
        )

        if report_performance:

            print(f"\n{split.upper()} RESULTS")

            print(f"Loss: {np.mean(losses):.4f}")

            print(f"Macro AUROC: {score:.4f}")

            for i, label in enumerate(labels):

                if len(np.unique(ys[:, i])) == 2:

                    auc = roc_auc_score(
                        ys[:, i],
                        yhs[:, i]
                    )

                    print(f"{label} AUROC: {auc:.4f}")

        return losses, ys, yhs, score

    def run_eval_on_all(self):

        dataset = ECGDataset(
            self.cfg["dataloader"],
            split="all",
            all_waveforms=True
        )

        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.cfg["optimizer"]["batch_size"],
            shuffle=False,
            num_workers=self.cfg["dataloader"][
                "n_dataloader_workers"
            ],
            pin_memory=self.device.type == "cuda",
            drop_last=False
        )

        print("Running inference on all waveforms")

        _, _, yhs, _ = self.run_epoch(
            "all",
            no_label=True,
            dataloader=dataloader,
            training=False
        )

        labels = self.cfg["dataloader"]["label_keys"]

        results = pd.DataFrame({
            "fname": dataset.filenames.to_numpy()
        })

        for i, label in enumerate(labels):

            results[f"{label}_predicted"] = yhs[:, i]

        results.to_csv(
            os.path.join(
                self.output,
                "all_waveforms_preds.csv"
            ),
            index=False
        )

    def try_to_load(
        self,
        name="checkpoint.pt",
        model_path=None
    ):

        if model_path is None:

            model_path = os.path.join(
                self.output,
                name
            )

        try:

            checkpoint = torch.load(
                model_path,
                map_location=self.device
            )

            self.model.load_state_dict(
                checkpoint["state_dict"]
            )

            self.optim.load_state_dict(
                checkpoint["opt_dict"]
            )

            self.scheduler.load_state_dict(
                checkpoint["scheduler_dict"]
            )

            epoch_resume = checkpoint["epoch"] + 1

            best_score = checkpoint["best_score"]

            print(
                f"Loaded checkpoint from epoch "
                f"{epoch_resume}"
            )

        except FileNotFoundError:

            if name == "best.pt":
                raise

            print("Starting training from scratch")

            epoch_resume = 0

            best_score = float("-inf")

        return epoch_resume, best_score

    def save_model(
        self,
        losses,
        epoch,
        score,
        best_score,
        save_all=False
    ):

        loss = float(np.mean(losses))

        is_best = False

        if np.isfinite(score) and score > best_score:

            best_score = float(score)

            is_best = True

        # Save normalization statistics for inference
        preprocessing = {}

        data_cfg = self.cfg["dataloader"]

        for key in ["x_mean", "x_std"]:

            if key in data_cfg:

                preprocessing[key] = np.asarray(
                    data_cfg[key]
                ).tolist()

        checkpoint = {
            "epoch": epoch,
            "state_dict": self.model.state_dict(),
            "best_score": best_score,
            "loss": loss,
            "opt_dict": self.optim.state_dict(),
            "scheduler_dict": self.scheduler.state_dict(),
            "preprocessing": preprocessing,
            "label_keys": data_cfg["label_keys"],
        }

        # Save latest checkpoint
        torch.save(
            checkpoint,
            os.path.join(
                self.output,
                "checkpoint.pt"
            )
        )

        # Save best-performing checkpoint
        if is_best:

            torch.save(
                checkpoint,
                os.path.join(
                    self.output,
                    "best.pt"
                )
            )

            print("New best model saved.")

        if save_all:

            torch.save(
                checkpoint,
                os.path.join(
                    self.output,
                    f"checkpoint_{epoch}.pt"
                )
            )

        return best_score


def optimizer_and_scheduler(cfg, model):

    if cfg["optimizer"] == "adam":

        optim = torch.optim.Adam(
            model.parameters(),
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"]
        )

    else:

        optim = torch.optim.SGD(
            model.parameters(),
            lr=cfg["lr"],
            momentum=0.9,
            weight_decay=cfg["weight_decay"]
        )

    if cfg["reduce_on_plateau"]:

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optim,
            patience=cfg["patience"]
        )

    else:

        scheduler = torch.optim.lr_scheduler.StepLR(
            optim,
            step_size=max(
                1,
                int(cfg["n_epochs"] / cfg["lr_plateaus"])
            )
        )

    return optim, scheduler
