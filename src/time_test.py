
import time
import copy

import torch
import config

from dataset import ECGDataset
from model import ECGModel
from torch.utils.data import DataLoader


# Benchmark settings
BATCH_SIZE = 16
BENCHMARK_BATCHES = 10
EPOCHS = 20

# Select CPU or GPU
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Device: {device}")

if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Load configuration
cfg = config.update_config_dict(
    copy.deepcopy(config.cfg),
    config.task_cfg["ptbxl"]
)

# Disable normalization for the timing benchmark
cfg["dataloader"]["normalize_x"] = False
cfg["dataloader"]["n_dataloader_workers"] = 0

# Load training and validation datasets
train_dataset = ECGDataset(
    cfg["dataloader"],
    split="train"
)

valid_dataset = ECGDataset(
    cfg["dataloader"],
    split="valid"
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    drop_last=True
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# Initialize the neural network
model = ECGModel(
    cfg["model"],
    num_input_channels=12,
    num_outputs=5,
    binary=True
).to(device)

# Initialize optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


def synchronize():

    if device.type == "cuda":
        torch.cuda.synchronize()


def benchmark(loader, training):

    model.train(training)

    iterator = iter(loader)

    times = []

    # First batch is used as a warm-up
    for i in range(BENCHMARK_BATCHES + 1):

        synchronize()

        start = time.perf_counter()

        x, y = next(iterator)

        x = x.to(device)
        y = y.to(device)

        with torch.set_grad_enabled(training):

            predictions = model(x)

            loss = model.loss(predictions, y)

            if training:

                optimizer.zero_grad()

                loss.backward()

                optimizer.step()

        synchronize()

        elapsed = time.perf_counter() - start

        if i > 0:

            times.append(elapsed)

            print(
                f"Batch {i}/{BENCHMARK_BATCHES}: "
                f"{elapsed:.3f} seconds"
            )

    return sum(times) / len(times)


def format_time(seconds):

    hours = int(seconds // 3600)

    minutes = int((seconds % 3600) // 60)

    remaining = int(seconds % 60)

    return (
        f"{hours} hours, "
        f"{minutes} minutes, "
        f"{remaining} seconds"
    )


print("\nBENCHMARKING TRAINING")

train_batch_time = benchmark(
    train_loader,
    training=True
)

print("\nBENCHMARKING VALIDATION")

valid_batch_time = benchmark(
    valid_loader,
    training=False
)

# Estimate time for the complete dataset
train_epoch_time = (
    len(train_loader) * train_batch_time
)

valid_epoch_time = (
    len(valid_loader) * valid_batch_time
)

total_epoch_time = (
    train_epoch_time + valid_epoch_time
)

print("\n" + "=" * 50)

print("TRAINING TIME ESTIMATION")

print("=" * 50)

print(f"Device: {device}")
print(f"Batch size: {BATCH_SIZE}")

print(f"Training records: {len(train_dataset)}")
print(f"Validation records: {len(valid_dataset)}")

print(f"Training batches: {len(train_loader)}")
print(f"Validation batches: {len(valid_loader)}")

print(
    f"\nAverage training batch time: "
    f"{train_batch_time:.3f} seconds"
)

print(
    f"Average validation batch time: "
    f"{valid_batch_time:.3f} seconds"
)

print(
    f"\nTraining time per epoch: "
    f"{format_time(train_epoch_time)}"
)

print(
    f"Validation time per epoch: "
    f"{format_time(valid_epoch_time)}"
)

print(
    f"Combined time per epoch: "
    f"{format_time(total_epoch_time)}"
)

print("\nESTIMATED TOTAL TRAINING TIME")

for epochs in [1, 5, 10, 20, 50, 100]:

    estimated_time = total_epoch_time * epochs

    print(
        f"{epochs:3d} epochs: "
        f"{format_time(estimated_time)}"
    )

print(
    f"\nEstimated time for {EPOCHS} epochs: "
    f"{format_time(total_epoch_time * EPOCHS)}"
)

print("=" * 50)
