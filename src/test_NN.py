import copy
import config

from dataset import ECGDataset

# Load the PTB-XL configuration
cfg = config.update_config_dict(
    copy.deepcopy(config.cfg),
    config.task_cfg["ptbxl"]
)

# Disable normalization for this preliminary loading test
cfg["dataloader"]["normalize_x"] = False

# Load training and validation datasets
train_dataset = ECGDataset(
    cfg["dataloader"],
    split="train"
)

valid_dataset = ECGDataset(
    cfg["dataloader"],
    split="valid"
)

# Retrieve one training ECG
x, y = train_dataset[0]

print("\nDATASET TEST")
print("Training records:", len(train_dataset))
print("Validation records:", len(valid_dataset))
print("Waveform shape:", x.shape)
print("Waveform dtype:", x.dtype)
print("Label shape:", y.shape)
print("Diagnostic labels:", y)

assert tuple(x.shape) == (12, 2500)
assert tuple(y.shape) == (5,)

print("\nDataset test passed!")





import torch

from model import ECGModel

# Select GPU if available
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Initialize the neural network
model = ECGModel(
    cfg["model"],
    num_input_channels=12,
    num_outputs=5,
    binary=True
).to(device)

# Prepare one ECG for the model
x = x.unsqueeze(0).to(device)
y = y.unsqueeze(0).to(device)

# Perform forward propagation
model.eval()

with torch.no_grad():
    logits = model(x)
    probabilities = torch.sigmoid(logits)
    loss = model.loss(logits, y)

print("\nMODEL TEST")
print("Device:", device)
print("Input shape:", x.shape)
print("Output shape:", logits.shape)
print("Actual labels:", y)
print("Prediction scores:", probabilities)
print("Loss:", loss.item())

assert tuple(logits.shape) == (1, 5)

print("\nModel test passed!")