import ast
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm


# Project directory
ROOT = Path(__file__).resolve().parent.parent

# Automatically locate PTB-XL
databases = list(
    (ROOT / "ptb-xl").rglob("ptbxl_database.csv")
)

if len(databases) != 1:
    raise RuntimeError(
        f"Expected one PTB-XL database, found {len(databases)}"
    )

DATA_PATH = databases[0].parent

# Output directories
OUTPUT_PATH = ROOT / "processed_data"
WAVEFORM_PATH = OUTPUT_PATH / "waveforms"

WAVEFORM_PATH.mkdir(parents=True, exist_ok=True)

# Diagnostic categories
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

# Load PTB-XL metadata
df = pd.read_csv(DATA_PATH / "ptbxl_database.csv")

statements = pd.read_csv(
    DATA_PATH / "scp_statements.csv",
    index_col=0
)

diagnostic = statements[statements["diagnostic"] == 1]


def get_diagnostic_classes(codes):

    codes = ast.literal_eval(codes)

    return {
        diagnostic.loc[code, "diagnostic_class"]
        for code in codes
        if code in diagnostic.index
    }


records = []

# Convert each ECG into a NumPy file
for _, row in tqdm(
    df.iterrows(),
    total=len(df),
    desc="Converting ECGs"
):

    classes = get_diagnostic_classes(row["scp_codes"])

    # Skip records without a known diagnostic superclass
    if not any(name in classes for name in CLASSES):
        continue

    ecg_id = int(row["ecg_id"])
    fold = int(row["strat_fold"])

    filename = f"{ecg_id:05d}.npy"

    # Read original 500 Hz recording
    record = wfdb.rdrecord(
        str(DATA_PATH / row["filename_hr"])
    )

    waveform = np.asarray(
        record.p_signal,
        dtype=np.float32
    )

    # Verify waveform dimensions
    if waveform.shape != (5000, 12):
        raise ValueError(
            f"ECG {ecg_id}: Unexpected shape "
            f"{waveform.shape}"
        )

    # Save individual ECG waveform
    np.save(
        WAVEFORM_PATH / filename,
        waveform
    )

    # Assign dataset split
    if 1 <= fold <= 8:
        split = "train"
    elif fold == 9:
        split = "valid"
    elif fold == 10:
        split = "test"
    else:
        raise ValueError(f"Invalid fold: {fold}")

    # Create label entry
    entry = {
        "ecg_id": ecg_id,
        "patient_id": row["patient_id"],
        "deid_filename": filename,
        "strat_fold": fold,
        "split": split
    }

    # Encode diagnostic labels
    for name in CLASSES:
        entry[name] = int(name in classes)

    records.append(entry)


# Export the labels and dataset assignments
labels = pd.DataFrame(records)

labels.to_csv(
    OUTPUT_PATH / "labels.csv",
    index=False
)

print("\nConversion complete!")
print(f"Total ECGs: {len(labels)}")

print("\nDataset split:")
print(labels["split"].value_counts())

print("\nDiagnostic distribution:")
print(labels[CLASSES].sum())

print(f"\nSaved to: {OUTPUT_PATH}")