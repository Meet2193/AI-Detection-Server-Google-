# create_dataset_v2.py
import os
import shutil
from sklearn.model_selection import train_test_split
from glob import glob
import numpy as np

# Seed for reproducibility
SEED = 42
np.random.seed(SEED)

# Define paths
OLD_DATA_DIR = "dataset/train"  # Original data is in dataset/train
NEW_DATA_DIR = "dataset_v2"

# Define new structure
train_dir = os.path.join(NEW_DATA_DIR, "train")
val_dir = os.path.join(NEW_DATA_DIR, "val")
test_dir = os.path.join(NEW_DATA_DIR, "test")

# Clean up previous version if it exists
if os.path.exists(NEW_DATA_DIR):
    shutil.rmtree(NEW_DATA_DIR)

# Create directories
for d in [train_dir, val_dir, test_dir]:
    os.makedirs(os.path.join(d, "Real"), exist_ok=True)
    os.makedirs(os.path.join(d, "ai_generated"), exist_ok=True)

print(f"Created new directory structure at '{NEW_DATA_DIR}'")

def get_files_and_labels(data_dir):
    real_files = glob(os.path.join(data_dir, "Real", "*"))
    ai_files = glob(os.path.join(data_dir, "ai_generated", "*"))

    files = real_files + ai_files
    labels = ["Real"] * len(real_files) + ["ai_generated"] * len(ai_files)

    return files, labels

# Get all file paths and labels
all_files, all_labels = get_files_and_labels(OLD_DATA_DIR)
print(f"Found {len(all_files)} total images in the original dataset.")

# First split: 70% for train, 30% for temp (val + test)
train_files, temp_files, train_labels, temp_labels = train_test_split(
    all_files, all_labels, test_size=0.3, random_state=SEED, stratify=all_labels
)

# Second split: 50% of temp for val, 50% for test (gives 15% val, 15% test of total)
val_files, test_files, val_labels, test_labels = train_test_split(
    temp_files, temp_labels, test_size=0.5, random_state=SEED, stratify=temp_labels
)

print(f"Train set size: {len(train_files)}")
print(f"Validation set size: {len(val_files)}")
print(f"Test set size: {len(test_files)}")

def copy_files(files, labels, dest_dir):
    for f, l in zip(files, labels):
        dest_path = os.path.join(dest_dir, l, os.path.basename(f))
        shutil.copy(f, dest_path)

# Copy files to the new structure
copy_files(train_files, train_labels, train_dir)
copy_files(val_files, val_labels, val_dir)
copy_files(test_files, test_labels, test_dir)

print("\nDataset V2 created successfully!")
print("File distribution:")
print(f" - Train/Real: {len(os.listdir(os.path.join(train_dir, 'Real')))}")
print(f" - Train/AI: {len(os.listdir(os.path.join(train_dir, 'ai_generated')))}")
print(f" - Val/Real: {len(os.listdir(os.path.join(val_dir, 'Real')))}")
print(f" - Val/AI: {len(os.listdir(os.path.join(val_dir, 'ai_generated')))}")
print(f" - Test/Real: {len(os.listdir(os.path.join(test_dir, 'Real')))}")
print(f" - Test/AI: {len(os.listdir(os.path.join(test_dir, 'ai_generated')))}")
