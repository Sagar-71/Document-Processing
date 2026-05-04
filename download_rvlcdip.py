"""Download specific classes from RVL-CDIP via HuggingFace."""
from datasets import load_dataset
from pathlib import Path
from PIL import Image
import random

# Classes we want (label_id: name)
# 0=letter, 1=form, 14=memo
TARGET_CLASSES = {0: 'letters', 1: 'forms', 14: 'memos'}
IMAGES_PER_CLASS = 500

output_base = Path('data/raw')

print("Loading RVL-CDIP from HuggingFace (streams, doesn't download full 38GB)...")
dataset = load_dataset('aharley/rvl_cdip', split='train', streaming=True)

# Collect images per class
collected = {label: [] for label in TARGET_CLASSES}
counts = {label: 0 for label in TARGET_CLASSES}

print("Scanning for target classes...")
for example in dataset:
    label = example['label']
    
    if label in TARGET_CLASSES and counts[label] < IMAGES_PER_CLASS:
        collected[label].append(example['image'])
        counts[label] += 1
        
        total = sum(counts.values())
        if total % 100 == 0:
            print(f"  Collected {total}/{IMAGES_PER_CLASS * len(TARGET_CLASSES)} images... {counts}")
    
    # Stop when we have enough
    if all(c >= IMAGES_PER_CLASS for c in counts.values()):
        break

# Save images
for label, folder_name in TARGET_CLASSES.items():
    folder = output_base / folder_name
    folder.mkdir(parents=True, exist_ok=True)
    
    for i, img in enumerate(collected[label]):
        # Convert to RGB if grayscale
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img.save(folder / f'{folder_name}_{i:04d}.jpg', 'JPEG', quality=90)
    
    print(f"Saved {len(collected[label])} images to {folder}")

print("\nDone! New classes added.")