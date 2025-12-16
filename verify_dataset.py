"""
verify_dataset.py - Dataset Quality and Leakage Verification

Checks for:
1. Data leakage (duplicate images across splits)
2. Class balance
3. Image integrity (corrupted files)
4. Dataset statistics

Usage:
    python verify_dataset.py
"""

import os
import hashlib
from collections import defaultdict
from PIL import Image
from tqdm import tqdm
import json


def compute_image_hash(image_path):
    """Compute MD5 hash of image file."""
    try:
        with open(image_path, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    except Exception as e:
        print(f"Error hashing {image_path}: {e}")
        return None


def verify_image_integrity(image_path):
    """Check if image can be opened and is valid."""
    try:
        with Image.open(image_path) as img:
            img.verify()
        return True, None
    except Exception as e:
        return False, str(e)


def scan_directory(directory):
    """Scan directory and return image paths and stats."""
    image_paths = []
    class_counts = defaultdict(int)
    
    for class_name in os.listdir(directory):
        class_dir = os.path.join(directory, class_name)
        if not os.path.isdir(class_dir):
            continue
        
        for fname in os.listdir(class_dir):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.webp', '.bmp')):
                image_paths.append(os.path.join(class_dir, fname))
                class_counts[class_name] += 1
    
    return image_paths, class_counts


def main():
    print("="*60)
    print("Dataset Verification Tool")
    print("="*60)
    
    # Directories to check
    data_dirs = {
        'train': 'dataset/train',
        'val': 'dataset/val',
        'test': 'dataset/test'
    }
    
    all_hashes = defaultdict(list)
    all_stats = {}
    corrupted_files = []
    
    # Scan each directory
    for split_name, directory in data_dirs.items():
        if not os.path.exists(directory):
            print(f"\n⚠️  Directory not found: {directory}")
            continue
        
        print(f"\n📁 Scanning {split_name} directory: {directory}")
        
        image_paths, class_counts = scan_directory(directory)
        
        print(f"   Total images: {len(image_paths)}")
        print(f"   Classes: {dict(class_counts)}")
        
        # Check integrity and compute hashes
        print(f"   Verifying image integrity...")
        for path in tqdm(image_paths, desc=f"   {split_name}"):
            # Check integrity
            is_valid, error = verify_image_integrity(path)
            if not is_valid:
                corrupted_files.append((path, error))
                continue
            
            # Compute hash
            img_hash = compute_image_hash(path)
            if img_hash:
                all_hashes[img_hash].append((split_name, path))
        
        all_stats[split_name] = {
            'total': len(image_paths),
            'classes': dict(class_counts)
        }
    
    # Report results
    print("\n" + "="*60)
    print("VERIFICATION RESULTS")
    print("="*60)
    
    # 1. Corrupted files
    print(f"\n1️⃣  Corrupted Files: {len(corrupted_files)}")
    if corrupted_files:
        print("   ❌ Found corrupted files:")
        for path, error in corrupted_files[:10]:  # Show first 10
            print(f"      - {path}")
            print(f"        Error: {error}")
        if len(corrupted_files) > 10:
            print(f"      ... and {len(corrupted_files) - 10} more")
    else:
        print("   ✅ All images are valid")
    
    # 2. Data leakage
    duplicates = {h: paths for h, paths in all_hashes.items() if len(paths) > 1}
    print(f"\n2️⃣  Data Leakage Check: {len(duplicates)} duplicate images found")
    
    if duplicates:
        print("   ❌ Found duplicates across splits:")
        for img_hash, paths in list(duplicates.items())[:5]:  # Show first 5
            print(f"      Hash: {img_hash}")
            for split, path in paths:
                print(f"         - [{split}] {path}")
        if len(duplicates) > 5:
            print(f"      ... and {len(duplicates) - 5} more duplicate groups")
    else:
        print("   ✅ No duplicates found across splits")
    
    # 3. Class balance
    print(f"\n3️⃣  Class Balance:")
    for split_name, stats in all_stats.items():
        print(f"   {split_name}:")
        total = stats['total']
        for class_name, count in stats['classes'].items():
            percentage = (count / total * 100) if total > 0 else 0
            print(f"      - {class_name}: {count} ({percentage:.1f}%)")
        
        # Check if balanced
        if len(stats['classes']) == 2:
            counts = list(stats['classes'].values())
            ratio = min(counts) / max(counts) if max(counts) > 0 else 0
            if ratio >= 0.9:
                print(f"      ✅ Well balanced (ratio: {ratio:.2f})")
            elif ratio >= 0.7:
                print(f"      ⚠️  Slightly imbalanced (ratio: {ratio:.2f})")
            else:
                print(f"      ❌ Imbalanced (ratio: {ratio:.2f})")
    
    # 4. Overall statistics
    print(f"\n4️⃣  Overall Statistics:")
    total_images = sum(s['total'] for s in all_stats.values())
    print(f"   Total images across all splits: {total_images}")
    print(f"   Unique images: {len(all_hashes)}")
    
    # Save report
    report = {
        'timestamp': __import__('datetime').datetime.now().isoformat(),
        'statistics': all_stats,
        'corrupted_files': len(corrupted_files),
        'duplicates': len(duplicates),
        'total_images': total_images,
        'unique_images': len(all_hashes)
    }
    
    report_path = 'dataset_verification_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n📄 Report saved to: {report_path}")
    
    # Final verdict
    print("\n" + "="*60)
    if not corrupted_files and not duplicates:
        print("✅ DATASET VERIFICATION PASSED")
        print("   Safe to proceed with training")
    else:
        print("⚠️  DATASET VERIFICATION ISSUES FOUND")
        if corrupted_files:
            print(f"   - {len(corrupted_files)} corrupted files need to be removed")
        if duplicates:
            print(f"   - {len(duplicates)} duplicate images found (potential data leakage)")
        print("   Please fix these issues before training")
    print("="*60)


if __name__ == "__main__":
    main()
