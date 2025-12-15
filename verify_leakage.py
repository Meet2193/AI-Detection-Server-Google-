import os
import hashlib

def get_hashes(folder):
    hashes = set()
    files = []
    for root, _, filenames in os.walk(folder):
        for f in filenames:
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                path = os.path.join(root, f)
                try:
                    with open(path, 'rb') as file:
                        file_hash = hashlib.md5(file.read()).hexdigest()
                    hashes.add(file_hash)
                    files.append(path)
                except:
                    pass
    return hashes, len(files)

print("Checking Train/Test Overlap...")
train_hashes, train_count = get_hashes("dataset/train")
test_hashes, test_count = get_hashes("dataset/test")

intersection = train_hashes.intersection(test_hashes)
print(f"Train Images: {train_count}")
print(f"Test Images: {test_count}")
print(f"Overlap (Identical Files): {len(intersection)}")

if len(intersection) > 0:
    print("WARNING: Data Leakage Detected!")
    print(f"Leakage Rate: {len(intersection)/test_count:.2%}")
else:
    print("No direct file overlap detected.")
