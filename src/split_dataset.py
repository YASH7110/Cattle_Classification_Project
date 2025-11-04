# src/split_dataset.py
import os, zipfile, random, shutil
from pathlib import Path

def unzip_and_split(zip_path="data/balanced.zip", output_dir="dataset",
                    train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, seed=42):
    random.seed(seed)
    tmp_dir = "tmp_balanced"
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
    os.makedirs(tmp_dir, exist_ok=True)

    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(tmp_dir)

    # find directory that contains breed folders (either tmp_balanced/* or tmp_balanced itself)
    possible = [os.path.join(tmp_dir, p) for p in os.listdir(tmp_dir)]
    root_dir = None
    # if zip had direct breed folders (tmp_balanced contains breeds), use tmp_dir
    if any(Path(os.path.join(tmp_dir, p)).is_file() for p in os.listdir(tmp_dir))==False and len(os.listdir(tmp_dir))>0:
        # check if entries are directories with images
        if all(os.path.isdir(os.path.join(tmp_dir, p)) for p in os.listdir(tmp_dir)):
            root_dir = tmp_dir
    if root_dir is None:
        # fallback to first subdir
        for p in possible:
            if os.path.isdir(p):
                root_dir = p
                break
    if root_dir is None:
        raise RuntimeError("Couldn't find extracted folder structure")

    print("Using root_dir:", root_dir)

    os.makedirs(output_dir, exist_ok=True)
    for split in ["train","val","test"]:
        os.makedirs(os.path.join(output_dir, split), exist_ok=True)

    allowed_ext = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")
    classes = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
    print(f"Found {len(classes)} classes")

    for cls in classes:
        src_cls_dir = os.path.join(root_dir, cls)
        imgs = [f for f in os.listdir(src_cls_dir) if f.lower().endswith(allowed_ext)]
        random.shuffle(imgs)
        n = len(imgs)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        splits = {
            "train": imgs[:n_train],
            "val": imgs[n_train:n_train+n_val],
            "test": imgs[n_train+n_val:]
        }
        for split, files in splits.items():
            dst = os.path.join(output_dir, split, cls)
            os.makedirs(dst, exist_ok=True)
            for f in files:
                shutil.copy2(os.path.join(src_cls_dir, f), os.path.join(dst, f))

    print(f"✅ Dataset prepared in {output_dir}")

if __name__ == "__main__":
    unzip_and_split()
