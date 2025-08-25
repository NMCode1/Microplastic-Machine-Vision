import os
import random
import shutil

# Set paths
base_path = "../dataset"
img_path = os.path.join(base_path, "images")
lbl_path = os.path.join(base_path, "labels")

train_img = os.path.join(base_path, "images/train")
val_img = os.path.join(base_path, "images/val")
train_lbl = os.path.join(base_path, "labels/train")
val_lbl = os.path.join(base_path, "labels/val")

# Create folders if they don't exist
for folder in [train_img, val_img, train_lbl, val_lbl]:
    os.makedirs(folder, exist_ok=True)

# Split files
files = [f for f in os.listdir(img_path) if f.endswith(('.jpg', '.png'))]
random.shuffle(files)

split_idx = int(len(files) * 0.8)
train_files = files[:split_idx]
val_files = files[split_idx:]

# Move files
def move_files(file_list, dest_img, dest_lbl):
    for file in file_list:
        name, _ = os.path.splitext(file)
        img_src = os.path.join(img_path, file)
        lbl_src = os.path.join(lbl_path, f"{name}.txt")

        img_dst = os.path.join(dest_img, file)
        lbl_dst = os.path.join(dest_lbl, f"{name}.txt")

        if os.path.exists(lbl_src):
            shutil.copy2(img_src, img_dst)
            shutil.copy2(lbl_src, lbl_dst)

move_files(train_files, train_img, train_lbl)
move_files(val_files, val_img, val_lbl)

print("✅ Done splitting and organizing dataset.")
