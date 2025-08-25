from ultralytics import YOLO
import os
from collections import Counter

# Load trained model
model = YOLO("runs/detect/train11/weights/best.pt")  # Adjust path if needed

# Set paths
image_folder = "../dataset/images/val"
label_folder = "../dataset/labels/val"
image_files = [f for f in os.listdir(image_folder) if f.endswith(('.jpg', '.png'))]

class_names = ["microfiber", "hair"]
total_pred_counts = Counter()
total_gt_count = 0
total_pred_total = 0

def get_ground_truth_count(label_file):
    try:
        with open(label_file, 'r') as f:
            return len(f.readlines())
    except FileNotFoundError:
        return 0

for img in image_files:
    img_path = os.path.join(image_folder, img)
    results = model(img_path)[0]

    # Get predictions
    pred_classes = results.boxes.cls.tolist() if results.boxes else []
    pred_counts = Counter(int(i) for i in pred_classes)

    # Load corresponding ground truth
    label_filename = img.replace(".jpg", ".txt").replace(".png", ".txt")
    label_path = os.path.join(label_folder, label_filename)
    gt_count = get_ground_truth_count(label_path)

    print(f"\n🖼️ {img}")
    for class_id, count in pred_counts.items():
        print(f"   → Predicted {class_names[class_id]}: {count}")
        total_pred_counts[class_id] += count

    print(f"   📏 Ground truth objects: {gt_count}")
    print(f"   📊 Predicted total: {sum(pred_counts.values())}")

    total_gt_count += gt_count
    total_pred_total += sum(pred_counts.values())

# Final Summary
print("\n🧮 TOTAL COUNT SUMMARY")
for class_id, count in total_pred_counts.items():
    print(f"   → Total {class_names[class_id]} predicted: {count}")
print(f"\n📏 Total ground truth objects: {total_gt_count}")
print(f"📊 Total predicted objects: {total_pred_total}")
print(f"🎯 Difference: {abs(total_gt_count - total_pred_total)}")
