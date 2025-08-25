print("✅ Starting YOLO training script")
import ultralytics
from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO("yolov8n.pt")  # Change to 'yolov8s.pt' or 'yolov8m.pt' if you want a bigger model

# Train on your dataset
model.train(
    data="../data.yaml",  # go one level up now
    epochs=50,
    imgsz=640,
    batch=8
)
