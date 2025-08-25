from ultralytics import YOLO
import cv2
from collections import Counter

# 1. Load the trained YOLO model
model = YOLO("runs/detect/train11/weights/best.pt")  # Load custom YOLO model&#8203;:contentReference[oaicite:15]{index=15}
class_names = {0: "microfiber", 1: "hair"}           # Class ID to name mapping

# 2. Open the video file
video_path = "/Users/nickmiller/Desktop/Senior Design 492/Clipped Hair Video 2 - Made with Clipchamp.mp4"  # TODO: replace with your actual video file path
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise IOError(f"Cannot open video file: {video_path}")

# Retrieve video properties
frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps          = cap.get(cv2.CAP_PROP_FPS)  # frames per second&#8203;:contentReference[oaicite:16]{index=16}

# Initialize VideoWriter for output video
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter("output_detected.mp4", fourcc, fps, (frame_width, frame_height))

# 3. Process frames: detect, annotate, and count
detector_counts = Counter()
while True:
    success, frame = cap.read()
    if not success:
        break  # end of video

    # Run YOLO inference on the frame
    results = model(frame)            # perform detection&#8203;:contentReference[oaicite:17]{index=17}
    result = results[0]              # single result for the frame
    annotated_frame = result.plot()   # draw boxes and labels on the frame&#8203;:contentReference[oaicite:18]{index=18}

    # Update class counts
    for box in result.boxes:
        cls_id = int(box.cls[0])
        cls_name = class_names.get(cls_id, str(cls_id))
        detector_counts[cls_name] += 1

    # Display the frame
    cv2.imshow("YOLO Detection", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    # Save the frame to output video
    out.write(annotated_frame)  # write frame&#8203;:contentReference[oaicite:19]{index=19}

# 4. Release resources
cap.release()
out.release()
cv2.destroyAllWindows()

# 5. Print detection summary
print("Detection Summary:")
for cls_name, count in detector_counts.items():
    print(f"{cls_name}: {count}")
