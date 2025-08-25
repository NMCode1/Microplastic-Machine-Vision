from ultralytics import YOLO
import cv2
import os

# Load your trained model
model = YOLO("runs/detect/train11/weights/best.pt")  # Update path if needed

# Input video file
video_path = "/Users/nickmiller/Desktop/Senior Design 492/test_video1.mov"  # ← Replace with your video path
cap = cv2.VideoCapture(video_path)

# Get video properties
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))
fps = cap.get(cv2.CAP_PROP_FPS)

# Output video writer (optional — saves annotated video)
out = cv2.VideoWriter("output_video.mp4",
                      cv2.VideoWriter_fourcc(*'mp4v'),
                      fps,
                      (frame_width, frame_height))

print("🎞️ Processing video... press 'q' to quit early.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Run detection
    results = model(frame)[0]
    annotated_frame = results.plot()

    # Show frame
    cv2.imshow("YOLO Video Detection", annotated_frame)

    # Write frame to output video
    out.write(annotated_frame)

    # Press 'q' to stop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("✅ Done! Annotated video saved as 'output_video.mp4'")
