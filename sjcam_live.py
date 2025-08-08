import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO("yolov8n.pt")  # You can use 'yolov8s.pt', 'm.pt', etc.

# Open webcam (change index if needed)
cap = cv2.VideoCapture(0)

# Get frame size
ret, frame = cap.read()
if not ret:
    print("Cannot read from camera")
    cap.release()
    exit()
height, width, _ = frame.shape

# Create an empty heatmap
heatmap = np.zeros((height, width), dtype=np.float32)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break

    # Run YOLO object detection
    results = model(frame, stream=True)

    for r in results:
        if r.boxes is not None:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

                # Add center point to heatmap
                cv2.circle(heatmap, (cx, cy), 15, 1, -1)

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Normalize heatmap
    heatmap_norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
    heatmap_uint8 = heatmap_norm.astype(np.uint8)

    # Apply colormap
    color_map = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    # Overlay heatmap on the original frame
    overlay = cv2.addWeighted(frame, 0.7, color_map, 0.3, 0)

    # Show output
    cv2.imshow("YOLO + Heatmap", overlay)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
