import cv2
import numpy as np
import time
from ultralytics import YOLO

# Replace this with your RTSP stream URL
rtsp_url = "rtsp://192.168.1.254/live"

def open_stream(url):
    cap = cv2.VideoCapture(url)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
    return cap

# Load YOLOv8 model
model = YOLO("yolov8n.pt")  # Make sure yolov8n.pt is available

cap = open_stream(rtsp_url)

# Read first frame to get size and initialize background
ret, frame1 = cap.read()
while not ret:
    print("Failed to grab frame. Retrying in 2 seconds...")
    cap.release()
    time.sleep(2)
    cap = open_stream(rtsp_url)
    ret, frame1 = cap.read()

height, width, _ = frame1.shape

# Create an empty heatmap array
heatmap = np.zeros((height, width), dtype=np.float32)

while True:
    # Flush buffer to get the latest frame
    for _ in range(5):
        cap.grab()
    ret, frame = cap.read()
    if not ret:
        print("Lost connection. Attempting to reconnect...")
        cap.release()
        time.sleep(2)
        cap = open_stream(rtsp_url)
        continue

    # Create a fresh heatmap for this frame
    heatmap = np.zeros((height, width), dtype=np.float32)

    # Run YOLO object detection
    results = model(frame, stream=True)

    for r in results:
        if r.boxes is not None and r.boxes.cls is not None:
            for box, cls in zip(r.boxes, r.boxes.cls):
                # Check if the detected class is 'person' (class 0 in COCO)
                if int(cls) == 0:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                    # Add center point to heatmap
                    cv2.circle(heatmap, (cx, cy), 15, 1, -1)
                    # Draw bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Normalize heatmap to 0–255 and convert to uint8
    heatmap_norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
    heatmap_uint8 = heatmap_norm.astype(np.uint8)

    # Apply color map to heatmap
    color_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    # Overlay heatmap on the original frame
    overlay = cv2.addWeighted(frame, 0.6, color_heatmap, 0.4, 0)

    # Show results
    cv2.imshow("Live Feed", frame)
    cv2.imshow("Human Heatmap", overlay)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()