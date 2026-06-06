import cv2
import cvzone
from ultralytics import YOLO

# Load YOLO Model
model = YOLO("yolov8n.pt")

# Open Webcam
cap = cv2.VideoCapture(0)

# Object Classes
classNames = [
    "person", "bicycle", "car", "motorbike", "aeroplane",
    "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "sofa", "pottedplant", "bed", "diningtable", "toilet",
    "tvmonitor", "laptop", "mouse", "remote", "keyboard",
    "cell phone"
]

# Tracking ID
object_id = 0

while True:

    success, img = cap.read()

    # Detect Objects
    results = model(img, stream=True)

    for r in results:

        boxes = r.boxes

        for box in boxes:

            # Coordinates
            x1, y1, x2, y2 = box.xyxy[0]

            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            w, h = x2 - x1, y2 - y1

            # Confidence
            conf = round(float(box.conf[0]), 2)

            # Class Name
            cls = int(box.cls[0])

            currentClass = classNames[cls]

            # Only detect if confidence > 0.5
            if conf > 0.5:

                object_id += 1

                # Draw Rectangle
                cvzone.cornerRect(
                    img,
                    (x1, y1, w, h),
                    l=10
                )

                # Label
                cvzone.putTextRect(
                    img,
                    f'{currentClass} ID:{object_id}',
                    (max(0, x1), max(35, y1)),
                    scale=1,
                    thickness=1
                )

    # Show Output
    cv2.imshow("Object Detection & Tracking", img)

    # Exit Button
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()