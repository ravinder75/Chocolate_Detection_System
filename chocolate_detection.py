from ultralytics import YOLO
import cv2
import json
from collections import defaultdict
import os
from datetime import datetime

# Load YOLO model
model = YOLO('best.pt')

# Open webcam
cap = cv2.VideoCapture(0)

# JSON file path
json_file = "chocolate_log.json"

# Load log
if os.path.exists(json_file):
    with open(json_file, 'r') as f:
        chocolate_log = json.load(f)
else:
    chocolate_log = {}

# Folder to save images
save_folder = "saved_images"
os.makedirs(save_folder, exist_ok=True)

print("🍫 Chocolate IN-OUT Logging Started!\n")

# Geofence
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))

box_width, box_height = 300, 300
x1 = frame_width//2 - box_width//2
y1 = frame_height//2 - box_height//2
x2 = x1 + box_width
y2 = y1 + box_height

def inside_geo(box, geo):
    ox1, oy1, ox2, oy2 = box
    gx1, gy1, gx2, gy2 = geo
    cx = (ox1 + ox2)//2
    cy = (oy1 + oy2)//2
    return gx1 <= cx <= gx2 and gy1 <= cy <= gy2

# Track state
active_items = {}        
frames_missing = defaultdict(int)
save_once = {}            

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Draw geofence
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

    results = model(frame, conf=0.6, verbose=False)
    detected_now = []

    for r in results:
        for box in r.boxes:

            # Class name and confidence
            label = model.names[int(box.cls[0])]
            conf = float(box.conf[0])

            # Bounding box coords
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            xA, yA, xB, yB = xyxy

            # Draw bounding box
            cv2.rectangle(frame, (xA, yA), (xB, yB), (0, 255, 0), 2)

            # Draw label + accuracy
            cv2.putText(frame, f"{label} {conf:.2f}", (xA, yA - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Inside geofence?
            if inside_geo(xyxy, (x1, y1, x2, y2)):
                detected_now.append(label)

                # ----------------------------
                # SAVE IMAGE ONLY ONCE !!!
                # ----------------------------
                if label not in active_items:
                    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    file_time = now.replace(":", "-").replace(" ", "_")

                    image_path = f"{save_folder}/{label}.jpg"
                    cv2.imwrite(image_path, frame)

                    active_items[label] = {
                        "in_time": now,
                        "image": image_path
                    }

                    save_once[label] = True
                    print(f"⬅️ IN: {label} at {now} (Image Saved)")

                frames_missing[label] = 0

    # ----------------------------
    # SHOW LIVE TIMER ON SCREEN
    # ----------------------------
    for label, info in active_items.items():
        in_time_dt = datetime.strptime(info["in_time"], "%Y-%m-%d %H:%M:%S")
        duration = int((datetime.now() - in_time_dt).total_seconds())

        cv2.putText(frame, f"{label} IN: {info['in_time']}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        cv2.putText(frame, f"LIVE: {duration} sec",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    # ----------------------------
    # OUT EVENT
    # ----------------------------
    for label in list(active_items.keys()):
        if label not in detected_now:
            frames_missing[label] += 1

            if frames_missing[label] > 5:

                out_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                entry = active_items[label]

                # Duration
                start = datetime.strptime(entry["in_time"], "%Y-%m-%d %H:%M:%S")
                end = datetime.strptime(out_time, "%Y-%m-%d %H:%M:%S")
                duration_seconds = int((end - start).total_seconds())

                # Save to JSON
                if label not in chocolate_log:
                    chocolate_log[label] = []

                chocolate_log[label].append({
                    "in_time": entry["in_time"],
                    "out_time": out_time,
                    "duration_seconds": duration_seconds,
                    "image": entry["image"]
                })

                print(f"➡️ OUT: {label} at {out_time} | Duration: {duration_seconds} sec")

                del active_items[label]
                del save_once[label]

    # Save JSON
    with open(json_file, "w") as f:
        json.dump(chocolate_log, f, indent=4)

    cv2.imshow("Chocolate IN/OUT Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("\n✅ JSON + Image Saved Successfully!")
