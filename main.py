from ultralytics import YOLO
import cv2

# Load model
model = YOLO("best.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# ------------------------
# SAVE OUTPUT VIDEO HERE
# ------------------------
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter("output.mp4", fourcc, 20.0, 
                      (int(cap.get(3)), int(cap.get(4))))   # width, height
# ------------------------

print("🎥 Detection Started... Press Q to exit\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection
    results = model(frame, conf=0.6, verbose=False)

    for r in results:
        for box in r.boxes:

            # Class name & accuracy
            label = model.names[int(box.cls[0])]
            conf = float(box.conf[0])

            # Print to terminal
            print(f"Detected: {label} ({conf:.2f})")

            # Bounding box
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = xyxy

            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw label + accuracy
            cv2.putText(frame, f"{label} {conf:.2f}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)

    # Show output window
    cv2.imshow("YOLO Detection", frame)

    # ------------------------
    # SAVE FRAME TO VIDEO
    # ------------------------
    out.write(frame)
    # ------------------------

    # Exit on press "Q"
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()     # IMPORTANT (close video file)
cv2.destroyAllWindows()

print("\n✅ Detection Stopped")
print("🎥 Video saved as: output.mp4")
