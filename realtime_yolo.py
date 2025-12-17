from ultralytics import YOLO
import cv2
import time

# Load model
model = YOLO("yolov8n.pt")

# Buka webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise IOError("Webcam tidak dapat diakses. Aktifkan izin kamera.")

# Hitung FPS
prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal membaca frame!")
        break

    # Prediksi YOLO
    results = model.predict(frame, verbose=False)

    # Render hasil
    annotated_frame = results[0].plot()

    # Hitung FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time) if prev_time > 0 else 0
    prev_time = current_time

    # Tambahkan teks FPS
    cv2.putText(annotated_frame, f"FPS: {fps:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Tampilkan output
    cv2.imshow("YOLOv8 Realtime Detection", annotated_frame)

    # Tekan Q untuk keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

