
# 🏥 Patient Fall Detection & Bed Occupancy Monitoring System

An AI-powered real-time monitoring system that detects patient fall direction 
(Left / Right / Straight) and checks bed occupancy using custom YOLOv8 models.

This system is designed for hospitals, ICU rooms, elderly care centers, and smart healthcare environments.

---

## 🚀 Features

- ✅ Real-time patient position detection (Left / Right / Straight)
- ✅ Bed occupancy detection (Occupied / Unoccupied)
- ✅ Fall detection logic based on:
  - Patient detected
  - Bed is NOT occupied
- ✅ Bounding box visualization
- ✅ Confidence score display
- ✅ Fall alert message overlay
- ✅ Processed video saving
- ✅ Works with CCTV / IP Camera / Video file

---

## 🧠 Detection Logic

Fall is triggered when:

1. Patient position is detected
2. Bed is detected as "Unoccupied_Bed"

If both conditions are satisfied → Fall Alert is displayed.

---

## 📂 Project Structure

```
patient_fall_detection/
│
├── position.pt              # YOLO model for patient position
├── fall.pt                  # YOLO model for bed occupancy
├── detection.py             # Main script
├── output.mp4               # Processed output video
└── README.md
```

---

## 🛠 Installation

### 1️⃣ Clone Repository

```
git clone https://github.com/yourusername/patient-fall-detection.git
cd patient-fall-detection
```

### 2️⃣ Install Dependencies

```
pip install ultralytics opencv-python
```

---

## ▶️ How to Run

Update paths inside the script:

```
model1 = YOLO('position.pt')
model2 = YOLO('fall.pt')
video_path = 'your_video.mp4'
```

Then run:

```
python detection.py
```

Press **Q** to exit the window.

---

## 📊 Output

- Live detection window
- Annotated bounding boxes
- Fall alert message in red
- Saved processed video file

---

## 🔧 Customization

You can modify:

- `min_confidence` threshold
- Alert message style
- Frame rate
- Add sound alarm
- Add Telegram / Email alerts
- Add fall event logging (CSV)

---

## 🏥 Use Cases

- Hospital ICU Monitoring
- Elderly Care Centers
- Smart Healthcare Rooms
- Patient Safety Systems
- Remote CCTV Monitoring

---

## ⚠️ Important Notes

- Ensure YOLO models are trained correctly.
- Use proper lighting conditions for better accuracy.
- Recommended GPU for real-time performance.
- Adjust confidence threshold to reduce false positives.

---

## 📌 Future Improvements

- Real-time RTSP camera support
- Fall duration confirmation timer
- SMS / Telegram alert integration
- Dashboard analytics
- Multi-camera support

---

## 👨‍💻 Author

Developed for AI-based Healthcare Safety Monitoring System.

---

⭐ If you find this project useful, consider giving it a star on GitHub!
