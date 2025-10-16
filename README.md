# AI-Surveillance-System
# 🧠 AI in Surveillance and Public Safety System

### 📌 Overview
The **AI in Surveillance and Public Safety System** is an advanced monitoring solution developed for intelligent video surveillance. It integrates **YOLOv5-based object detection** and **face recognition** to track movements, log entry/exit events, and identify potential threats in real time.  

Developed as part of the **AICRAFT competition**, this system showcases how Artificial Intelligence can revolutionize safety infrastructure by automating human monitoring and improving situational awareness.

---

### 🚀 Features
- 🎯 **YOLOv5 Real-Time Object Detection** – Detects people, vehicles, and suspicious objects.  
- 🧠 **Face Recognition** – Identifies and verifies individuals using trained models.  
- 🧾 **Activity Logging** – Maintains `entry_exit_logs.txt` and database logs (`surveillance.db`).  
- 🕵️ **Anomaly Detection** – Alerts on unauthorized presence or abnormal activity.  
- 🔔 **Alert System** – Configurable alarms and logging via `surveillance.log`.  
- 📷 **Multiple Camera Input Support** – Supports integration with CCTV feeds or webcams.  
- 🧩 **Modular Design** – Separate model folders (`models/`, `utils/`) for clean, extendable architecture.  

---

### 🧩 Project Structure
```
AICRAFT/
├── Surveillance_system.py          # Main system file
├── Recognizer.py                   # Face recognition module
├── face_recognition_model.yml      # Trained facial recognition model
├── shape_predictor_68_face_landmarks.dat  # Facial landmark model
├── yolov5s.pt / yolov5su.pt        # Object detection models
├── models/                         # YOLO model definitions
├── utils/                          # Helper functions
├── surveillance.db                 # SQLite database
├── entry_exit_logs.txt             # Entry and exit event logs
├── surveillance.log                # System log file
└── AMITYPicture1.png               # Example or project image
```

---

### ⚙️ Installation & Setup

#### 🧾 Prerequisites
Make sure the following are installed:  
- Python ≥ 3.8  
- pip  
- Webcam / IP camera (optional but recommended)

#### 💻 Setup Instructions
```bash
# 1. Clone this repository
git clone 
cd AI-in-Surveillance-System

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the main program
python Surveillance_system.py
```

If you want to test face recognition separately:
```bash
python Recognizer.py
```

---

### 📷 Output & Results
Expected results when running the system:  
- ✅ Detected faces are recognized with bounding boxes.  
- 🚷 Unknown persons are logged in `entry_exit_logs.txt`.  
- 🧾 Database (`surveillance.db`) updates with timestamps and activity records.  
- 📈 Real-time monitoring window displays live detections.  

(*You can add screenshots or detection images here, e.g., from `AMITYPicture1.png`.*)

---

### 🔬 Technical Overview
| Module | Description |
|---------|--------------|
| **YOLOv5** | Pre-trained deep learning model for real-time object detection. |
| **Face Recognition** | Uses dlib-based 68 facial landmarks for identity verification. |
| **SQLite DB** | Stores detection logs, timestamps, and recognized identities. |
| **Logging** | Generates `.log` files for debugging and analysis. |

---

### 🧭 Future Enhancements
- Add **multi-camera feed handling** through threading.  
- Integrate **email/SMS alert system** for real-time notifications.  
- Include **crowd analysis and heatmap tracking** for public spaces.  
- Extend model support to detect weapons or specific objects of interest.  

---

### 📜 License
This project is licensed under the **MIT License**.  
You are free to use this project with attribution.

---

### 💡 Acknowledgements
- **AICRAFT Competition Team** for providing the opportunity and framework.  
- **YOLOv5 by Ultralytics** for the open-source detection model.  
- **dlib** for facial recognition tools and shape prediction datasets.  

> “Artificial Intelligence is not replacing vigilance — it’s **enhancing awareness**.”

