import os
import cv2
import numpy as np
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
import matplotlib.pyplot as plt
from datetime import datetime
import time
import dlib
from PIL import Image, ImageTk
import sqlite3
import smtplib
from email.mime.text import MIMEText
import threading
import queue
import face_recognition
import torch
from models.experimental import attempt_load
from utils.general import non_max_suppression
from ultralytics import YOLO
import logging

# ------------------ Enhanced Configuration ------------------
CONFIG = {
    "ADMIN_CREDENTIALS": {"username": "admin", "password": "securepass"},
    "ALERT_THRESHOLD": 0.4,
    "MAX_FRAMES_QUEUE": 10,
    "DATABASE": "surveillance.db",
    "SMTP": {
        "server": "smtp.gmail.com",  # Example for Gmail
        "port": 587,
        "email": "your_email@gmail.com",
        "password": "your_app_password"  # Use an app password if 2FA is enabled
    }
}

# ------------------ Logging ------------------
logging.basicConfig(filename='surveillance.log', level=logging.ERROR)

# ------------------ Database Initialization ------------------
class Database:
    def __init__(self):
        self.conn = sqlite3.connect(CONFIG["DATABASE"])
        self.create_tables()

    def create_tables(self):
        cursor = self.conn.cursor()
        cursor.execute('''CREATE TABLE IF NOT EXISTS users
                         (id INTEGER PRIMARY KEY, name TEXT, embeddings BLOB)''')
        cursor.execute('''CREATE TABLE IF NOT EXISTS logs
                         (id INTEGER PRIMARY KEY, timestamp DATETIME, 
                         event_type TEXT, details TEXT)''')
        cursor.execute('''CREATE TABLE IF NOT EXISTS alerts
                         (id INTEGER PRIMARY KEY, timestamp DATETIME,
                         alert_type TEXT, camera_id INT, details TEXT)''')
        self.conn.commit()

db = Database()

# ------------------ Advanced Face Recognition ------------------
class FaceRecognizer:
    def __init__(self):
        self.known_encodings = []
        self.known_names = []
        self.load_embeddings()

    def load_embeddings(self):
        cursor = db.conn.cursor()
        cursor.execute("SELECT name, embeddings FROM users")
        for name, embeddings in cursor.fetchall():
            self.known_names.append(name)
            self.known_encodings.append(np.frombuffer(embeddings, dtype=np.float32))

    def recognize_face(self, frame):
        face_locations = face_recognition.face_locations(frame)
        face_encodings = face_recognition.face_encodings(frame, face_locations)
        
        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            matches = face_recognition.compare_faces(self.known_encodings, face_encoding)
            name = "Unknown"
            confidence = 0

            face_distances = face_recognition.face_distance(self.known_encodings, face_encoding)
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = self.known_names[best_match_index]
                confidence = 1 - face_distances[best_match_index]

            yield (left, top, right, bottom), name, confidence

# ------------------ Object Detection ------------------
class ObjectDetector:
    def __init__(self):
        self.model = attempt_load('yolov5s.pt')
        self.classes = self.model.names
        self.alert_objects = ['knife', 'gun', 'suspicious']

    def detect(self, frame):
        img = cv2.resize(frame, (640, 640))
        img = torch.from_numpy(img).float() / 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        pred = self.model(img)[0]
        pred = non_max_suppression(pred, 0.4, 0.5)

        detections = []
        for det in pred:
            if det is not None and len(det):
                for *xyxy, conf, cls in det:
                    label = self.classes[int(cls)]
                    if label in self.alert_objects:
                        detections.append((label, conf.item(), xyxy))
        return detections

# ------------------ Alert System ------------------
class AlertSystem:
    @staticmethod
    def send_email(subject, message):
        msg = MIMEText(message)
        msg['Subject'] = subject
        msg['From'] = CONFIG["SMTP"]["email"]
        msg['To'] = "security@example.com"

        try:
            server = smtplib.SMTP(CONFIG["SMTP"]["server"], CONFIG["SMTP"]["port"])
            server.starttls()
            server.login(CONFIG["SMTP"]["email"], CONFIG["SMTP"]["password"])
            server.send_message(msg)
            server.quit()
        except Exception as e:
            logging.error(f"Error sending email: {e}")

    @staticmethod
    def trigger_alert(alert_type, details):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        db.conn.execute("INSERT INTO alerts (timestamp, alert_type, details) VALUES (?, ?, ?)",
                        (timestamp, alert_type, details))
        db.conn.commit()
        AlertSystem.send_email(f"Security Alert: {alert_type}", details)

# ------------------ Multi-Threaded Video Processing ------------------
class VideoProcessor(threading.Thread):
    def __init__(self, camera_id=0):
        super().__init__()
        self.cap = cv2.VideoCapture(camera_id)
        self.frame_queue = queue.Queue(maxsize=CONFIG["MAX_FRAMES_QUEUE"])
        self.running = True

    def run(self):
        while self.running:
            try:
                ret, frame = self.cap.read()
                if ret:
                    if self.frame_queue.full():
                        try:
                            self.frame_queue.get_nowait()
                        except queue.Empty:
                            pass
                    self.frame_queue.put(frame)
                time.sleep(0.01)
            except Exception as e:
                logging.error(f"Error in VideoProcessor: {e}")
                break

    def stop(self):
        self.running = False
        self.cap.release()

# ------------------ Enhanced GUI ------------------
class SurveillanceApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("AI-Powered Surveillance System")
        self.geometry("1200x800")
        self.configure(bg="#1a1a1a")
        
        self.face_recognizer = FaceRecognizer()
        self.object_detector = ObjectDetector()
        self.video_processors = []
        
        self.create_widgets()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def create_widgets(self):
        # Notebook for multiple tabs
        self.notebook = ttk.Notebook(self)
        
        # Live Feed Tab
        self.live_feed_tab = ttk.Frame(self.notebook)
        self.init_live_feed_tab()
        
        # Analytics Tab
        self.analytics_tab = ttk.Frame(self.notebook)
        self.init_analytics_tab()
        
        self.notebook.add(self.live_feed_tab, text="Live Monitoring")
        self.notebook.add(self.analytics_tab, text="Analytics")
        self.notebook.pack(expand=True, fill='both')

    def init_live_feed_tab(self):
        # Camera feeds
        self.camera_frame = ttk.Frame(self.live_feed_tab)
        self.camera_frame.pack(expand=True, fill='both')
        
        # Add camera display panels
        self.camera_panels = []
        for i in range(2):  # Two camera feeds
            panel = ttk.Label(self.camera_frame)
            panel.grid(row=0, column=i, padx=10, pady=10)
            self.camera_panels.append(panel)
            
        # Control panel
        control_frame = ttk.Frame(self.live_feed_tab)
        ttk.Button(control_frame, text="Add Camera", command=self.add_camera).pack(side=tk.LEFT)
        ttk.Button(control_frame, text="Start All", command=self.start_all_cameras).pack(side=tk.LEFT)
        ttk.Button(control_frame, text="Stop All", command=self.stop_all_cameras).pack(side=tk.LEFT)
        control_frame.pack()

    def init_analytics_tab(self):
        # Real-time analytics dashboard
        self.alert_list = ttk.Treeview(self.analytics_tab, columns=('Time', 'Type', 'Details'))
        self.alert_list.heading('#0', text='ID')
        self.alert_list.heading('Time', text='Timestamp')
        self.alert_list.heading('Type', text='Alert Type')
        self.alert_list.heading('Details', text='Details')
        self.alert_list.pack(expand=True, fill='both')
        
        # Statistics
        stats_frame = ttk.Frame(self.analytics_tab)
        ttk.Label(stats_frame, text="Total Alerts:").pack(side=tk.LEFT)
        self.alert_count = ttk.Label(stats_frame, text="0")
        self.alert_count.pack(side=tk.LEFT)
        stats_frame.pack()

    def add_camera(self):
        camera_id = len(self.video_processors)
        vp = VideoProcessor(camera_id)
        self.video_processors.append(vp)
        vp.start()
        self.update_feeds()

    def start_all_cameras(self):
        for vp in self.video_processors:
            vp.running = True
            vp.start()

    def stop_all_cameras(self):
        for vp in self.video_processors:
            vp.stop()

    def update_feeds(self):
        for idx, vp in enumerate(self.video_processors):
            try:
                frame = vp.frame_queue.get_nowait()
                frame = self.process_frame(frame, idx)
                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                imgtk = ImageTk.PhotoImage(image=img)
                self.camera_panels[idx].config(image=imgtk)
                self.camera_panels[idx].image = imgtk
            except queue.Empty:
                pass
        self.after(50, self.update_feeds)

    def process_frame(self, frame, camera_id):
        # Face recognition
        for (left, top, right, bottom), name, confidence in self.face_recognizer.recognize_face(frame):
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
            label = f"{name} ({confidence:.2f})"
            cv2.putText(frame, label, (left, top-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            
            if name == "Unknown" and confidence < CONFIG["ALERT_THRESHOLD"]:
                AlertSystem.trigger_alert("Unauthorized Access", 
                    f"Unknown person detected at camera {camera_id}")

        # Object detection
        detections = self.object_detector.detect(frame)
        for label, conf, (x1, y1, x2, y2) in detections:
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            AlertSystem.trigger_alert("Suspicious Object", 
                f"{label} detected at camera {camera_id} with confidence {conf:.2f}")

        return frame

    def on_close(self):
        self.stop_all_cameras()
        self.destroy()

if __name__ == "__main__":
    app = SurveillanceApp()
    app.mainloop()