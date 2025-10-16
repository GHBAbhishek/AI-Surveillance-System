import os
import cv2
import numpy as np
from dlib import get_frontal_face_detector, shape_predictor
import threading

# Path to the training data folder
training_data_path = 'training_data'

# Initialize face detector and landmark predictor (Dlib)
detector = get_frontal_face_detector()
predictor = shape_predictor("shape_predictor_68_face_landmarks.dat")  # Download from Dlib's website

# Create the recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()  # Correct way to create LBPHFaceRecognizer

# Lists for storing the face images and corresponding labels
faces = []
labels = []
label_dict = {}

# Function to process an individual image and add faces to the dataset
def process_image(person_folder, label):
    for img_name in os.listdir(person_folder):
        img_path = os.path.join(person_folder, img_name)
        img = cv2.imread(img_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Use Dlib's face detector
        faces_detected = detector(gray, 1)

        for face in faces_detected:
            # Optional: Align faces using Dlib's landmark detector
            shape = predictor(gray, face)
            (x, y, w, h) = (face.left(), face.top(), face.width(), face.height())
            
            # Crop the face and add it to the list
            face_region = gray[y:y+h, x:x+w]
            faces.append(face_region)
            labels.append(label)
            
# Parallelize image processing using threads
def parallel_processing():
    label = 0
    threads = []
    
    for person_name in os.listdir(training_data_path):
        person_folder = os.path.join(training_data_path, person_name)
        if os.path.isdir(person_folder):
            label_dict[label] = person_name  # Store the label-to-name mapping
            # Create a new thread for each person
            t = threading.Thread(target=process_image, args=(person_folder, label))
            threads.append(t)
            t.start()
            label += 1  # Increment label for each new person
            
    for t in threads:
        t.join()  # Wait for all threads to finish

# Run parallel processing
parallel_processing()

# Train the model using the collected faces and labels
recognizer.train(faces, np.array(labels))

# Save the trained model
recognizer.save('face_recognition_model.yml')
print("Model trained and saved.")
