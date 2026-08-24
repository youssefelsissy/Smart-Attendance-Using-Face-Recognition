"""
Face Recognition module using OpenCV LBPH
(Local Binary Patterns Histograms).

This module handles Steps 4-5 of the CV pipeline:
    Preprocessed Face → LBPH Recognition → Student ID

LBPH Algorithm Overview:
    1. Divides each face image into small cells
    2. Computes a Local Binary Pattern for each pixel
       (compares pixel with its neighbors to create a binary code)
    3. Builds a histogram of these patterns for each cell
    4. Concatenates all cell histograms into a single feature vector
    5. During recognition, compares the input histogram against
       all trained histograms using a distance metric

Why LBPH?
    - Works well with small training sets (even 20-30 images per person)
    - Handles moderate lighting changes
    - Simple to train and fast to predict
    - Built into OpenCV (no extra dependencies)
    - Easy to explain in a university setting
"""

import cv2
import numpy as np
import os
from PIL import Image

from config import MODEL_PATH, LABEL_MAP_PATH, FACES_DIR, CONFIDENCE_THRESHOLD
from face_recognition_module.utils import preprocess_face


class FaceRecognizer:
    """
    LBPH Face Recognizer for student identification.

    Usage:
        recognizer = FaceRecognizer()
        recognizer.train()                     # Train on all registered faces
        student_id, conf = recognizer.recognize(face_img)  # Recognize a face
    """

    def __init__(self):
        """Initialize the LBPH recognizer and load existing model if available."""
        self.recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=1,        # Radius of the circular LBP pattern
            neighbors=8,     # Number of neighbors in the LBP pattern
            grid_x=8,        # Number of horizontal cells
            grid_y=8,        # Number of vertical cells
        )
        self.is_trained = False
        self.label_map = {}
        self._load_model()

    def _load_model(self):
        """Load a previously trained model from disk."""
        if os.path.exists(MODEL_PATH):
            try:
                self.recognizer.read(MODEL_PATH)
                self.label_map = self._load_label_map()
                self.is_trained = True
            except Exception:
                self.is_trained = False

    def clear_model(self):
        """Delete trained model and label map files from disk and reset recognizer state."""
        if os.path.exists(MODEL_PATH):
            try:
                os.remove(MODEL_PATH)
            except Exception:
                pass
        if os.path.exists(LABEL_MAP_PATH):
            try:
                os.remove(LABEL_MAP_PATH)
            except Exception:
                pass
        self.label_map = {}
        self.is_trained = False
        self.recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=1,
            neighbors=8,
            grid_x=8,
            grid_y=8,
        )

    def train(self):
        """
        Train the LBPH recognizer on all registered student face images.

        Training process:
            1. Scan data/faces/ for student directories
            2. Load all face images from each student's folder
            3. Preprocess each image (resize, equalize, blur)
            4. Assign an integer label to each student
            5. Train the LBPH model
            6. Save the trained model and label map to disk

        Returns:
            tuple: (success: bool, message: str)
        """
        faces = []
        labels = []
        label_map = {}

        if not os.path.exists(FACES_DIR):
            self.clear_model()
            return False, "No face data directory found. Model reset."

        # Get list of student directories
        student_dirs = [
            d for d in sorted(os.listdir(FACES_DIR))
            if os.path.isdir(os.path.join(FACES_DIR, d))
            and len([f for f in os.listdir(os.path.join(FACES_DIR, d)) if f.lower().endswith((".jpg", ".jpeg", ".png"))]) > 0
        ]

        if not student_dirs:
            self.clear_model()
            return False, "No registered students with face data found. Model reset."

        # Load and preprocess face images for each student
        for label_idx, student_id in enumerate(student_dirs):
            student_face_dir = os.path.join(FACES_DIR, student_id)
            label_map[label_idx] = student_id

            image_count = 0
            for img_file in os.listdir(student_face_dir):
                if img_file.lower().endswith((".jpg", ".jpeg", ".png")):
                    img_path = os.path.join(student_face_dir, img_file)
                    try:
                        # Load image as grayscale
                        pil_img = Image.open(img_path).convert("L")
                        face_np = np.array(pil_img, "uint8")

                        # Apply same preprocessing used during recognition
                        face_processed = preprocess_face(face_np)

                        faces.append(face_processed)
                        labels.append(label_idx)
                        image_count += 1
                    except Exception:
                        continue

        if len(faces) == 0:
            self.clear_model()
            return False, "No valid face images found for training. Model reset."

        # Train the LBPH recognizer
        self.recognizer.train(faces, np.array(labels))

        # Save model and label map
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        self.recognizer.save(MODEL_PATH)
        self._save_label_map(label_map)

        self.label_map = label_map
        self.is_trained = True

        num_students = len(student_dirs)
        return True, (
            f"Model trained successfully with {len(faces)} images "
            f"from {num_students} student(s)."
        )

    def recognize(self, face_image):
        """
        Recognize a face and return the matched student ID.

        Recognition process:
            1. Preprocess the input face image
            2. Run LBPH prediction (returns label + distance)
            3. If distance < threshold → face matches a known student
            4. Map the integer label back to student_id

        Args:
            face_image: Grayscale cropped face image (numpy array)

        Returns:
            tuple: (student_id or None, confidence_distance)
                   student_id is None if face is not recognized.
                   Lower distance = better match.
        """
        if not self.is_trained:
            return None, 999.0

        # Apply same preprocessing used during training
        face_processed = preprocess_face(face_image)

        # LBPH prediction: returns (label, distance)
        # Lower distance means a closer match
        label, distance = self.recognizer.predict(face_processed)

        if distance < CONFIDENCE_THRESHOLD:
            student_id = self.label_map.get(label, None)
            return student_id, distance

        return None, distance

    def _save_label_map(self, label_map):
        """
        Save the mapping from integer labels to student IDs.
        Format: one "label,student_id" pair per line.
        """
        with open(LABEL_MAP_PATH, "w") as f:
            for label, student_id in label_map.items():
                f.write(f"{label},{student_id}\n")

    def _load_label_map(self):
        """Load the label-to-student_id mapping from disk."""
        label_map = {}
        if os.path.exists(LABEL_MAP_PATH):
            with open(LABEL_MAP_PATH, "r") as f:
                for line in f:
                    parts = line.strip().split(",", 1)
                    if len(parts) == 2:
                        label_map[int(parts[0])] = parts[1]
        return label_map
