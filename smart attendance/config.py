"""
Configuration settings for Smart Attendance System.
All paths, thresholds, and constants are defined here.
"""

import os
import cv2

# ──────────────────────────────────────────────
# Directory Paths
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
FACES_DIR = os.path.join(DATA_DIR, "faces")
MODEL_DIR = os.path.join(DATA_DIR, "model")

# ──────────────────────────────────────────────
# Database
# ──────────────────────────────────────────────
DB_PATH = os.path.join(DATA_DIR, "smart_attendance.db")

# ──────────────────────────────────────────────
# Face Detection (Haar Cascade)
# ──────────────────────────────────────────────
# Uses the built-in Haar Cascade XML from OpenCV (no extra file needed)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HAAR_CASCADE_PATH = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")


# ──────────────────────────────────────────────
# Face Recognition (LBPH)
# ──────────────────────────────────────────────
MODEL_PATH = os.path.join(MODEL_DIR, "trained_model.yml")
LABEL_MAP_PATH = os.path.join(MODEL_DIR, "label_map.txt")

FACE_SIZE = (200, 200)           # Standard face image size for training/recognition
CONFIDENCE_THRESHOLD = 70        # LBPH distance threshold (lower = stricter match)
NUM_FACE_SAMPLES = 30            # Number of face images to capture per student

# ──────────────────────────────────────────────
# Camera
# ──────────────────────────────────────────────
CAMERA_INDEX = 0                 # Default camera (0 = built-in webcam)
ATTENDANCE_DURATION = 30         # Default attendance session duration (seconds)

# ──────────────────────────────────────────────
# Create required directories on import
# ──────────────────────────────────────────────
for _dir in [DATA_DIR, FACES_DIR, MODEL_DIR]:
    os.makedirs(_dir, exist_ok=True)
