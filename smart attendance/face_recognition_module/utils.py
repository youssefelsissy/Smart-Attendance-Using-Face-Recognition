"""
Image preprocessing utilities for the face recognition pipeline.

This module handles Step 3 of the CV pipeline:
    Cropped Face → Preprocessing → Normalized Face Image

Preprocessing improves recognition accuracy by normalizing lighting,
reducing noise, and standardizing image size.
"""

import cv2
import numpy as np
from config import FACE_SIZE


def preprocess_face(face_image):
    """
    Preprocess a grayscale face image for recognition.

    Pipeline:
        1. Resize to standard dimensions (200x200)
        2. Histogram equalization (normalize brightness/contrast)
        3. Gaussian blur (reduce noise)

    This MUST be applied consistently during both training and recognition
    to ensure the model sees the same type of input.

    Args:
        face_image: Grayscale cropped face (numpy array)

    Returns:
        Preprocessed face image (numpy array, same size as FACE_SIZE)
    """
    # Step 1: Resize to standard size
    face = cv2.resize(face_image, FACE_SIZE)

    # Step 2: Histogram equalization — normalizes lighting conditions
    # This helps when faces are captured under different lighting
    face = cv2.equalizeHist(face)

    # Step 3: Gaussian blur — reduces noise while preserving edges
    face = cv2.GaussianBlur(face, (5, 5), 0)

    return face


def draw_face_box(frame, x, y, w, h, label="", color=(0, 255, 0)):
    """
    Draw a bounding box and label around a detected face on the frame.

    Args:
        frame: BGR image to draw on
        x, y, w, h: Face bounding box coordinates
        label: Text label to display (e.g., student name)
        color: BGR color tuple for the box
    """
    # Draw rectangle around face
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    if label:
        # Draw filled background for text readability
        text_size = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
        )[0]
        cv2.rectangle(
            frame,
            (x, y - text_size[1] - 10),
            (x + text_size[0] + 5, y),
            color,
            -1,  # Filled rectangle
        )
        # Draw text
        cv2.putText(
            frame, label, (x + 2, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
        )

    return frame


