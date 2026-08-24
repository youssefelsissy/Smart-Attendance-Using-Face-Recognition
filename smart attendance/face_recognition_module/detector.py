"""
Face Detection module using OpenCV Haar Cascade Classifier.

This module handles Step 1-2 of the CV pipeline:
    Camera Frame → Face Detection → Cropped Face Regions

Uses Haar Cascade (frontal face) for fast and reliable face detection.
"""

import cv2
from config import HAAR_CASCADE_PATH


class FaceDetector:
    """
    Detects human faces in images/video frames using OpenCV Haar Cascade.

    The Haar Cascade classifier uses pre-trained features to detect
    frontal faces. It works by scanning the image at multiple scales.
    """

    def __init__(self):
        """Load the Haar Cascade classifier."""
        self.classifier = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
        if self.classifier.empty():
            raise RuntimeError(
                f"Failed to load Haar Cascade from: {HAAR_CASCADE_PATH}"
            )


    def detect_and_crop(self, frame):
        """
        Detect faces and return cropped grayscale face regions.

        This is the main method used in the recognition pipeline:
        it detects faces and returns the cropped face images along
        with their positions for drawing bounding boxes.

        Args:
            frame: BGR image (numpy array from camera)

        Returns:
            List of tuples: (grayscale_face_image, (x, y, w, h))
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.classifier.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(30, 30),
        )

        results = []
        for (x, y, w, h) in faces:
            face_img = gray[y : y + h, x : x + w]
            results.append((face_img, (x, y, w, h)))

        return results
