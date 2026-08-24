"""
Take Attendance page — the CORE Computer Vision + Face Recognition feature.

This page runs the full CV pipeline in real-time:

    Camera Input
        ↓
    Face Detection  (Haar Cascade)
        ↓
    Image Preprocessing  (resize, equalize, blur)
        ↓
    Face Recognition  (LBPH matching)
        ↓
    Student Identification  (map label → student ID/name)
        ↓
    Attendance Recording  (save to database, prevent duplicates)

The camera window shows:
    - Green box + name  → recognized student
    - Red box + "Unknown" → unrecognized face
    - Real-time counter of recognized students
    - Countdown timer
"""

import streamlit as st
import cv2
import time
import pandas as pd
from datetime import datetime

from config import CAMERA_INDEX
from face_recognition_module.detector import FaceDetector
from face_recognition_module.recognizer import FaceRecognizer
from face_recognition_module.utils import draw_face_box, preprocess_face
from attendance.manager import (
    record_attendance,
    is_already_marked,
    get_today_attendance,
)
from students.manager import get_student


def take_attendance_session(course_code="CS101", max_timeout=30, frame_placeholder=None, status_placeholder=None):
    """
    Open the camera and run real-time face recognition for attendance.
    Automatically closes and saves attendance as soon as a student is recognized.

    Full Computer Vision Pipeline:
        1. Capture frame from webcam
        2. Detect faces using Haar Cascade classifier
        3. For each detected face:
            a. Crop the face region (grayscale)
            b. Preprocess: resize → histogram equalization → Gaussian blur
            c. Feed to LBPH recognizer for prediction
            d. If confidence < threshold → identified as known student
            e. Record attendance in database (skip if already marked today for this course)
        4. Draw bounding boxes and labels on the frame
        5. Automatically finish and close camera upon successful recognition

    Args:
        course_code: The course code for this attendance session (e.g. CS101)
        max_timeout: Maximum timeout in seconds if no face is recognized
        frame_placeholder: Streamlit placeholder for live video display
        status_placeholder: Streamlit placeholder for real-time status info

    Returns:
        tuple: (success, message, list_of_recognized_students)
    """
    # Initialize CV components
    detector = FaceDetector()
    recognizer = FaceRecognizer()

    if not recognizer.is_trained:
        return (
            False,
            "Face recognition model not trained yet. "
            "Go to Students → register faces → train model first.",
            [],
        )

    # Open camera with DirectShow on Windows for instant startup
    cam = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cam.isOpened():
        cam = cv2.VideoCapture(CAMERA_INDEX)

    if not cam.isOpened():
        return False, "Could not open camera. Check your webcam connection and Windows privacy permissions.", []

    recognized_students = []
    recognized_ids = set()
    start_time = time.time()
    confirmed_face = False
    confirm_start = None

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        # ── Step 1-2: Face Detection ──────────────────────────
        face_results = detector.detect_and_crop(frame)

        for face_img, (x, y, w, h) in face_results:

            # ── Step 3: Preprocessing (done inside recognizer) ──

            # ── Step 4: Face Recognition ──────────────────────
            student_id, distance = recognizer.recognize(face_img)

            if student_id:
                # ── Step 5: Student Identification ────────────
                student = get_student(student_id)

                if student:
                    name = student["name"]
                    confidence_pct = max(0, 100 - distance)
                    label = f"{name} ({confidence_pct:.0f}%)"

                    # ── Step 6: Record Attendance ─────────────
                    if not is_already_marked(student_id, course_code):
                        record_attendance(student_id, name, course_code)

                    # Track for session results
                    if student_id not in recognized_ids:
                        recognized_ids.add(student_id)
                        recognized_students.append(
                            {
                                "student_id": student_id,
                                "name": name,
                                "course_code": course_code,
                                "time": datetime.now().strftime("%H:%M:%S"),
                                "confidence": f"{confidence_pct:.0f}%",
                            }
                        )

                    # Green box for recognized students
                    draw_face_box(frame, x, y, w, h, label, (0, 255, 0))

                    # Trigger auto-stop on successful recognition
                    if not confirmed_face:
                        confirmed_face = True
                        confirm_start = time.time()
                else:
                    draw_face_box(frame, x, y, w, h, "Unknown", (0, 0, 255))
            else:
                # Red box for unrecognized faces
                draw_face_box(frame, x, y, w, h, "Unknown", (0, 0, 255))

        # ── Display Information on Frame ──────────────────────
        elapsed = int(time.time() - start_time)
        remaining = max(0, max_timeout - elapsed)

        cv2.putText(
            frame,
            f"Course: {course_code}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

        if recognized_students:
            cv2.putText(
                frame,
                f"VERIFIED: {recognized_students[0]['name']}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

        # Render live video directly inside Streamlit browser page
        if frame_placeholder is not None:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

        if status_placeholder is not None:
            if recognized_students:
                status_placeholder.success(
                    f"✅ **Recognized & Attendance Recorded:** `{recognized_students[0]['name']}` (`{recognized_students[0]['student_id']}`)"
                )
            else:
                status_placeholder.info(
                    f"📸 Looking for student face... (Auto-closes on recognition | Timeout: `{remaining}s`)"
                )

        # Once confirmed, hold for ~1 second so the green box is visible, then auto-close
        if confirmed_face and confirm_start and (time.time() - confirm_start >= 1.0):
            break

        if time.time() - start_time > max_timeout:
            break

    cam.release()

    if frame_placeholder is not None:
        frame_placeholder.empty()
    if status_placeholder is not None:
        status_placeholder.empty()

    if recognized_students:
        msg = f"Attendance marked successfully for '{recognized_students[0]['name']}' (Course: {course_code})."
        return True, msg, recognized_students
    else:
        return False, "No registered face recognized during session.", []


def render():
    """Render the take-attendance page."""

    st.title("📸 Take Attendance")
    st.markdown(
        "Use **Computer Vision + Face Recognition** to automatically "
        "identify students and record their attendance."
    )
    st.markdown("---")

    # ── Session Controls ──────────────────────────────────────
    st.subheader("🎥 Attendance Session")

    course_code = st.text_input(
        "Course Code",
        value="CS101",
        placeholder="e.g., CS101, SWE301, AI202",
        help="Enter the course code for this attendance session",
    )

    if st.button(
        "🎥  Start Attendance Session",
        use_container_width=True,
        type="primary",
    ):
        selected_course = course_code.strip() if course_code else "GENERAL"
        status_placeholder = st.empty()
        status_placeholder.info(f"📸 Live camera active for course '{selected_course}'... Look at the camera!")
        frame_placeholder = st.empty()

        success, message, recognized = take_attendance_session(
            selected_course,
            frame_placeholder=frame_placeholder,
            status_placeholder=status_placeholder,
        )

        if success:
            st.success(message)

            if recognized:
                st.subheader("✅ Student Attendance Recorded")
                df = pd.DataFrame(recognized)
                df.columns = ["Student ID", "Name", "Course Code", "Time", "Confidence"]
                st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.error(message)

    st.markdown("---")

    # ── Today's Running Total ─────────────────────────────────
    st.subheader("📋 Today's Attendance So Far")

    records = get_today_attendance()
    if records:
        df = pd.DataFrame(records)
        display_df = df[["student_id", "student_name", "course_code", "time", "status"]]
        display_df.columns = ["Student ID", "Name", "Course Code", "Time", "Status"]
        st.dataframe(display_df, use_container_width=True, hide_index=True)
    else:
        st.info("No attendance recorded today yet.")
