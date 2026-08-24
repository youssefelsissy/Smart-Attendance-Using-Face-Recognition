"""
Student Management page.

Handles the complete student registration workflow:
    1. Enter student ID and name → Add to database
    2. Capture face images via camera → Save to data/faces/{student_id}/
    3. Train the LBPH model on all registered faces

This page is essential for the Face Recognition pipeline — without
registered face data, the system cannot recognize anyone.
"""

import streamlit as st
import cv2
import os
import shutil
import pandas as pd

from config import FACES_DIR, NUM_FACE_SAMPLES, CAMERA_INDEX
from students.manager import (
    add_student,
    get_all_students,
    delete_student,
    delete_all_students,
    update_face_samples,
    get_student,
)
from face_recognition_module.detector import FaceDetector
from face_recognition_module.recognizer import FaceRecognizer


def capture_faces(student_id, num_samples=NUM_FACE_SAMPLES, frame_placeholder=None, status_placeholder=None, progress_bar=None):
    """
    Open the camera and capture face images for a student.

    Computer Vision Pipeline (Registration):
        1. Open camera
        2. Detect face using Haar Cascade
        3. Verify face is not already registered under another student account
        4. Crop and save grayscale face images to disk
        5. Repeat until enough samples are captured

    Displays real-time video feed directly in the browser.

    Args:
        student_id: ID of the student being registered
        num_samples: Number of face images to capture
        frame_placeholder: Streamlit placeholder for live video frame
        status_placeholder: Streamlit placeholder for status text
        progress_bar: Streamlit progress bar component

    Returns:
        tuple: (success: bool, message: str)
    """
    detector = FaceDetector()
    recognizer = FaceRecognizer()

    # If recognizer is not yet trained, check if other students have face data and train
    if not recognizer.is_trained and os.path.exists(FACES_DIR):
        other_dirs = [
            d for d in os.listdir(FACES_DIR)
            if os.path.isdir(os.path.join(FACES_DIR, d))
            and d.lower() != student_id.lower()
            and len(os.listdir(os.path.join(FACES_DIR, d))) > 0
        ]
        if other_dirs:
            recognizer.train()

    # Try DirectShow on Windows for fast instant startup, fallback to default
    cam = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cam.isOpened():
        cam = cv2.VideoCapture(CAMERA_INDEX)

    if not cam.isOpened():
        return False, "Could not open camera. Check your webcam connection and Windows privacy permissions."

    face_dir = os.path.join(FACES_DIR, student_id)
    os.makedirs(face_dir, exist_ok=True)

    sample_count = 0
    duplicate_match_counts = {}

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        # Detect faces in the current frame
        face_results = detector.detect_and_crop(frame)

        for face_img, (x, y, w, h) in face_results:
            # ── Check for duplicate face against existing registered students ──
            if recognizer.is_trained:
                matched_id, distance = recognizer.recognize(face_img)
                if matched_id and matched_id.lower() != student_id.lower():
                    duplicate_match_counts[matched_id] = duplicate_match_counts.get(matched_id, 0) + 1
                    # If this face consistently matches an existing student (3 positive frames)
                    if duplicate_match_counts[matched_id] >= 3:
                        cam.release()
                        # Clean up any captured face samples for this student
                        if os.path.exists(face_dir):
                            shutil.rmtree(face_dir)
                            os.makedirs(face_dir, exist_ok=True)
                        update_face_samples(student_id, 0)

                        existing_stu = get_student(matched_id)
                        existing_name = existing_stu["name"] if existing_stu else matched_id
                        return (
                            False,
                            f"⚠️ Duplicate Face Detected! This face is already registered for student '{existing_name}' (ID: {matched_id}). A person cannot be registered under multiple accounts.",
                        )

            sample_count += 1

            # Save the cropped grayscale face image
            img_path = os.path.join(face_dir, f"face_{sample_count}.jpg")
            cv2.imwrite(img_path, face_img)

            # Draw green box around detected face
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"Sample {sample_count}/{num_samples}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

        # Show instructions on frame
        cv2.putText(
            frame,
            f"Capturing: {sample_count}/{num_samples}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        # Render live video directly inside Streamlit browser page
        if frame_placeholder is not None:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

        if progress_bar is not None:
            progress_bar.progress(min(1.0, sample_count / num_samples))

        if status_placeholder is not None:
            status_placeholder.info(f"📸 Capturing face samples: {sample_count}/{num_samples}")

        if sample_count >= num_samples:
            break

    cam.release()

    if sample_count > 0:
        update_face_samples(student_id, sample_count)
        # Automatically update model with the new face data
        try:
            recognizer.train()
        except Exception:
            pass
        return True, f"Captured {sample_count} face images for student {student_id}."
    return False, "No face images were captured."


def render():
    """Render the student management page."""

    st.title("👨‍🎓 Student Management")
    st.markdown(
        "Register students, capture their face images, "
        "and train the recognition model."
    )
    st.markdown("---")

    # ── Registration Section ──────────────────────────────────
    st.subheader("➕ Register New Student")

    st.markdown(
        """
        **Registration Steps:**
        1. Enter student ID and name, then click **Add Student**
        2. Click **Capture Face** to open the camera and record face images
        3. Click **Train Model** to train the face recognition system
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        student_id = st.text_input(
            "Student ID", placeholder="e.g., STU001"
        )
    with col2:
        student_name = st.text_input(
            "Student Name", placeholder="e.g., Ahmed Ali"
        )

    btn_col1, btn_col2, btn_col3 = st.columns(3)

    with btn_col1:
        if st.button("1️⃣  Add Student", use_container_width=True):
            if not student_id or not student_name:
                st.error("Please enter both Student ID and Name.")
            else:
                success, msg = add_student(
                    student_id.strip(), student_name.strip()
                )
                if success:
                    st.success(msg)
                else:
                    st.warning(msg)

    with btn_col2:
        if st.button("2️⃣  Capture Face", use_container_width=True):
            sid = student_id.strip() if student_id else ""
            if not sid:
                st.error("Enter a Student ID first.")
            else:
                student = get_student(sid)
                if not student:
                    st.error(
                        f"Student '{sid}' not found. Click 'Add Student' first."
                    )
                else:
                    samples_msg = (
                        f"Updating face images for '{student['name']}' (already has {student['face_samples']} samples)..."
                        if student.get("face_samples", 0) > 0
                        else "Look at the camera to capture face images..."
                    )
                    status_placeholder = st.empty()
                    status_placeholder.info(f"📸 Camera active. {samples_msg}")
                    progress_bar = st.progress(0.0)
                    frame_placeholder = st.empty()

                    success, msg = capture_faces(
                        sid,
                        frame_placeholder=frame_placeholder,
                        status_placeholder=status_placeholder,
                        progress_bar=progress_bar,
                    )
                    status_placeholder.empty()
                    progress_bar.empty()
                    frame_placeholder.empty()
                    if success:
                        st.success(msg)
                    else:
                        st.error(msg)

    with btn_col3:
        if st.button("3️⃣  Train Model", use_container_width=True):
            with st.spinner("Training face recognition model..."):
                recognizer = FaceRecognizer()
                success, msg = recognizer.train()
            if success:
                st.success(msg)
            else:
                st.error(msg)

    st.markdown("---")

    # ── Registered Students Table ─────────────────────────────
    st.subheader("📋 Registered Students")

    students = get_all_students()

    if students:
        df = pd.DataFrame(students)
        display_df = df[["student_id", "name", "face_samples", "registered_at"]]
        display_df.columns = [
            "Student ID",
            "Name",
            "Face Samples",
            "Registered At",
        ]
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        # ── Delete Student ────────────────────────────────────
        st.markdown("---")
        st.subheader("🗑️ Remove Students")

        del_col1, del_col2 = st.columns([2, 1])

        with del_col1:
            options = [
                f"{s['student_id']} — {s['name']}" for s in students
            ]
            selected = st.selectbox("Select a student to remove:", options)

            if st.button("🗑️ Delete Selected Student", type="secondary", use_container_width=True):
                sid = selected.split(" — ")[0]
                success, msg = delete_student(sid)
                if success:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

        with del_col2:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("⚠️ Delete All Students", type="secondary", use_container_width=True):
                success, msg = delete_all_students()
                if success:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)
    else:
        st.info(
            "No students registered yet. "
            "Use the form above to add students."
        )
