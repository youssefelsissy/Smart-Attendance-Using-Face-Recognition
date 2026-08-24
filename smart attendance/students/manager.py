"""
Student management module.
Handles adding, viewing, updating, and deleting student records.
"""

import os
import shutil
from database.db import get_connection
from config import FACES_DIR


def add_student(student_id, name):
    """
    Register a new student in the database.
    Prevents duplicate registration by checking if the student ID or Name
    is already registered.

    Args:
        student_id: Unique student enrollment ID
        name: Student full name

    Returns:
        tuple: (success: bool, message: str)
    """
    clean_id = student_id.strip()
    clean_name = name.strip()

    conn = get_connection()
    try:
        # Check if student ID already exists (case-insensitive)
        existing_id = conn.execute(
            "SELECT student_id, name FROM students WHERE LOWER(student_id) = LOWER(?)",
            (clean_id,),
        ).fetchone()

        if existing_id:
            return (
                False,
                f"⚠️ Student ID '{clean_id}' is already registered for student '{existing_id['name']}'.",
            )

        # Check if student Name already exists (case-insensitive)
        existing_name = conn.execute(
            "SELECT student_id, name FROM students WHERE LOWER(name) = LOWER(?)",
            (clean_name,),
        ).fetchone()

        if existing_name:
            return (
                False,
                f"⚠️ Student '{clean_name}' is already registered with ID '{existing_name['student_id']}'.",
            )

        conn.execute(
            "INSERT INTO students (student_id, name) VALUES (?, ?)",
            (clean_id, clean_name),
        )
        conn.commit()

        # Create a directory to store this student's face images
        face_dir = os.path.join(FACES_DIR, clean_id)
        os.makedirs(face_dir, exist_ok=True)

        return True, f"Student '{clean_name}' (ID: {clean_id}) added successfully."
    except Exception as e:
        if "UNIQUE" in str(e).upper():
            return False, f"⚠️ Student ID '{clean_id}' is already registered."
        return False, f"Error adding student: {e}"
    finally:
        conn.close()


def get_all_students():
    """Get all registered students, ordered by registration date (newest first)."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM students ORDER BY registered_at DESC"
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_student(student_id):
    """
    Get a single student by their ID (case-insensitive).

    Returns:
        dict with student info, or None if not found
    """
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM students WHERE LOWER(student_id) = LOWER(?)",
        (student_id.strip(),),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def update_face_samples(student_id, count):
    """Update the recorded number of face samples for a student."""
    conn = get_connection()
    conn.execute(
        "UPDATE students SET face_samples = ? WHERE student_id = ?",
        (count, student_id),
    )
    conn.commit()
    conn.close()


def delete_student(student_id):
    """
    Delete a student and all their associated data:
    - Database records (student + attendance)
    - Face image files
    - Automatically retrains or resets the recognition model

    Returns:
        tuple: (success: bool, message: str)
    """
    clean_id = student_id.strip()
    conn = get_connection()
    try:
        # Delete attendance records for this student
        conn.execute(
            "DELETE FROM attendance WHERE LOWER(student_id) = LOWER(?)", (clean_id,)
        )
        # Delete student record
        conn.execute(
            "DELETE FROM students WHERE LOWER(student_id) = LOWER(?)", (clean_id,)
        )
        conn.commit()

        # Remove face images directory
        face_dir = os.path.join(FACES_DIR, clean_id)
        if os.path.exists(face_dir):
            shutil.rmtree(face_dir)

        # Retrain or reset the model immediately
        from face_recognition_module.recognizer import FaceRecognizer
        recognizer = FaceRecognizer()
        recognizer.train()

        return True, f"Student '{clean_id}' deleted successfully."
    except Exception as e:
        return False, f"Error deleting student: {e}"
    finally:
        conn.close()


def delete_all_students():
    """
    Delete all students and their associated data:
    - Database records (all students + attendance)
    - All face image files
    - Clears and resets the recognition model completely

    Returns:
        tuple: (success: bool, message: str)
    """
    conn = get_connection()
    try:
        conn.execute("DELETE FROM attendance")
        conn.execute("DELETE FROM students")
        conn.commit()

        # Remove all student face folders
        if os.path.exists(FACES_DIR):
            shutil.rmtree(FACES_DIR)
            os.makedirs(FACES_DIR, exist_ok=True)

        # Clear and reset trained model
        from face_recognition_module.recognizer import FaceRecognizer
        recognizer = FaceRecognizer()
        recognizer.clear_model()

        return True, "All registered students and face models deleted successfully."
    except Exception as e:
        return False, f"Error deleting all students: {e}"
    finally:
        conn.close()


def get_student_count():
    """Get total number of registered students."""
    conn = get_connection()
    count = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    conn.close()
    return count
