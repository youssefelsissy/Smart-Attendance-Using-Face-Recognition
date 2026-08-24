"""
Database module for Smart Attendance System.
Handles SQLite database initialization and all CRUD operations.
"""

import sqlite3
from config import DB_PATH


def get_connection():
    """
    Get a connection to the SQLite database.
    Uses Row factory so results can be accessed by column name.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """
    Initialize the database and create tables if they don't exist.
    Called once when the application starts.
    """
    conn = get_connection()
    cursor = conn.cursor()

    # Students table — stores registered student information
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id      TEXT    UNIQUE NOT NULL COLLATE NOCASE,
            name            TEXT    NOT NULL,
            face_samples    INTEGER DEFAULT 0,
            registered_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Attendance table — stores daily attendance records
    # UNIQUE constraint on (student_id, course_code, date) prevents duplicate attendance per course per day
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id      TEXT    NOT NULL,
            student_name    TEXT    NOT NULL,
            course_code     TEXT    NOT NULL DEFAULT 'N/A',
            date            TEXT    NOT NULL,
            time            TEXT    NOT NULL,
            status          TEXT    DEFAULT 'Present',
            UNIQUE(student_id, course_code, date),
            FOREIGN KEY (student_id) REFERENCES students(student_id)
        )
    """)

    # Migration check: Ensure course_code column exists if table was created previously
    cursor.execute("PRAGMA table_info(attendance)")
    columns = [col[1] for col in cursor.fetchall()]
    if "course_code" not in columns:
        cursor.execute("ALTER TABLE attendance ADD COLUMN course_code TEXT NOT NULL DEFAULT 'N/A'")

    conn.commit()
    conn.close()
