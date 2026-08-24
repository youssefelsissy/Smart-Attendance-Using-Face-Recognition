"""
Attendance management module.
Handles recording attendance, querying records, and exporting data.
"""

import pandas as pd
from datetime import datetime, date
from io import BytesIO
from database.db import get_connection


def record_attendance(student_id, student_name, course_code="N/A"):
    """
    Record attendance for a recognized student.

    Uses INSERT OR IGNORE with a UNIQUE(student_id, course_code, date) constraint
    to automatically prevent duplicate attendance for the same course on the same day.

    Args:
        student_id: The recognized student's ID
        student_name: The student's name
        course_code: The course code (e.g., CS101)

    Returns:
        bool: True if recorded (or already exists), False on error
    """
    today = date.today().isoformat()
    now = datetime.now().strftime("%H:%M:%S")

    conn = get_connection()
    try:
        conn.execute(
            """INSERT OR IGNORE INTO attendance
               (student_id, student_name, course_code, date, time, status)
               VALUES (?, ?, ?, ?, ?, 'Present')""",
            (student_id, student_name, course_code, today, now),
        )
        conn.commit()
        return True
    except Exception:
        return False
    finally:
        conn.close()


def is_already_marked(student_id, course_code=None):
    """Check if attendance is already recorded for a student (and optional course) today."""
    today = date.today().isoformat()
    conn = get_connection()
    if course_code:
        row = conn.execute(
            "SELECT id FROM attendance WHERE student_id = ? AND course_code = ? AND date = ?",
            (student_id, course_code, today),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT id FROM attendance WHERE student_id = ? AND date = ?",
            (student_id, today),
        ).fetchone()
    conn.close()
    return row is not None


def get_today_attendance():
    """Get all attendance records for today."""
    today = date.today().isoformat()
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM attendance WHERE date = ? ORDER BY time DESC",
        (today,),
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_attendance_by_date(target_date):
    """Get attendance records for a specific date (ISO format string)."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM attendance WHERE date = ? ORDER BY time DESC",
        (target_date,),
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_attendance_by_range(start_date, end_date):
    """Get attendance records between two dates (inclusive)."""
    conn = get_connection()
    rows = conn.execute(
        """SELECT * FROM attendance
           WHERE date BETWEEN ? AND ?
           ORDER BY date DESC, time DESC""",
        (start_date, end_date),
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_all_attendance():
    """Get all attendance records ever recorded."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM attendance ORDER BY date DESC, time DESC"
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_today_stats():
    """
    Get attendance statistics for the dashboard.

    Returns:
        dict with keys: total_students, present_today, absent_today,
                        percentage, total_records
    """
    from students.manager import get_student_count

    today = date.today().isoformat()
    conn = get_connection()

    present_count = conn.execute(
        "SELECT COUNT(DISTINCT student_id) FROM attendance WHERE date = ?",
        (today,),
    ).fetchone()[0]

    total_records = conn.execute(
        "SELECT COUNT(*) FROM attendance"
    ).fetchone()[0]

    conn.close()

    total_students = get_student_count()
    percentage = (
        round(present_count / total_students * 100, 1)
        if total_students > 0
        else 0
    )

    return {
        "total_students": total_students,
        "present_today": present_count,
        "absent_today": total_students - present_count,
        "percentage": percentage,
        "total_records": total_records,
    }


def export_to_csv(records):
    """Convert attendance records to a CSV string for download."""
    if not records:
        return None
    df = pd.DataFrame(records)
    # Remove internal 'id' column
    if "id" in df.columns:
        df = df.drop(columns=["id"])
    desired_cols = ["student_id", "student_name", "course_code", "date", "time", "status"]
    cols = [c for c in desired_cols if c in df.columns] + [c for c in df.columns if c not in desired_cols]
    df = df[cols]
    return df.to_csv(index=False)


def export_to_excel(records):
    """Convert attendance records to Excel bytes for download."""
    if not records:
        return None
    df = pd.DataFrame(records)
    if "id" in df.columns:
        df = df.drop(columns=["id"])
    desired_cols = ["student_id", "student_name", "course_code", "date", "time", "status"]
    cols = [c for c in desired_cols if c in df.columns] + [c for c in df.columns if c not in desired_cols]
    df = df[cols]
    buffer = BytesIO()
    df.to_excel(buffer, index=False, engine="openpyxl")
    return buffer.getvalue()
