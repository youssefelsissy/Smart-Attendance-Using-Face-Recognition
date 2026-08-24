"""
Dashboard page — shows attendance overview and statistics.
"""

import streamlit as st
import pandas as pd
from attendance.manager import get_today_stats, get_today_attendance


def render():
    """Render the dashboard page."""

    st.title("📊 Dashboard")
    st.markdown("Overview of today's attendance and system statistics.")
    st.markdown("---")

    # ── Metric Cards ──────────────────────────────────────────
    stats = get_today_stats()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="👥 Total Students",
            value=stats["total_students"],
        )
    with col2:
        st.metric(
            label="✅ Present Today",
            value=stats["present_today"],
        )
    with col3:
        st.metric(
            label="❌ Absent Today",
            value=stats["absent_today"],
        )
    with col4:
        st.metric(
            label="📈 Attendance %",
            value=f"{stats['percentage']}%",
        )

    st.markdown("---")

    # ── Today's Attendance Table ──────────────────────────────
    st.subheader("📋 Today's Attendance")

    records = get_today_attendance()

    if records:
        df = pd.DataFrame(records)
        display_df = df[["student_id", "student_name", "course_code", "time", "status"]]
        display_df.columns = ["Student ID", "Name", "Course Code", "Time", "Status"]
        st.dataframe(display_df, use_container_width=True, hide_index=True)
    else:
        st.info(
            "No attendance records for today. "
            "Go to **Take Attendance** to start a session."
        )

    # ── Quick Stats ───────────────────────────────────────────
    st.markdown("---")
    st.caption(
        f"Total attendance records in database: {stats['total_records']}"
    )
