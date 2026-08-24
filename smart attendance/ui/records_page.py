"""
Attendance Records page.
View, filter, and export attendance data.
"""

import streamlit as st
import pandas as pd
from datetime import date, timedelta

from attendance.manager import (
    get_attendance_by_date,
    get_attendance_by_range,
    get_all_attendance,
    export_to_csv,
    export_to_excel,
)


def render():
    """Render the attendance records page."""

    st.title("📑 Attendance Records")
    st.markdown("View and export attendance history.")
    st.markdown("---")

    # ── Filter Controls ───────────────────────────────────────
    st.subheader("🔍 Filter Records")

    filter_type = st.radio(
        "Filter by:",
        ["Today", "Specific Date", "Date Range", "All Records"],
        horizontal=True,
    )

    records = []

    if filter_type == "Today":
        records = get_attendance_by_date(date.today().isoformat())

    elif filter_type == "Specific Date":
        selected_date = st.date_input("Select Date", date.today())
        records = get_attendance_by_date(selected_date.isoformat())

    elif filter_type == "Date Range":
        col1, col2 = st.columns(2)
        with col1:
            start = st.date_input(
                "Start Date", date.today() - timedelta(days=7)
            )
        with col2:
            end = st.date_input("End Date", date.today())
        records = get_attendance_by_range(
            start.isoformat(), end.isoformat()
        )

    elif filter_type == "All Records":
        records = get_all_attendance()

    st.markdown("---")

    # ── Display Records ───────────────────────────────────────
    if records:
        df = pd.DataFrame(records)
        display_df = df[
            ["student_id", "student_name", "course_code", "date", "time", "status"]
        ]
        display_df.columns = [
            "Student ID",
            "Name",
            "Course Code",
            "Date",
            "Time",
            "Status",
        ]

        st.subheader(f"📋 Records ({len(records)} entries)")
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        # ── Export Buttons ────────────────────────────────────
        st.markdown("---")
        st.subheader("📥 Export")

        col1, col2 = st.columns(2)

        with col1:
            csv_data = export_to_csv(records)
            if csv_data:
                st.download_button(
                    label="📄  Download CSV",
                    data=csv_data,
                    file_name=f"attendance_{date.today().isoformat()}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        with col2:
            excel_data = export_to_excel(records)
            if excel_data:
                st.download_button(
                    label="📊  Download Excel",
                    data=excel_data,
                    file_name=f"attendance_{date.today().isoformat()}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
    else:
        st.info("No attendance records found for the selected filter.")
