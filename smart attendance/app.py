"""
Smart Attendance System
=======================
A Computer Vision + Face Recognition based attendance system.

Technology Stack:
    - Streamlit       → Modern web UI
    - OpenCV          → Camera input, face detection (Haar Cascade)
    - LBPH Algorithm  → Face recognition (Local Binary Patterns Histograms)
    - SQLite          → Local database
    - Pandas          → Data processing and export

Run with:
    streamlit run app.py
"""

import streamlit as st
from database.db import init_db
from ui import dashboard, students_page, attendance_page, records_page

# ──────────────────────────────────────────────────────────────
# Initialize database (creates tables on first run)
# ──────────────────────────────────────────────────────────────
init_db()

# ──────────────────────────────────────────────────────────────
# Streamlit Page Configuration
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Attendance",
    layout="wide",
    initial_sidebar_state="expanded"  
)

# ──────────────────────────────────────────────────────────────
# Custom CSS for a cleaner modern look
# ──────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    [data-testid="stSidebar"] * {
        color: #e0e0e0 !important;
    }

    /* Metric card styling (Fixed contrast for light backgrounds) */
    [data-testid="stMetric"] {
        background-color: #1e1e2f !important;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    
    [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
        color: #ffffff !important;
    }

    /* Button styling */
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }

    /* Dataframe styling */
    .stDataFrame {
        border-radius: 8px;
    }

    /* Header styling */
    h1 {
        color: #1a1a2e;
    }

    /* Keep header active so sidebar toggle button functions properly */
    header[data-testid="stHeader"] {
        background-color: transparent !important;
    }

    /* Hide unnecessary footer/deploy buttons only */
    .stDeployButton {
        display: none !important;
    }
    footer {
        visibility: hidden !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────────────────────
# Sidebar Navigation
# ──────────────────────────────────────────────────────────────
st.sidebar.title("📸 Smart Attendance")
st.sidebar.markdown("*Computer Vision + Face Recognition*")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Dashboard", "👨‍🎓 Students", "📸 Take Attendance", "📑 Records"],
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    **How to use:**
    1. Register students in **Students**
    2. Capture face images via camera
    3. Train the recognition model
    4. Take attendance in **Take Attendance**
    5. View records in **Records**
    """
)
st.sidebar.markdown("---")
st.sidebar.caption("Smart Attendance System v1.0")

# ──────────────────────────────────────────────────────────────
# Page Routing
# ──────────────────────────────────────────────────────────────
if page == "🏠 Dashboard":
    dashboard.render()
elif page == "👨‍🎓 Students":
    students_page.render()
elif page == "📸 Take Attendance":
    attendance_page.render()
elif page == "📑 Records":
    records_page.render()