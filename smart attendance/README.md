# 📸 Smart Attendance System

A **Computer Vision + Face Recognition** based attendance management system built as a university project.

The system uses **OpenCV Haar Cascade** for face detection and **LBPH (Local Binary Patterns Histograms)** for face recognition to automatically identify registered students and record their attendance.

---

## 🔬 Computer Vision Pipeline

```
Camera Input
    ↓
Face Detection  (Haar Cascade Classifier)
    ↓
Image Preprocessing  (Resize → Histogram Equalization → Gaussian Blur)
    ↓
Face Recognition  (LBPH Algorithm)
    ↓
Student Identification  (Match with registered database)
    ↓
Attendance Recording  (Save to SQLite, prevent duplicates)
```

---

## 🛠️ Technology Stack

| Component          | Technology                          |
|--------------------|-------------------------------------|
| User Interface     | Streamlit                           |
| Face Detection     | OpenCV Haar Cascade                 |
| Face Recognition   | OpenCV LBPH (Local Binary Patterns) |
| Image Processing   | OpenCV, Pillow, NumPy               |
| Database           | SQLite                              |
| Data Processing    | Pandas                              |
| Export             | CSV, Excel (openpyxl)               |

---

## 📁 Project Structure

```
smart attendance/
│
├── app.py                              # Main application entry point
├── config.py                           # Configuration and settings
├── requirements.txt                    # Python dependencies
├── README.md                           # This file
│
├── database/
│   ├── __init__.py
│   └── db.py                           # SQLite database setup and operations
│
├── face_recognition_module/
│   ├── __init__.py
│   ├── detector.py                     # Face detection (Haar Cascade)
│   ├── recognizer.py                   # Face recognition (LBPH algorithm)
│   └── utils.py                        # Image preprocessing utilities
│
├── students/
│   ├── __init__.py
│   └── manager.py                      # Student CRUD operations
│
├── attendance/
│   ├── __init__.py
│   └── manager.py                      # Attendance recording and queries
│
├── ui/
│   ├── __init__.py
│   ├── dashboard.py                    # Dashboard page
│   ├── students_page.py               # Student management page
│   ├── attendance_page.py             # Take attendance page (CV pipeline)
│   └── records_page.py                # Attendance records and export page
│
└── data/                               # Auto-created at runtime
    ├── faces/                          # Face images per student
    ├── model/                          # Trained LBPH model files
    └── smart_attendance.db             # SQLite database
```

---

## 📋 Requirements

- **Python 3.8+** (Python 3.9 or 3.10 recommended)
- **Webcam** (built-in or external USB camera)
- **Windows / macOS / Linux**

---

## 🚀 Installation

### 1. Navigate to the project folder

```bash
cd "smart attendance"
```

### 2. (Recommended) Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** We use `opencv-contrib-python` (not `opencv-python`) because the LBPH face recognizer is part of the OpenCV "contrib" (extra) modules.

### 4. Run the application

```bash
streamlit run app.py
```

The application will open automatically in your web browser at `http://localhost:8501`.

---

## 📖 How to Use

### Step 1: Register a Student

1. Go to **👨‍🎓 Students** page
2. Enter a **Student ID** (e.g., `STU001`) and **Name** (e.g., `Ahmed Ali`)
3. Click **Add Student**

### Step 2: Capture Face Images

1. On the same Students page, enter the student ID
2. Click **Capture Face**
3. An **OpenCV camera window** will open
4. Look at the camera — the system will detect your face and capture **30 images**
5. The window closes automatically after capturing enough samples

### Step 3: Train the Recognition Model

1. After capturing face images for all students, click **Train Model**
2. The LBPH algorithm will train on all registered face images
3. You'll see a success message with the number of images and students

### Step 4: Take Attendance

1. Go to **📸 Take Attendance** page
2. Enter the **Course Code** (e.g., `CS101`) and session duration (default: 30 seconds)
3. Click **Start Attendance Session**
4. An **OpenCV camera window** opens showing real-time face detection and recognition:
   - **Green box** = recognized student (shows name and confidence %)
   - **Red box** = unknown face
5. Attendance is recorded automatically for each recognized student with the specified Course Code
6. Duplicate attendance for the same course on the same day is prevented automatically

### Step 5: View and Export Records

1. Go to **📑 Records** page
2. Filter by: Today, Specific Date, Date Range, or All Records
3. Export to **CSV** or **Excel** using the download buttons

---

## ✨ Features

- ✅ **Real-time face detection** using Haar Cascade
- ✅ **Face recognition** using LBPH algorithm
- ✅ **Image preprocessing** (histogram equalization, Gaussian blur)
- ✅ **Automatic attendance recording** with duplicate prevention
- ✅ **Modern web dashboard** with Streamlit
- ✅ **Student management** (add, view, delete)
- ✅ **Attendance filtering** by date/range
- ✅ **Export** to CSV and Excel
- ✅ **SQLite database** (auto-created, no setup needed)
- ✅ **Modular code structure** (easy to understand and modify)

---

## 🧪 LBPH Algorithm Explanation

**Local Binary Patterns Histograms (LBPH)** is a texture-based face recognition algorithm:

1. **Local Binary Pattern**: For each pixel, compare it with its 8 neighbors. If the neighbor is greater than the center pixel, write "1"; otherwise write "0". This creates an 8-bit binary number (0-255) for each pixel.

2. **Histograms**: Divide the face image into a grid of cells (8×8 by default). Compute a histogram of LBP values for each cell.

3. **Feature Vector**: Concatenate all cell histograms into a single feature vector that represents the face.

4. **Recognition**: Compare the feature vector of an unknown face with all trained feature vectors using a distance metric. The smallest distance indicates the best match.

**Why LBPH?**
- Works with small training sets (20-30 images per person)
- Robust to moderate lighting changes
- Fast training and prediction
- Built into OpenCV (no extra installation)
- Easy to explain and understand

---

## 🔧 Configuration

Edit `config.py` to adjust settings:

| Setting               | Default | Description                                    |
|-----------------------|---------|------------------------------------------------|
| `CONFIDENCE_THRESHOLD`| 70      | LBPH distance threshold (lower = stricter)     |
| `NUM_FACE_SAMPLES`    | 30      | Number of face images to capture per student   |
| `CAMERA_INDEX`        | 0       | Camera device index (0 = default webcam)       |
| `FACE_SIZE`           | (200,200)| Standard face image size for processing       |
| `ATTENDANCE_DURATION` | 30      | Default attendance session duration (seconds)  |

---

## ❓ Troubleshooting

| Problem                        | Solution                                                     |
|--------------------------------|--------------------------------------------------------------|
| Camera not opening             | Check webcam connection. Try changing `CAMERA_INDEX` in `config.py` |
| "Model not trained" error      | Go to Students → capture faces → click Train Model          |
| Low recognition accuracy       | Capture more face samples, ensure good lighting              |
| `cv2.face` import error        | Make sure you installed `opencv-contrib-python`, not `opencv-python` |
| Streamlit not found            | Run `pip install streamlit`                                  |

---

## 📄 License

This project is created for educational / university project purposes.
