# 🎓 AI-Based Smart Attendance Monitoring System

An intelligent, real-time face recognition attendance monitoring system built with **Python**, **OpenCV (Haar Cascade + LBPH)**, and **Streamlit**. This application automates student and employee attendance tracking, prevents proxy/duplicate entries, and generates downloadable CSV attendance reports.
(https://github.com/aniruddhkumars483-aks/AI_SMART_ATTENDANCE_SYSTEM)
---

## 📌 Overview & Problem Statement
Manual attendance methods (roll calls or paper registers) are time-consuming, error-prone, and vulnerable to proxy attendance.  
This **AI-Based Smart Attendance Monitoring System** solves this by using Computer Vision to:
- Automatically detect and recognize faces in real time.
- Log attendance with exact **Date & Timestamp**.
- Provide an interactive web dashboard for registration, live monitoring, and report exporting.

---

## ✨ Key Features
- **🧑‍💻 Student Registration & Auto-Training:** Register new users with Roll Number/ID and Name, capture 25 grayscale face samples via webcam, and automatically train the LBPH AI model.
- **📸 Dual Attendance Modes:**
  - **Webcam Live Mode:** Real-time face detection & recognition with confidence score (%).
  - **Upload Photo Mode:** Upload an image to recognize faces and mark attendance.
- **🚫 Duplicate Prevention:** Automatically ensures a student's attendance is marked **only once per day**.
- **📊 Attendance Dashboard & CSV Export:** Filter attendance records by date, view total counts, and download logs as a `.csv` file.
- **🛡️ Auto-Recovery Cascade Loader:** Automatically locates or downloads `haarcascade_frontalface_default.xml` if missing locally.

---

## 🛠️ Tech Stack & Architecture
- **Programming Language:** Python 3.8+
- **Computer Vision & AI:**
  - **OpenCV (`opencv-contrib-python`)**
  - **Haar Cascade Classifier** (Face Detection)
  - **LBPH (Local Binary Patterns Histograms)** (Face Recognition)
- **Frontend / Web UI:** Streamlit
- **Data Handling & Processing:** Pandas, NumPy, Pillow

---

## 📂 Project Structure
```text
AI_SMART_ATTENDANCE_SYSTEM/
├── app.py                # Streamlit Web Application (UI & Sidebar Navigation)
├── face_engine.py        # Core AI Engine (Face Detection, Training & Recognition)
├── requirements.txt      # Required Python Dependencies
└── README.md             # Project Documentation
```
*(Note: `dataset/`, `attendance/`, `students.csv`, and `trainer.yml` are automatically generated locally when you run the app and register students.)*

---

## ✅ Prerequisites
- **Python 3.8 or higher** installed on your system
- A working **Webcam** (for live face registration & attendance)
- Active internet connection (only on first run if `haarcascade_frontalface_default.xml` needs to be auto-downloaded)

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/aniruddhkumars483-aks/AI_SMART_ATTENDANCE_SYSTEM.git
   cd AI_SMART_ATTENDANCE_SYSTEM
   ```

2. **(Optional) Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Mac/Linux:
   source venv/bin/activate
   ```

3. **Install the required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit application:**
   ```bash
   python -m streamlit run app.py
   ```

5. **Open in Browser:**
   The app will automatically open at `http://localhost:8501`.

---

## 📖 How to Use the Application

1. **Register a Student:**
   - Select **🧑‍💻 Register Student** from the left sidebar.
   - Enter the **Roll Number / Employee ID** and **Full Name**.
   - Click **📷 Register & Capture 25 Face Samples** and look at the camera in good lighting. The AI model will train automatically.
2. **Mark Attendance:**
   - Select **📸 Mark Attendance** from the sidebar.
   - Choose **Webcam Live** (tick *Start Attendance Camera*) or **Upload Photo**.
   - Once recognized, attendance is automatically logged with the current date and time.
3. **View & Export Reports:**
   - Select **📊 Attendance Records** from the sidebar.
   - Filter records by date and click **⬇️ Download Attendance CSV** to export the report.

---

## 🔮 Future Enhancements
- Integration with cloud databases (SQLite / PostgreSQL / Firebase)
- Deep Learning face embeddings (FaceNet / ArcFace) for large-scale accuracy
- Automated email/SMS notifications to absent students
- Admin login & role-based authentication

---

## 👨‍💻 Author & Internship Details
- **Developed By:** Aniruddh Kumar
- **GitHub:** [aniruddhkumars483-aks](https://github.com/aniruddhkumars483-aks)
- **Program:** IBM Internship Project (Python & Artificial Intelligence)
