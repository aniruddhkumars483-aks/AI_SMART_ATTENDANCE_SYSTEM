import os
import cv2
import urllib.request
import numpy as np
import pandas as pd
from datetime import datetime

DATASET_DIR = "dataset"
ATTENDANCE_DIR = "attendance"
STUDENTS_FILE = "students.csv"
TRAINER_FILE = "trainer.yml"
ATTENDANCE_LOG = os.path.join(ATTENDANCE_DIR, "attendance_log.csv")
CASCADE_FILE = "haarcascade_frontalface_default.xml"
CASCADE_URL = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(ATTENDANCE_DIR, exist_ok=True)


def load_face_cascade():
    # 1. OpenCV built-in path check karein
    if hasattr(cv2, "data"):
        builtin_path = os.path.join(cv2.data.haarcascades, CASCADE_FILE)
        if os.path.exists(builtin_path):
            cascade = cv2.CascadeClassifier(builtin_path)
            if not cascade.empty():
                return cascade

    # 2. Local project folder check karein, warna auto-download karein
    if not os.path.exists(CASCADE_FILE):
        urllib.request.urlretrieve(CASCADE_URL, CASCADE_FILE)

    cascade = cv2.CascadeClassifier(CASCADE_FILE)
    if cascade.empty():
        raise RuntimeError("Face cascade XML load nahi ho pa rahi hai.")
    return cascade


face_cascade = load_face_cascade()


def load_students():
    if os.path.exists(STUDENTS_FILE):
        return pd.read_csv(STUDENTS_FILE)
    return pd.DataFrame(columns=["ID", "Roll_No", "Name"])


def add_student(roll_no, name):
    df = load_students()
    if not df.empty and str(roll_no) in df["Roll_No"].astype(str).values:
        existing_id = int(df.loc[df["Roll_No"].astype(str) == str(roll_no), "ID"].iloc[0])
        return existing_id

    new_id = 1 if df.empty else int(df["ID"].max()) + 1
    new_row = pd.DataFrame([{"ID": new_id, "Roll_No": str(roll_no), "Name": name}])
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(STUDENTS_FILE, index=False)
    return new_id


def train_model():
    """Dataset folder ke sabhi faces se LBPH AI model train karta hai."""
    image_paths = [
        os.path.join(DATASET_DIR, f)
        for f in os.listdir(DATASET_DIR)
        if f.endswith((".jpg", ".png"))
    ]

    if not image_paths:
        return False, "Dataset empty hai! Pehle kisi student ko register karein."

    faces = []
    ids = []

    for path in image_paths:
        gray_img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray_img is None:
            continue
        filename = os.path.basename(path)
        student_id = int(filename.split(".")[1])
        faces.append(gray_img)
        ids.append(student_id)

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(ids))
    recognizer.save(TRAINER_FILE)
    return True, f"Model successfully trained on {len(faces)} face samples!"


def mark_attendance(student_id):
    """Aaj ki date ke liye attendance mark karta hai (duplicate prevent karke)."""
    students_df = load_students()
    match = students_df[students_df["ID"] == student_id]
    if match.empty:
        return None

    roll_no = str(match["Roll_No"].iloc[0])
    name = str(match["Name"].iloc[0])
    today = datetime.now().strftime("%Y-%m-%d")
    now_time = datetime.now().strftime("%H:%M:%S")

    if os.path.exists(ATTENDANCE_LOG):
        att_df = pd.read_csv(ATTENDANCE_LOG)
    else:
        att_df = pd.DataFrame(columns=["Date", "Time", "Roll_No", "Name", "Status"])

    already_marked = (
        (att_df["Date"] == today) & (att_df["Roll_No"].astype(str) == roll_no)
    ).any()

    if not already_marked:
        new_entry = pd.DataFrame([{
            "Date": today,
            "Time": now_time,
            "Roll_No": roll_no,
            "Name": name,
            "Status": "Present",
        }])
        att_df = pd.concat([att_df, new_entry], ignore_index=True)
        att_df.to_csv(ATTENDANCE_LOG, index=False)
        return f"Marked Present: {name} ({roll_no})"

    return f"Already Marked Today: {name}"


def recognize_faces_in_frame(frame_bgr, recognizer, students_df):
    """Frame mein faces detect aur recognize karta hai."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
    annotated = frame_bgr.copy()
    messages = []

    for (x, y, w, h) in faces:
        roi_gray = cv2.resize(gray[y:y + h, x:x + w], (200, 200))
        student_id, confidence = recognizer.predict(roi_gray)

        if confidence < 75:
            match = students_df[students_df["ID"] == student_id]
            if not match.empty:
                name = str(match["Name"].iloc[0])
                match_pct = max(0, min(100, int(100 - confidence)))
                label = f"{name} ({match_pct}%)"
                color = (0, 255, 0)
                msg = mark_attendance(student_id)
                if msg:
                    messages.append(msg)
            else:
                label = "Unknown"
                color = (0, 0, 255)
        else:
            label = "Unknown"
            color = (0, 0, 255)

        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            annotated,
            label,
            (x, max(25, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )

    return annotated, messages