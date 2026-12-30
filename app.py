import os
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from datetime import datetime
from face_engine import (
    DATASET_DIR,
    TRAINER_FILE,
    ATTENDANCE_LOG,
    face_cascade,
    load_students,
    add_student,
    train_model,
    recognize_faces_in_frame,
)

st.set_page_config(page_title="AI Smart Attendance System", layout="wide")
st.title("🎓 AI-Based Smart Attendance Monitoring System")
st.markdown("Real-time Face Recognition using **OpenCV (LBPH)** & **Streamlit**")

tab1, tab2, tab3 = st.tabs(["📸 Mark Attendance", "🧑‍💻 Register Student", "📊 Attendance Records"])

# -------------------- TAB 1: MARK ATTENDANCE --------------------
with tab1:
    st.subheader("Live Face Recognition Attendance")

    if not os.path.exists(TRAINER_FILE):
        st.warning("Abhi AI model trained nahi hai! Pehle 'Register Student' tab mein jaakar kam se kam 1 student register karein.")
    else:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(TRAINER_FILE)
        students_df = load_students()

        input_mode = st.radio("Select Input Mode", ["Webcam Live", "Upload Photo"], horizontal=True)

        if input_mode == "Webcam Live":
            run_cam = st.checkbox("Start Attendance Camera")
            frame_window = st.empty()
            status_box = st.empty()

            if run_cam:
                cap = cv2.VideoCapture(0)
                try:
                    while run_cam:
                        ret, frame = cap.read()
                        if not ret:
                            st.error("Webcam access nahi ho pa raha hai. Camera permission check karein.")
                            break

                        annotated, msgs = recognize_faces_in_frame(frame, recognizer, students_df)
                        rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                        frame_window.image(rgb_frame, channels="RGB", use_container_width=True)

                        if msgs:
                            status_box.success(" | ".join(set(msgs)))
                finally:
                    cap.release()

        else:
            uploaded_img = st.file_uploader("Upload Student Photo", type=["jpg", "jpeg", "png"])
            if uploaded_img:
                pil_img = Image.open(uploaded_img).convert("RGB")
                bgr_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                annotated, msgs = recognize_faces_in_frame(bgr_img, recognizer, students_df)
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
                if msgs:
                    for m in set(msgs):
                        st.success(m)
                else:
                    st.info("Koi registered face recognize nahi hua.")

# -------------------- TAB 2: REGISTER STUDENT --------------------
with tab2:
    st.subheader("Register New Student & Train AI Model")

    col1, col2 = st.columns(2)
    with col1:
        roll_no = st.text_input("Roll Number / Employee ID", placeholder="e.g., IBM101")
    with col2:
        name = st.text_input("Full Name", placeholder="e.g., Rahul Sharma")

    capture_btn = st.button("📷 Capture 25 Face Samples & Train Model")
    cam_preview = st.empty()
    progress_bar = st.empty()

    if capture_btn:
        if not roll_no or not name:
            st.error("Please Roll Number aur Name dono enter karein.")
        else:
            student_id = add_student(roll_no.strip(), name.strip())
            cap = cv2.VideoCapture(0)
            count = 0
            bar = progress_bar.progress(0)

            try:
                while count < 25:
                    ret, frame = cap.read()
                    if not ret:
                        st.error("Webcam open nahi ho raha!")
                        break

                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

                    for (x, y, w, h) in faces:
                        count += 1
                        face_crop = cv2.resize(gray[y:y + h, x:x + w], (200, 200))
                        file_path = os.path.join(DATASET_DIR, f"User.{student_id}.{count}.jpg")
                        cv2.imwrite(file_path, face_crop)

                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                        cv2.putText(frame, f"Sample {count}/25", (x, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        bar.progress(min(count / 25, 1.0))
                        if count >= 25:
                            break

                    cam_preview.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")
            finally:
                cap.release()

            if count > 0:
                success, msg = train_model()
                if success:
                    st.success(f"{name} registered! {msg}")
                else:
                    st.error(msg)

    st.divider()
    st.write("📋 **Registered Students List:**")
    st.dataframe(load_students(), use_container_width=True, hide_index=True)

# -------------------- TAB 3: ATTENDANCE RECORDS --------------------
with tab3:
    st.subheader("Attendance Logs & Export")

    if os.path.exists(ATTENDANCE_LOG):
        att_df = pd.read_csv(ATTENDANCE_LOG)
        dates = sorted(att_df["Date"].unique(), reverse=True)
        selected_date = st.selectbox("Filter by Date", ["All Dates"] + list(dates))

        filtered_df = att_df if selected_date == "All Dates" else att_df[att_df["Date"] == selected_date]

        c1, c2 = st.columns(2)
        c1.metric("Total Present Records", len(filtered_df))
        c2.metric("Registered Students", len(load_students()))

        st.dataframe(filtered_df, use_container_width=True, hide_index=True)

        csv_data = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Attendance CSV",
            data=csv_data,
            file_name=f"attendance_{selected_date}.csv",
            mime="text/csv",
        )
    else:
        st.info("Abhi tak koi attendance mark nahi hui hai.")