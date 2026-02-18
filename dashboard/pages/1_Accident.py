import os
import streamlit as st
import pymysql
import smtplib
from email.message import EmailMessage
from ultralytics import YOLO
from datetime import datetime
import cv2
import numpy as np
from dotenv import load_dotenv

load_dotenv()

# ===============================
# CONFIG
# ===============================
MODEL_PATH = "../models/accident_yolov8_best.pt"
CONF_THRESHOLD = 0.25

# ===============================
# DB CONNECTION
# ===============================
def get_connection():
    return pymysql.connect(
        host=os.getenv("DB_HOST"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database="urbanbot"
    )

# ===============================
# EMAIL CONFIG
# ===============================
EMAIL_USER = os.getenv("EMAIL_USER")
EMAIL_PASS = os.getenv("EMAIL_PASS")
EMAIL_RECEIVER = os.getenv("EMAIL_RECEIVER")

def send_email_alert(subject, body):
    if not EMAIL_USER or not EMAIL_PASS or not EMAIL_RECEIVER:
        return False

    try:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = EMAIL_USER
        msg["To"] = EMAIL_RECEIVER
        msg.set_content(body)

        with smtplib.SMTP("smtp.gmail.com", 587) as server:
            server.starttls()
            server.login(EMAIL_USER, EMAIL_PASS)
            server.send_message(msg)

        return True

    except:
        return False

# ===============================
# LOAD MODEL
# ===============================
@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

model = load_model()

# ===============================
# UI
# ===============================
st.set_page_config(page_title="Accident Detection", layout="wide")
st.title("🚑 Accident Detection System")

CITY_DATA = {
    "Chennai": ["Anna Nager", "Central", "T Nager", "Koyambedu"],
    "Delhi": ["Connaught Place", "Dwarka", "Saket"],
    "Bengaluru": ["Electronic City", "Whitefield", "Hebbal Flyover"],
    "Hyderabad": ["Hitech City", "Gachibowli", "Madhapur", "Kukatpally"],
    "Mumbai": ["Bandra Kurla Complex", "Andheri East", "Dadar"],
}

col1, col2 = st.columns(2)

with col1:
    city = st.selectbox("City", CITY_DATA.keys())
    area = st.selectbox("Area", CITY_DATA[city])
    latitude = st.number_input("Latitude", value=13.0827)
    longitude = st.number_input("Longitude", value=80.2707)
    image_file = st.file_uploader("Upload Accident Image", ["jpg","jpeg","png"])

with col2:
    st.subheader("Detection Preview")
    preview = st.empty()

# ===============================
# DETECTION LOGIC
# ===============================
if image_file and st.button("🚨 Detect Accident"):

    img_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
    image = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)

    results = model.predict(image, conf=CONF_THRESHOLD)
    boxes = results[0].boxes
    vehicle_count = len(boxes)
    avg_conf = float(boxes.conf.mean()) if vehicle_count > 0 else 0.0

    # Severity Logic
    if vehicle_count == 0:
        severity = "low"
    elif vehicle_count <= 2:
        severity = "medium"
    else:
        severity = "high"

    # Metrics
    c1, c2, c3 = st.columns(3)
    c1.metric("Vehicles Detected", vehicle_count)
    c2.metric("Confidence", f"{avg_conf:.2f}")
    c3.metric("Severity", severity.upper())

    # Show annotated image
    annotated = results[0].plot()
    preview.image(annotated, channels="BGR", use_container_width=True)

    # ===============================
    # EMAIL ALERT LOGIC
    # ===============================
    alert_sent = 0
    if severity == "high":
        sent = send_email_alert(
            "🚨 UrbanBot High Severity Accident",
            f"""
City: {city}
Area: {area}
Vehicles: {vehicle_count}
Confidence: {avg_conf:.2f}
Time: {datetime.now()}
"""
        )
        alert_sent = 1 if sent else 0

    # ===============================
    # INSERT INTO DATABASE
    # ===============================
    try:
        conn = get_connection()
        cur = conn.cursor()

        cur.execute("""
            INSERT INTO accident_events
            (city, area, latitude, longitude,
             vehicle_count, confidence_score,
             severity, emergency_alert_sent)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
        """, (
            city,
            area,
            latitude,
            longitude,
            vehicle_count,
            avg_conf,
            severity,
            alert_sent
        ))

        conn.commit()
        conn.close()

        st.success("✅ Accident data stored successfully")

    except Exception as e:
        st.error(f"Database error: {e}")

else:
    st.info("Upload an image and click Detect Accident.")
