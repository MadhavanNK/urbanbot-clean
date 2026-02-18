# import os
# import streamlit as st
# import pymysql
# import pandas as pd
# import numpy as np
# from datetime import datetime, timedelta
# from dotenv import load_dotenv
# import joblib
# import matplotlib.pyplot as plt

# load_dotenv()

# MODEL_PATH = "../models/aqi_arima_chennai.pkl"

# # ===============================
# # DB CONNECTION
# # ===============================
# def get_connection():
#     return pymysql.connect(
#         host=os.getenv("DB_HOST"),
#         user=os.getenv("DB_USER"),
#         password=os.getenv("DB_PASSWORD"),
#         database="urbanbot"
#     )

# # ===============================
# # LOAD ARIMA MODEL
# # ===============================
# @st.cache_resource
# def load_model():
#     return joblib.load(MODEL_PATH)

# model = load_model()

# # ===============================
# # UI
# # ===============================
# st.set_page_config(page_title="Air Quality Forecast", layout="wide")
# st.title("🌫️ Air Quality Prediction (ARIMA Model)")

# city = st.selectbox("City", ["Chennai", "Bangalore", "Mumbai"])
# area = st.text_input("Area", "Central")

# if st.button("📊 Generate 24-Hour AQI Forecast"):

#     # Forecast next 24 values
#     forecast = model.forecast(steps=24)
#     forecast_values = np.array(forecast)

#     start_time = datetime.now()
#     timestamps = [start_time + timedelta(hours=i) for i in range(24)]

#     df = pd.DataFrame({
#         "Time": timestamps,
#         "PM2.5": forecast_values
#     })

#     avg_pm25 = np.mean(forecast_values)

#     # AQI Category Logic
#     if avg_pm25 <= 50:
#         category = "Good"
#         advisory = "Air quality is satisfactory."
#     elif avg_pm25 <= 100:
#         category = "Moderate"
#         advisory = "Sensitive individuals should limit outdoor activity."
#     elif avg_pm25 <= 200:
#         category = "Poor"
#         advisory = "Limit outdoor exposure."
#     else:
#         category = "Severe"
#         advisory = "Avoid outdoor activity. Health risk high."

#     st.success(f"🌫️ AQI Category: {category}")
#     st.info(f"🩺 Advisory: {advisory}")

#     # Plot
#     fig, ax = plt.subplots()
#     ax.plot(df["Time"], df["PM2.5"])
#     ax.set_title("24-Hour PM2.5 Forecast")
#     ax.set_xlabel("Time")
#     ax.set_ylabel("PM2.5 Level")
#     st.pyplot(fig)

#     # ===============================
#     # SAVE TO DATABASE
#     # ===============================
#     try:
#         conn = get_connection()
#         cur = conn.cursor()

#         for i in range(len(df)):
#             cur.execute("""
#                 INSERT INTO air_quality_forecast
#                 (city, area, forecast_time,
#                  pm25, pm10, aqi, aqi_category)
#                 VALUES (%s,%s,%s,%s,%s,%s,%s)
#             """, (
#                 city,
#                 area,
#                 df["Time"][i],
#                 float(df["PM2.5"][i]),
#                 float(df["PM2.5"][i]) * 1.2,
#                 int(avg_pm25),
#                 category
#             ))

#         conn.commit()
#         conn.close()

#         st.success("✅ AQI forecast stored successfully")

#     except Exception as e:
#         st.error(f"Database error: {e}")


import streamlit as st
import pymysql
import pickle
import os
from datetime import datetime
from dotenv import load_dotenv

# ================= LOAD ENV =================
load_dotenv()

# ================= PAGE CONFIG =================
st.set_page_config(page_title="Air Quality Monitoring", layout="wide")
st.title("🌫️ Air Quality Index (AQI) Forecasting")
st.caption("ARIMA-based air quality forecasting for smart environmental management")

# ================= MODEL PATHS =================
AQI_MODELS = {
    "Chennai": "../models/aqi_arima_chennai.pkl"
}

AQI_STATIONS = {
    "Chennai": {
        "CAM-AQI-1": (13.0827, 80.2707)
    }
}

# ================= DB CONNECTION =================
def get_connection():
    return pymysql.connect(
        host=os.getenv("DB_HOST"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database="urbanbot"
    )

# ================= LOAD MODEL =================
@st.cache_resource
def load_arima_model(model_path):
    with open(model_path, "rb") as f:
        return pickle.load(f)

# ================= INPUT SECTION =================
left, right = st.columns([1.1, 1])

with left:
    st.subheader("📥 Input")

    city = st.selectbox("Select City", list(AQI_MODELS.keys()))
    station = st.selectbox(
        "Monitoring Station",
        list(AQI_STATIONS[city].keys())
    )

    latitude, longitude = AQI_STATIONS[city][station]

    c1, c2 = st.columns(2)
    with c1:
        st.text_input("Latitude", latitude, disabled=True)
    with c2:
        st.text_input("Longitude", longitude, disabled=True)

    forecast_days = st.slider(
        "Forecast Days",
        min_value=1,
        max_value=7,
        value=3
    )

    predict_btn = st.button("📊 Predict AQI")

# ================= OUTPUT SECTION =================
with right:
    st.subheader("📊 Output")

    if predict_btn:

        model = load_arima_model(AQI_MODELS[city])

        # Forecast next values
        forecast = model.forecast(steps=forecast_days)
        forecast = forecast.astype(int)

        predicted_aqi = int(forecast[-1])

        # ================= AQI CATEGORY LOGIC =================
        if predicted_aqi <= 50:
            category = "Good"
        elif predicted_aqi <= 100:
            category = "Moderate"
        elif predicted_aqi <= 200:
            category = "Poor"
        else:
            category = "Severe"

        st.metric("🌫️ Predicted AQI", predicted_aqi)
        st.metric("📌 Air Quality Category", category)

        # ================= SAVE TO DB =================
        try:
            conn = get_connection()
            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO air_quality
                (timestamp, city, monitoring_station,
                 latitude, longitude,
                 pm25, pm10, co, no2, so2, o3,
                 aqi, aqi_category,
                 model_name, is_forecast)
                VALUES (%s, %s, %s,
                        %s, %s,
                        %s, %s, %s, %s, %s, %s,
                        %s, %s,
                        %s, %s)
            """, (
                datetime.now(),
                city,
                station,
                latitude,
                longitude,
                predicted_aqi,              # Using AQI as PM2.5 placeholder
                predicted_aqi * 1.2,        # Simulated PM10
                0.0,                        # CO
                0.0,                        # NO2
                0.0,                        # SO2
                0.0,                        # O3
                predicted_aqi,
                category,
                "ARIMA",
                True
            ))

            conn.commit()
            cursor.close()
            conn.close()

            st.success("✅ AQI forecast saved to database")

        except Exception as e:
            st.error(f"❌ DB error: {e}")

    else:
        st.info("Click 'Predict AQI' to generate forecast.")
