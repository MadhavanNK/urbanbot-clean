# import os
# import streamlit as st
# import pymysql
# import pandas as pd
# from textblob import TextBlob
# from dotenv import load_dotenv

# load_dotenv()

# CSV_PATH = "../models/complaint_nlp_cleaned.csv"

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
# # LOAD CSV
# # ===============================
# @st.cache_data
# def load_data():
#     return pd.read_csv(CSV_PATH)

# df = load_data()

# st.set_page_config(page_title="Citizen Complaints", layout="wide")
# st.title("🗣️ Citizen Complaint Sentiment Analysis")

# st.write("Dataset Preview")
# st.dataframe(df.head())

# if st.button("🔍 Analyze All Complaints"):

#     sentiments = []
#     priorities = []

#     for text in df["complaint_text"]:
#         polarity = TextBlob(str(text)).sentiment.polarity

#         if polarity < 0:
#             sentiment = "negative"
#             priority = "high"
#         elif polarity == 0:
#             sentiment = "neutral"
#             priority = "medium"
#         else:
#             sentiment = "positive"
#             priority = "low"

#         sentiments.append(sentiment)
#         priorities.append(priority)

#     df["sentiment"] = sentiments
#     df["priority"] = priorities

#     st.success("Sentiment Analysis Completed")

#     st.dataframe(df.head())

#     # ===============================
#     # INSERT INTO DATABASE
#     # ===============================
#     try:
#         conn = get_connection()
#         cur = conn.cursor()

#         for index, row in df.iterrows():
#             cur.execute("""
#                 INSERT INTO citizen_complaints
#                 (city, area, complaint_text,
#                  sentiment, priority)
#                 VALUES (%s,%s,%s,%s,%s)
#             """, (
#                 row.get("city", "Unknown"),
#                 row.get("area", "Unknown"),
#                 row["complaint_text"],
#                 row["sentiment"],
#                 row["priority"]
#             ))

#         conn.commit()
#         conn.close()

#         st.success("✅ Complaints stored in database")

#     except Exception as e:
#         st.error(f"Database error: {e}")


import streamlit as st
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk
import pymysql
import os
from dotenv import load_dotenv

load_dotenv()

def get_connection():
    return pymysql.connect(
        host=os.getenv("DB_HOST"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database="urbanbot"
    )


# Download once
nltk.download("vader_lexicon")

st.set_page_config(
    page_title="Citizen Complaint AI",
    layout="centered"
)

st.title("🧠 Citizen Complaint AI")
st.caption("Automated sentiment analysis & priority routing for smart cities")

sia = SentimentIntensityAnalyzer()

# ---------------- SENTIMENT LOGIC ----------------
def analyze_sentiment(text):
    score = sia.polarity_scores(text)["compound"]

    if score >= 0.05:
        return "positive", "low"
    elif score <= -0.05:
        return "negative", "high"
    else:
        return "neutral", "medium"

# ---------------- DB INSERT ----------------
def insert_complaint(city, category, department, text, sentiment, priority):
    conn = get_connection()
    cursor = conn.cursor()

    query = """
        INSERT INTO citizen_complaints
        (city, category, department, complaint_text, sentiment, priority)
        VALUES (%s, %s, %s, %s, %s, %s)
    """

    cursor.execute(query, (city, category, department, text, sentiment, priority))
    conn.commit()
    cursor.close()
    conn.close()

# ---------------- UI ----------------
st.subheader("📌 Register Complaint")

city = st.selectbox(
    "City",
    ["Chennai", "Delhi", "Bangalore", "Hyderabad", "Mumbai"]
)

category = st.selectbox(
    "Category",
    ["Water", "Road", "Electricity", "Garbage", "Traffic"]
)

department = st.text_input(
    "Department",
    value=f"{category} Department"
)

complaint_text = st.text_area(
    "Complaint Description",
    height=120
)

submit = st.button("🚀 Submit Complaint")

# ---------------- PROCESS ----------------
if submit:
    if complaint_text.strip() == "":
        st.error("Complaint description cannot be empty")
    else:
        sentiment, priority = analyze_sentiment(complaint_text)

        insert_complaint(city, category, department, complaint_text, sentiment, priority)

        st.success("✅ Complaint successfully registered")

        st.markdown("### 📊 Analysis Result")
        st.metric("Sentiment", sentiment.upper())
        st.metric("Priority Level", priority.upper())
