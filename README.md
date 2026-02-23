# 🌆 UrbanBot – AI-Powered Smart City Monitoring System

UrbanBot is a multi-model AI-powered Smart City Monitoring Dashboard built using Streamlit.  
It integrates Machine Learning and Deep Learning models to analyze and monitor real-world urban challenges such as accidents, traffic congestion, air quality, potholes, crowd density, and citizen complaints.

The system is deployed on AWS using EC2, RDS, and S3 for scalable cloud execution.

---

# 🚀 System Architecture

User → Streamlit Dashboard (AWS EC2)  
→ ML/DL Models (Local + AWS S3)  
→ MySQL Database (AWS RDS)

---

# 🧠 Core Modules

## 🚗 Accident Detection
- Model: YOLOv8 (.pt)
- Framework: PyTorch
- Detects accidents from uploaded images

## 🚦 Traffic Forecasting
- Model: LSTM (.h5)
- Framework: TensorFlow / Keras
- Time-series prediction

## 🌫 Air Quality Prediction
- Model: ARIMA (.pkl)
- Statistical forecasting model

## 🕳 Pothole Detection
- YOLO-based road damage detection

## 👥 Crowd Density Estimation
- CNN (.h5)
- Image-based classification

## 📝 Complaint NLP Analysis
- Text preprocessing
- CSV-based classification pipeline

## 🤖 Smart Chatbot
- AI-powered assistant for user interaction

---

# 🛠 Technology Stack

### Frontend
- Streamlit

### Backend
- Python
- TensorFlow
- PyTorch (Ultralytics YOLOv8)

### Database
- MySQL (AWS RDS)

### Cloud
- AWS EC2
- AWS S3
- AWS RDS

### Version Control
- Git
- GitHub
- Git LFS (for large model files)

---

# 📂 Project Structure

```
urbanbot-clean/
│
├── nlp.py              
│
├── dashboard/              # Streamlit app
│   ├── app.py
│   └── pages/
│
├── DB/                     # Database scripts
│   ├── create_db.py
│   └── create_tables.py
│
├── models/                 # ML & DL models
│   ├── accident_yolov8_best.pt
│   ├── crowd_cnn_model.h5
│   ├── potholes.pt
│   ├── traffic_lstm_model.h5
│   ├── aqi_arima_chennai.pkl
│   └── complaint_nlp_cleaned.csv
│
├── notebooks/              # Training notebooks
│   ├── accident.ipynb
│   ├── Aqi.ipynb
│   ├── crowd_density.ipynb
│   ├── Road_damage.ipynb
│   └── traffic.ipynb
│
├── .env
├── requirements.txt
└── README.md

---

# 🗄 Database Setup

## 1️⃣ Create Database

```bash
python DB/create_db.py
```

## 2️⃣ Create Tables

```bash
python DB/create_tables.py
```

Database runs on AWS RDS (MySQL).

---

# 📊 Model Development (Notebooks)

All model training and experimentation were done inside the `notebooks/` folder.

Each notebook contains:

- Data preprocessing
- Model training
- Evaluation
- Model export (.pt / .h5 / .pkl)

These exported models are used by the Streamlit dashboard.

---

# ⚙️ Local Setup

## Clone Repository

```bash
git clone https://github.com/MadhavanNK/urbanbot-clean.git
cd urbanbot-clean
```

## Create Virtual Environment

```bash
python -m venv urbanenv
source urbanenv/bin/activate
```

## Install Requirements

```bash
pip install -r requirements.txt
```

## Run Application

```bash
cd dashboard
streamlit run app.py
```

Open in browser:

```
http://localhost:8501
```

---

# ☁️ AWS Deployment

## EC2 Setup

- Launch Ubuntu EC2 instance
- Open inbound ports:
  - 22 (SSH)
  - 8501 (Streamlit)

## Install Dependencies

```bash
sudo apt update
pip install -r requirements.txt
```

## Configure AWS CLI

```bash
aws configure
```

## Download Models from S3

```bash
aws s3 cp s3://urbanbot-model/ models/ --recursive 
```

## Run Streamlit

```bash
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

Access:

```
http://16.171.64.183:8501

```

---

# 🔐 Environment Variables

Create `.env` file:

```
DB_HOST=<RDS-ENDPOINT>
DB_USER=admin
DB_PASSWORD=<password>
DB_NAME=urbanbot
GROQ_API_KEY=<api-key>
```

---

# ⚡ Key Highlights

- Multi-model AI integration
- Cloud deployment architecture
- Large model management via S3
- RDS integration
- Real-time image processing
- Time-series forecasting
- NLP pipeline integration

---

# 📌 Future Improvements

- Docker containerization
- Auto-scaling EC2
- GPU-based inference
- CI/CD pipeline
- Role-based access system

---

