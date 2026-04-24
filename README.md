# 🚨 Credit Card Fraud Detection System

## 📌 Overview

This project implements a **complete end-to-end Machine Learning pipeline** for detecting fraudulent credit card transactions.
It follows **industry-level best practices**, including modular architecture, data preprocessing, imbalance handling, hyperparameter tuning, experiment tracking, and API deployment.

---

## 🎯 Objectives

* Detect fraudulent transactions with high accuracy
* Handle highly imbalanced datasets effectively
* Build a scalable and maintainable ML system
* Deploy the model for real-time prediction

---

## 🧠 Key Features

* 📊 Data preprocessing (cleaning + scaling)
* ⚖️ Imbalance handling using **SMOTE**
* 🤖 Machine Learning model (Logistic Regression)
* 🔍 Hyperparameter tuning using **GridSearchCV**
* 📈 Evaluation metrics:

  * Accuracy
  * F1 Score
  * ROC-AUC
* 📊 Experiment tracking using **MLflow**
* 🌐 API deployment using **FastAPI**
* 🧩 Modular and scalable project structure

---

## 📂 Project Structure

```
fraud-detection/
├── dataset.csv
├── configs/
│   └── config.yaml
├── src/
│   ├── data/          # Data loading & preprocessing
│   ├── models/        # Model & evaluation
│   ├── pipeline/      # Training pipeline
│   ├── tuning/        # Hyperparameter tuning
│   ├── utils/         # Config & logging
│   └── api/           # FastAPI app
├── main.py
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/your-username/fraud-detection.git
cd fraud-detection

python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

---

## 🚀 How to Run

### ▶️ 1. Train the Model

```bash
export PYTHONPATH=$PWD
python main.py
```

👉 This will:

* Load dataset
* Preprocess data
* Handle imbalance
* Tune model
* Train model
* Save model (`model.pkl`)

---

### 📊 2. Run MLflow UI

```bash
mlflow ui
```

Open in browser:

```
http://127.0.0.1:5000
```

👉 Track experiments, metrics, and models

---

### 🌐 3. Run API Server

```bash
uvicorn src.api.app:app --reload
```

Open:

```
http://127.0.0.1:8000/docs
```

👉 Interactive Swagger UI for testing API

---

## 📡 API Usage

### Endpoint:

```
POST /predict
```

### Example Input:

```json
{
  "data": [0.1, -1.2, 0.5, ..., 0.03]
}
```

### Response:

```json
{
  "prediction": 0
}
```

* `0` → Normal transaction
* `1` → Fraudulent transaction

---

## 📊 Model Performance

| Metric   | Score |
| -------- | ----- |
| Accuracy | ~0.94 |
| F1 Score | ~0.94 |
| ROC-AUC  | ~0.98 |

### 🔍 Classification Summary

* High precision and recall for both classes
* Balanced performance despite imbalanced dataset

---

## 🧠 Technical Highlights

* Used **SMOTE** to handle class imbalance
* Focused on **F1 Score & ROC-AUC** (better than accuracy for fraud detection)
* Implemented **modular architecture** (industry standard)
* Used **MLflow** for experiment tracking
* Built **API using FastAPI** for real-time predictions

---

## ⚠️ Known Issues

* Logistic Regression `penalty` warning (due to sklearn version)
* Can be fixed by updating parameter usage

---

## 🔮 Future Improvements

* Add advanced models (XGBoost, LightGBM)
* Use Optuna for smarter tuning
* Deploy using Docker
* Build real-time streaming system (Kafka)
* Add frontend dashboard (Streamlit)

---

## 👨‍💻 Author

**Chironto Rudra Paul**

---

## ⭐ Why This Project Matters

This project demonstrates:

* End-to-end ML pipeline design
* Real-world problem solving (fraud detection)
* Production-level coding practices
* API deployment skills

👉 Suitable for:

* ML Engineer roles
* Data Scientist positions
* Software Engineering (ML-focused)

---

## 🚀 Final Note

This is not just a model —
👉 It is a **complete ML system** ready for real-world applications.
