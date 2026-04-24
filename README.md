# 🚨 Credit Card Fraud Detection System

## 📌 Overview

This project implements a **complete end-to-end Machine Learning pipeline** for detecting fraudulent credit card transactions.

It follows **industry-level practices**, including:

* Modular architecture
* Data preprocessing
* Imbalance handling
* Hyperparameter tuning
* Experiment tracking
* API deployment

---

## 🎯 Objectives

* Detect fraudulent transactions accurately
* Handle highly imbalanced datasets
* Build a scalable ML system
* Enable real-time prediction via API

---

## 🧠 Key Features

* 📊 Data preprocessing (cleaning + scaling)
* ⚖️ Imbalance handling using **SMOTE**
* 🤖 Logistic Regression (optimized)
* 🔍 Hyperparameter tuning using **GridSearchCV**
* 📈 Evaluation metrics:

  * Accuracy
  * F1 Score
  * ROC-AUC
* 📊 Experiment tracking with **MLflow**
* 🌐 API deployment using **FastAPI**
* 🧩 Clean, modular project structure

---

## 📂 Project Structure

```
fraud-detection/
├── configs/
│   └── config.yaml
├── src/
│   ├── data/
│   ├── models/
│   ├── pipeline/
│   ├── tuning/
│   ├── utils/
│   └── api/
├── main.py
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

Due to GitHub file size limitations, the dataset is not included.

👉 Download dataset from:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

👉 After downloading:

* Place it in the project root as:

```
dataset.csv
```

---

## ⚙️ Installation

```bash
git clone https://github.com/chirontorudrapaul/fraud-detection.git
cd fraud-detection

python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

---

## 🚀 How to Run

### ▶️ Train Model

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
* Save trained model (`model.pkl`)

---

### 📊 Run MLflow UI

```bash
mlflow ui
```

Open:
http://127.0.0.1:5000

---

### 🌐 Run API

```bash
uvicorn src.api.app:app --reload
```

Open:
http://127.0.0.1:8000/docs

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

---

## 🧠 Technical Highlights

* Used **SMOTE** to handle class imbalance
* Focused on **F1 Score & ROC-AUC** (better than accuracy for fraud detection)
* Built a **modular ML pipeline**
* Used **MLflow** for experiment tracking
* Deployed model with **FastAPI**

---

## ⚠️ Notes

* Dataset is excluded due to GitHub size limit (>100MB)
* Some sklearn warnings may appear (non-critical)

---

## 🔮 Future Improvements

* Add advanced models (XGBoost, LightGBM)
* Use Optuna for tuning
* Dockerize the project
* Deploy on cloud (AWS/GCP)
* Build frontend dashboard (Streamlit)

---

## 👨‍💻 Author

**Chironto Rudra Paul**

---

## ⭐ Why This Project Matters

This project demonstrates:

* End-to-end ML system design
* Real-world fraud detection solution
* Production-level coding practices
* API deployment skills

👉 Suitable for:

* ML Engineer roles
* Data Scientist positions
* Software Engineering (ML-focused)

---

## 🚀 Final Note

This is not just a model —
👉 it is a **complete, production-style ML system**.
