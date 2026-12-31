# 🏦 Bank Fraud Detection Using Machine Learning

An interactive **Bank Fraud Detection Web Application** developed using Python, Flask, and Machine Learning. This project analyzes banking transaction data and uses multiple machine learning algorithms to identify potentially fraudulent transactions.

The application provides a web-based interface for fraud prediction, transaction analysis, and model performance evaluation, helping users understand transaction patterns and compare different classification algorithms.

## 🌐 Live Demo

🚀 **Live Application:** [Bank Fraud Detection – Try It Here](https://bank-fraud-detection-flask-1.onrender.com/)

💻 **GitHub Repository:** [Bank Fraud Detection – Source Code](https://github.com/Harshithareddy3104/bank-fraud-detection-flask)

## 📌 Project Overview

Financial fraud is a major challenge in the banking industry. Detecting suspicious transactions accurately is important for reducing financial losses and improving transaction security.

This project uses machine learning techniques to analyze banking transaction data and identify potentially fraudulent activities.

The application integrates multiple machine learning algorithms and provides an interactive Flask web interface to explore fraud detection results and model evaluation.

## ✨ Features

- **Bank Fraud Prediction:** Identify potentially fraudulent banking transactions using machine learning.
- **Multiple ML Models:** Implement and compare CatBoost, LightGBM, and XGBoost algorithms.
- **Model Performance Analysis:** Explore model evaluation results through dedicated pages.
- **Interactive Web Interface:** Access fraud detection features through a Flask-based application.
- **Visual Analytics:** View model performance information and evaluation results.
- **Transaction Analysis:** Work with banking transaction datasets for fraud detection.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Web Framework | Flask |
| Machine Learning | CatBoost, LightGBM, XGBoost |
| Data Processing | Pandas, NumPy |
| Data Visualization | Plotly |
| Frontend | HTML, CSS |
| Deployment | Render |
| Version Control | Git, GitHub |

## 🤖 Machine Learning Algorithms

This project implements three machine learning algorithms:

### 1. CatBoost
A gradient boosting algorithm designed to handle categorical features and provide effective classification performance.

### 2. LightGBM
A gradient boosting framework designed for efficient and faster model training on structured datasets.

### 3. XGBoost
An optimized gradient boosting algorithm widely used for classification and predictive analytics.

These algorithms are used to explore and compare different machine learning approaches for identifying potentially fraudulent transactions.

## 📂 Project Structure

```text
bank-fraud-detection-flask/
│
├── app.py
├── requirements.txt
├── .python-version
├── render.yaml
│
├── Bank fraud dataset.csv
├── output.csv
├── nani.py
│
├── templates/
│   ├── index1.html
│   ├── index.html
│   ├── catboost_metrics.html
│   ├── lightgbm_metrics.html
│   ├── xgboost_metrics.html
│   └── prediction_result.html
│
├── static/
│
└── README.md
```

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### Prerequisites

- Python 3.12
- pip
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/Harshithareddy3104/bank-fraud-detection-flask.git
```

### Step 2: Navigate to the Project Directory

```bash
cd bank-fraud-detection-flask
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Flask Application

```bash
python app.py
```

### Step 7: Open the Application

Visit the following address in your browser:

```text
http://127.0.0.1:5100/
```

## 🚀 Deployment

The application is deployed using **Render** and connected to the GitHub repository.

| Deployment Details | Configuration |
|---|---|
| Hosting Platform | Render |
| Framework | Flask |
| Deployment Source | GitHub |
| Python Runtime | Python 3.12 |
| Live Application | [Open Bank Fraud Detection](https://bank-fraud-detection-flask-1.onrender.com/) |

**Note:** The application uses Render's free instance. It may take some time to respond when accessed after a period of inactivity.

## 🎯 Project Objectives

- Understand banking transaction fraud patterns.
- Apply machine learning algorithms to fraud classification.
- Compare different boosting algorithms.
- Develop an interactive web application using Flask.
- Deploy a machine learning application to a cloud platform.

## 🔮 Future Enhancements

- Improve model performance through hyperparameter tuning.
- Add more machine learning algorithms.
- Enhance interactive data visualizations.
- Introduce real-time transaction monitoring.
- Improve the user interface and reporting capabilities.

## 👩‍💻 Author

**Harshitha Mittapally**

- **GitHub:** [Harshithareddy3104](https://github.com/Harshithareddy3104)
- **LinkedIn:** [Harshitha Mittapally](https://www.linkedin.com/in/harshitha-mittapally-2bb516325/)

## 📄 Disclaimer

This project is developed for educational and demonstration purposes. Its predictions should not be treated as definitive financial fraud assessments or used as the sole basis for real-world banking decisions.

---

⭐ If you find this project interesting, consider giving the repository a star!
