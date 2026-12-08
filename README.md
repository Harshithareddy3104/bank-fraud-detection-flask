# Bank Fraud Detection (Flask + Machine Learning)

A Flask web application for bank fraud detection using machine learning models (**CatBoost**, **XGBoost**, and **LightGBM**), data processing with `pandas` and `scikit-learn`, and HTML templates for model metrics and predictions.

## Tech Stack
- **Backend:** Python, Flask
- **Machine Learning & Data:** pandas, scikit-learn, CatBoost, XGBoost, LightGBM
- **Frontend:** HTML (`templates/`), CSS (`static/index.css`)

## Project Structure
```text
MINI PROJECT 3-2/
├── app.py
├── nani.py
├── req.py
├── requirements.txt
├── run.bat
├── Bank fraud dataset.csv
├── output.csv
├── static/
│   ├── index.css
│   └── catboost_info/
└── templates/
    ├── index.html
    ├── index1.html
    ├── prediction_result.html
    ├── catboost_metrics.html
    ├── xgboost_metrics.html
    └── lightgbm_metrics.html
