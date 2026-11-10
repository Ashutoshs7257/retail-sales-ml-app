
# 🛒 Retail Sales Intelligence & Demand Prediction System

### An End-to-End Machine Learning Application for Retail Analytics and Demand Prediction

An interactive, machine learning-powered retail analytics application designed to analyze sales patterns, evaluate product performance, and predict product demand using supervised learning techniques.

Built using Python, Scikit-learn, Pandas, and Streamlit.

---

## 📌 Project Overview

Retail businesses generate large volumes of transactional data, but extracting meaningful insights and predicting product demand remain challenging.

This project introduces a Retail Sales Intelligence System that combines exploratory data analysis, statistical analysis, machine learning, and interactive visualization to support data-driven retail decisions.

The application uses a two-stage machine learning architecture to identify zero-sales occurrences and predict positive sales quantities.

## 🎯 Key Objectives

- Analyze historical retail sales patterns.
- Identify zero-sales behavior.
- Understand product and store-level performance.
- Engineer meaningful predictive features.
- Develop supervised machine learning models.
- Evaluate models using statistical performance metrics.
- Deploy an interactive analytics application.

## ✨ Application Features

| Feature             | Description                               |
| ------------------- | ----------------------------------------- |
| Overview Dashboard  | Interactive retail business overview      |
| Sales Analytics     | Explore historical sales patterns         |
| Product Performance | Analyze product-level performance         |
| Sales Prediction    | Predict product demand                    |
| Batch Prediction    | Generate predictions for multiple records |
| Model Evaluation    | Evaluate machine learning performance     |
| Price Simulator     | Explore price-related demand scenarios    |

## 🧠 Machine Learning Architecture

The system follows a two-stage supervised learning approach.

### Stage 1: Zero-Sales Classification

A Random Forest Classifier identifies whether a product is likely to generate zero sales.

### Stage 2: Positive-Sales Regression

A Random Forest Regressor predicts sales quantity for observations classified as positive demand.

### Prediction Pipeline

```text
       Input Features
             |
             v
   Random Forest Classifier
             |
       Zero Sales?
        /       \
      Yes        No
       |          |
       v          v
 Prediction    Random Forest
   = 0          Regressor
                    |
                    v
             Predicted Sales
```

Classification threshold: **0.40**

## 📊 Model Performance

The following results represent the evaluated model configuration.

| Evaluation Metric              |  Result |
| ------------------------------ | ------: |
| Mean Absolute Error (MAE)      |  7.0550 |
| Root Mean Squared Error (RMSE) | 14.7670 |
| R² Score                      |  0.7804 |

### Statistical Interpretation

- **MAE:** Measures the average absolute prediction error.
- **RMSE:** Penalizes larger prediction errors more heavily.
- **R²:** Measures the proportion of target variance explained by the regression model.

The evaluated regression model achieved an R² score of approximately 0.78.

## 📂 Dataset

**Dataset:** M5 Forecasting Dataset

The project utilizes retail sales information containing:

- Product identifiers
- Store identifiers
- Calendar information
- Selling prices
- Historical sales quantities
- Engineered lag and rolling features

The original M5 sales dataset contains 30,490 product series.

## 🛠️ Technology Stack

| Category                | Technologies                |
| ----------------------- | --------------------------- |
| Programming             | Python                      |
| Data Manipulation       | Pandas, NumPy               |
| Visualization           | Matplotlib, Seaborn, Plotly |
| Machine Learning        | Scikit-learn                |
| Web Application         | Streamlit                   |
| Model Serialization     | Pickle                      |
| Version Control         | Git, GitHub                 |
| Large File Storage      | Git LFS                     |
| Development Environment | VS Code, Jupyter Notebook   |

## 📁 Project Structure

```text
Fair Book/
│
├── README.md
├── .gitattributes
├── .gitignore
├── m5_processed_base.csv
│
└── retail_app/
    │
    ├── app.py
    ├── requirements.txt
    ├── category_options.json
    ├── model_config.json
    │
    ├── zero_sales_classifier.pkl
    └── positive_sales_regressor.pkl
```

## ⚙️ Installation & Execution

### 1. Clone the Repository

```bash
git clone https://github.com/Ashutoshs7257/retail-sales-ml-app.git
```

### 2. Navigate to the Application

```bash
cd retail-sales-ml-app/retail_app
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Launch the Application

```bash
streamlit run app.py
```

The application will launch in your default web browser.

## 🔬 Machine Learning Concepts Applied

- Exploratory Data Analysis (EDA)
- Statistical Analysis
- Feature Engineering
- Zero-Sales Classification
- Random Forest Classification
- Random Forest Regression
- Model Evaluation
- Predictive Analytics

## 🚀 Future Improvements

- SHAP-based model interpretability.
- Advanced hyperparameter optimization.
- Additional predictive features.
- Improved model generalization.
- Integration of real-time retail data.

## 👨‍💻 Author

**Ashutosh Sharma**

Electronics and Computer Science Engineering

Areas of Interest:
Machine Learning | Data Science | Statistical Analysis | NLP | Artificial Intelligence

GitHub: https://github.com/Ashutoshs7257

LinkedIn: https://www.linkedin.com/in/ashutosh-sharma-6446a2262/

---

⭐ If you find this project interesting, consider giving the repository a star!
