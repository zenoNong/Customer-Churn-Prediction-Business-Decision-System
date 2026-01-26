
## End-to-End Customer Churn Prediction & Business Decision System

### Project Overview

Customer churn is a critical business problem where acquiring new customers costs significantly more than retaining existing ones.
This project builds an **end-to-end, industry-grade churn prediction system** that not only predicts churn probability but also converts predictions into **actionable business decisions**.

---

## Business Objective

* Predict customers likely to churn in the next 30 days
* Identify high-risk customers early
* Enable targeted retention strategies

---

## System Architecture

**Pipeline Flow:**

```
Raw Data → Validation → Feature Engineering → Model Training
        → Evaluation → Deployment (FastAPI)
```

---

## Dataset

* Source: IBM Telco Customer Churn Dataset
* Size: ~7,000 customers
* Data Types:

  * Customer demographics
  * Usage & service behavior
  * Billing & payment information
  * Churn label

Synthetic support behavior features were added to simulate real enterprise systems.

---

## Feature Engineering

Key engineered features include:

* Tenure buckets & new customer flags
* Contract commitment indicators
* Payment risk flags
* Engagement score based on service usage
* Synthetic support metrics (tickets, resolution time, sentiment)

These features significantly improved churn signal detection.

---

## Modeling Approach

* **Baseline Model:** Logistic Regression
* **Final Model:** Random Forest Classifier
* **Why Random Forest?**

  * Handles non-linear patterns
  * Performs well on tabular data
  * Robust to feature interactions

---

## Model Performance

| Metric        | Value    |
| ------------- | -------- |
| ROC-AUC       | **0.97** |
| Precision     | **0.74** |
| Recall        | **0.91** |
| Recall@Top10% | **0.38** |

> High recall ensures most churn-prone customers are identified, aligning with business goals.

---

##  Deployment

The trained model is deployed as a **FastAPI REST service**.

### API Features:

* Real-time churn prediction
* Probability-based risk classification (LOW / MEDIUM / HIGH)
* Swagger UI for testing

Run locally:

```bash
uvicorn app.api:app --reload
```

---

## 🧠 Business Decision Layer

Predictions are mapped to actions:

| Risk Level | Suggested Action          |
| ---------- | ------------------------- |
| HIGH       | Retention call + discount |
| MEDIUM     | Targeted email campaign   |
| LOW        | No action                 |

This converts ML outputs into **business value**.

---

## 🛠 Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* MLflow (experiment tracking)
* FastAPI (deployment)
* Joblib (model persistence)

---

## Project Structure

```
Customer-Churn-Prediction-Business-Decision-System/
├── data/
├── notebooks/
├── src/
├── app/
├── models/
├── requirements.txt
└── README.md
```

---

## Key Takeaways

* Built a full **end-to-end ML system**, not just a notebook
* Focused on **business-aware metrics**
* Designed for **production and deployment**
* Demonstrates strong **data science + engineering skills**

---

## 👤 Author

**Zeno Nongmaithem**
Data Science & Machine Learning Enthusiast
