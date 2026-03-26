# Breast Cancer ML Pipeline

![Python](https://img.shields.io/badge/Python-3.10-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Status](https://img.shields.io/badge/Project-Complete-success)
![License](https://img.shields.io/badge/License-MIT-green)

An **end-to-end machine learning pipeline** demonstrating **feature engineering, feature selection, and classification modeling** using the Breast Cancer Wisconsin dataset.

The project showcases how engineered features and systematic feature selection improve predictive performance in a healthcare classification problem.

---

# Project Overview

Breast cancer is one of the most common cancers worldwide. Early detection significantly improves survival rates.

This project builds a **machine learning pipeline** that predicts whether a tumor is **malignant or benign** based on diagnostic measurements.

The workflow demonstrates key data science practices:

* Feature engineering
* Feature selection
* Model training
* Performance evaluation
* Reproducible ML pipelines

---

# Dataset

Dataset: **Breast Cancer Wisconsin Diagnostic Dataset**

Source: UCI Machine Learning Repository (via scikit-learn)

Dataset Characteristics:

| Property  | Value                |
| --------- | -------------------- |
| Samples   | 569                  |
| Features  | 30                   |
| Target    | Malignant / Benign   |
| Data Type | Tabular Medical Data |

Features represent measurements computed from digitized images of breast mass cell nuclei.

---

# Machine Learning Pipeline

The project implements the following pipeline:

```
Data Loading
     ↓
Feature Engineering
     ↓
Feature Selection
     ↓
Model Training
     ↓
Model Evaluation
     ↓
Performance Visualization
```

---

# Project Architecture

```
breast-cancer-ml-pipeline
│
├── data
│   └── dataset.csv
│
├── notebooks
│   └── analysis.ipynb
│
├── src
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── feature_selection.py
│   ├── model_training.py
│   └── evaluation.py
│
├── results
│   ├── confusion_matrix.png
│   └── feature_importance.png
│
├── requirements.txt
├── main.py
└── README.md
```

---

# Feature Engineering

To enhance predictive capability, additional features were created from existing attributes.

### Engineered Features

| Feature                    | Description                            | Motivation                               |
| -------------------------- | -------------------------------------- | ---------------------------------------- |
| area_perimeter_ratio       | Ratio of tumor area to perimeter       | Captures tumor compactness               |
| radius_texture_interaction | Interaction between radius and texture | Represents combined structural patterns  |
| log_area                   | Log-transformed area                   | Reduces skewness and stabilizes variance |

Feature engineering helps models capture **hidden relationships in the data**.

---

# Feature Selection

Two feature selection techniques were applied to identify the most relevant predictors.

### 1. Mutual Information (Filter Method)

Measures dependency between each feature and the target variable.

Benefits:

* Fast
* Captures nonlinear relationships
* Works well for high-dimensional data

---

### 2. Recursive Feature Elimination (Wrapper Method)

Iteratively removes the least important features based on model performance.

Benefits:

* Model-aware feature ranking
* Improves generalization
* Reduces overfitting

---

# Model

The final model used:

### Random Forest Classifier

Advantages:

* Handles nonlinear relationships
* Robust against overfitting
* Provides feature importance estimates
* Works well with tabular datasets

---

# Model Evaluation

Performance metrics used:

| Metric           | Purpose                              |
| ---------------- | ------------------------------------ |
| Accuracy         | Overall prediction correctness       |
| Precision        | Correct positive predictions         |
| Recall           | Detection rate of malignant cases    |
| F1 Score         | Balance between precision and recall |
| Confusion Matrix | Visual performance summary           |
| ROC-AUC          | Discrimination ability               |

Typical performance:

```
Accuracy  : ~96–98%
Precision : ~96%
Recall    : ~97%
F1 Score  : ~96%
```

---

# Example Output

Confusion matrix generated after training:

```
Predicted
        0     1
Actual
0      69     2
1       2    41
```

---

# Installation

Clone the repository:

```
git clone https://github.com/rtx4070-m4/breast-cancer-ml-pipeline.git
cd breast-cancer-ml-pipeline
```

Install dependencies:

```
pip install -r requirements.txt
```

---

# Running the Project

Run the full pipeline:

```
python main.py
```

This will:

1. Load the dataset
2. Generate engineered features
3. Perform feature selection
4. Train the machine learning model
5. Evaluate model performance
6. Save results and visualizations

---

# Results

Outputs generated in the **results/** directory:

```
results/
├── confusion_matrix.png
└── feature_importance.png
```

---

# Technologies Used

Python ecosystem tools:

* Python
* pandas
* numpy
* scikit-learn
* matplotlib
* seaborn
* Jupyter Notebook

---

# Future Improvements

Potential enhancements for this project:

* Hyperparameter tuning
* XGBoost / LightGBM models
* SHAP explainability
* Model deployment with Streamlit
* Docker containerization
* ML experiment tracking

---

# Author

**Tanuj Chaudhary**

Machine Learning & Data Science Projects

GitHub:
https://github.com/rtx4070-m4

---

# License

This project is licensed under the MIT License.
