# Customer Churn Prediction & Machine Learning Analysis

An end-to-end machine learning exploration of customer churn using the Telco Customer Churn dataset. This project compares supervised classification models, experiments with class imbalance, builds an Artificial Neural Network, and explores customer patterns through dimensionality reduction, clustering, and anomaly detection.

---

## Project Overview

Customer churn is an important business problem: understanding which customers are likely to leave can help businesses identify retention risks and make better decisions.

The objective of this project was to explore different machine learning techniques for churn prediction and customer analysis, compare their results, and understand how different approaches behave when working with an imbalanced classification dataset.

The project includes:

- Supervised machine learning model development and comparison.
- Class imbalance analysis using class-weighted models.
- Artificial Neural Network development using TensorFlow and Keras.
- Principal Component Analysis (PCA) for dimensionality reduction.
- K-Means clustering for customer segmentation.
- Isolation Forest for anomaly detection.
- Dataset exploration using PySpark.

## Dataset

**Dataset:** Telco Customer Churn

The dataset contains customer demographics, account information, subscribed services, billing details, and churn indicators.

| Dataset Information | Details |
|---|---:|
| Total customer records | 7,043 |
| Original columns | 33 |
| Selected prediction features | 19 |
| Training records | 5,634 |
| Testing records | 1,409 |
| Customers who churned | 1,869 |
| Customers retained | 5,174 |

The target variable used for classification was `Churn Value`.

The dataset contains a class imbalance, with fewer customers who churned than customers who remained. This makes recall and other class-specific evaluation metrics important when comparing models.

## Technologies & Libraries

**Programming & Data Processing**
- Python
- Pandas
- NumPy
- PySpark

**Machine Learning**
- Scikit-learn
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- K-Nearest Neighbors
- Support Vector Classifier
- K-Means Clustering
- Isolation Forest
- Principal Component Analysis

**Deep Learning**
- TensorFlow
- Keras
- Artificial Neural Networks (ANN)

**Data Preparation & Visualization**
- Matplotlib
- StandardScaler
- OneHotEncoder
- SimpleImputer
- ColumnTransformer
- Scikit-learn Pipelines

## Project Workflow

### 1. Data Exploration & Preparation

Started by exploring the dataset to understand its structure, data types, missing values, and churn distribution.

Key activities:
- Examined dataset dimensions and feature distributions.
- Explored customer and churn-related attributes.
- Identified blank values in the `Total Charges` column.
- Converted `Total Charges` into a numeric format.
- Selected 19 customer-related features for supervised prediction.
- Separated the target variable, `Churn Value`.

### 2. Supervised Machine Learning

Built and evaluated multiple classification models using a preprocessing pipeline.

**Preprocessing approach**

Numerical features:
- Median imputation.
- Standard scaling.

Categorical features:
- Most-frequent-value imputation.
- One-hot encoding with unseen-category handling.

The dataset was split into training and testing sets using an 80:20 ratio with stratification and a fixed random state.

**Models explored**

- Logistic Regression
- Balanced Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- K-Nearest Neighbors
- Support Vector Classifier
- Balanced Support Vector Classifier

### 3. Handling Class Imbalance

Compared standard classification models with class-weighted approaches.

The objective was to understand the trade-off between overall accuracy and identifying customers who actually churn.

For example, applying class weighting to Logistic Regression increased churn recall from approximately 57% to 78%, while overall accuracy decreased.

This demonstrates why accuracy alone may not be sufficient when evaluating churn prediction models.

### 4. Deep Learning – Artificial Neural Network

Developed an Artificial Neural Network using TensorFlow and Keras.

**Network architecture**

- Input layer: 46 preprocessed features.
- Hidden layer 1: 16 neurons with ReLU activation.
- Hidden layer 2: 8 neurons with ReLU activation.
- Output layer: 1 neuron with sigmoid activation.

**Training configuration**
- Optimizer: Adam
- Loss function: Binary Crossentropy
- Epochs: 20
- Batch size: 32
- Validation split: 20%

The trained network was evaluated on the held-out test dataset using accuracy, confusion matrix, and classification report.

### 5. Unsupervised Learning – PCA & K-Means

Explored numerical customer attributes to understand patterns beyond supervised churn classification.

**Principal Component Analysis (PCA)**

Applied PCA to three numerical features:
- Tenure Months
- Monthly Charges
- Total Charges

The first two principal components retained approximately **98.02% of the variance** in these numerical features.

**K-Means Clustering**

- Used the Elbow Method to explore cluster counts.
- Applied K-Means with four clusters.
- Compared customer groups using tenure and billing characteristics.

The four clusters represented different combinations of customer tenure and spending patterns.

| Cluster | Customers | Avg. Tenure (Months) | Avg. Monthly Charges |
|---|---:|---:|---:|
| 0 | 920 | 53.47 | 35.12 |
| 1 | 1,368 | 10.35 | 31.75 |
| 2 | 1,550 | 59.44 | 93.39 |
| 3 | 1,796 | 15.34 | 80.91 |

### 6. Anomaly Detection – Isolation Forest

Applied Isolation Forest to the numerical customer attributes to identify unusual observations.

**Features used**
- Tenure Months
- Monthly Charges
- Total Charges

**Configuration**
- Contamination: 5%
- Random State: 42

**Results on the training data**

| Classification | Records |
|---|---:|
| Normal observations | 5,352 |
| Anomalies detected | 282 |

Also compared average numerical characteristics and anomaly scores between normal and anomalous observations.

### 7. PySpark Data Exploration

Used PySpark to explore the dataset and examine its structure.

Activities included:
- Loading the dataset into a Spark DataFrame.
- Inspecting schema and data types.
- Checking null values.
- Exploring distinct values across selected columns.
- Examining churn distribution and customer attributes.

---

## Model Evaluation & Results

The following results are taken from the model evaluation outputs in the notebooks.

| Model | Accuracy | Churn Recall |
|---|---:|---:|
| Logistic Regression | 80.20% | 57% |
| Balanced Logistic Regression | 73.92% | 78% |
| Decision Tree | 79.42% | 60% |
| Random Forest | 80.27% | 47% |
| Gradient Boosting | 79.84% | 53% |
| K-Nearest Neighbors | 76.93% | 58% |
| Support Vector Classifier | 79.70% | 52% |
| Balanced Support Vector Classifier | 75.37% | 79% |
| Artificial Neural Network | 79.91% | See classification report |

*Churn Recall refers to recall for the positive class (`Churn Value = 1`). Values are rounded to the nearest percentage point.*

### Key Observations

- Random Forest achieved the highest overall accuracy among the listed supervised models at approximately 80.27%.
- Logistic Regression achieved 80.20% accuracy and provided a useful baseline.
- Balanced Logistic Regression improved churn recall to approximately 78%.
- Balanced SVC achieved approximately 79% churn recall, demonstrating the impact of class weighting.
- The ANN achieved approximately 79.91% test accuracy.
- The results highlight the trade-off between overall accuracy and identifying customers at risk of churn.

## Key Findings

1. **Class imbalance matters:** Standard models can achieve reasonable accuracy while missing a considerable number of actual churn cases.

2. **Evaluation metrics should reflect the business problem:** Churn recall is particularly important when the objective is to identify customers who may leave.

3. **Customer behaviour has multiple dimensions:** Tenure and billing characteristics provide useful ways to explore customer groups.

4. **Different approaches serve different purposes:** Supervised learning predicts churn, clustering explores customer segments, and anomaly detection identifies unusual numerical observations.

5. **Model comparison is essential:** The model with the highest accuracy is not necessarily the most suitable choice for every churn-related objective.

## Repository Structure

```text
Customer-Churn-Prediction/
│
├── Supervised.ipynb
├── Best_Model_Project.ipynb
├── DeepLearning.ipynb
├── Unsupervised_ML_Algos.ipynb
├── IsolationForest.ipynb
├── PySpark.ipynb
│
└── README.md
```

## Getting Started

### Prerequisites

Python 3.10 or later is recommended.

Install the required libraries:

```bash
pip install pandas numpy matplotlib scikit-learn openpyxl tensorflow pyspark
```

### Dataset Setup

Place the Telco Customer Churn dataset in an accessible location and update the dataset path in the notebooks.

Some notebooks were developed in Databricks and use a Databricks Volume path. Replace those paths with your local dataset path when running outside Databricks.

### Running the Notebooks

Run the notebooks in Jupyter Notebook, JupyterLab, or Databricks.

Suggested exploration order:

1. `PySpark.ipynb` – Dataset exploration with Spark.
2. `Supervised.ipynb` – Classification and preprocessing.
3. `Best_Model_Project.ipynb` – Additional model experiments.
4. `DeepLearning.ipynb` – Neural network implementation.
5. `Unsupervised_ML_Algos.ipynb` – PCA and K-Means.
6. `IsolationForest.ipynb` – Anomaly detection.

## Limitations & Scope

- The project uses a held-out test set for model evaluation; the reported results are not evidence of performance on future production data.
- Clustering and anomaly detection were performed using numerical customer attributes rather than the full feature set.
- The anomaly detection output identifies unusual numerical observations; it does not establish that those customers are churners or fraudulent.
- The clustering analysis explores customer patterns and does not independently validate churn-risk segments.
- No production deployment or live churn prediction service is included in this project.

## Future Improvements

- Perform systematic hyperparameter tuning and cross-validation.
- Compare additional evaluation metrics such as ROC-AUC, precision, F1-score, and PR-AUC.
- Explore threshold tuning for churn identification.
- Investigate feature importance and model explainability using SHAP.
- Validate clustering quality using appropriate clustering metrics.
- Examine whether anomaly patterns are associated with churn outcomes.
- Build a reusable prediction pipeline and deployment interface.

---

## Author

**Ajay Tiwari**

Data Engineering, Management & Governance Associate | Accenture

- [GitHub](https://github.com/AjayTiwari94)
- [LinkedIn](https://www.linkedin.com/in/ajaytiwari94/)
- [Portfolio](https://ajay-tiwari94-portfolio.vercel.app)

---

*Built as a hands-on exploration of customer churn prediction, model evaluation, and machine learning techniques.*
