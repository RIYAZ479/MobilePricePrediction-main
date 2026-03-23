# Mobile Price Prediction

Welcome to the Mobile Price Prediction project! This repository contains code for predicting mobile phone prices using various machine learning models. It includes data preprocessing, model training, and evaluation for both regression and classification tasks.

## Table of Contents

- [Dataset](#dataset)
- [Data Preprocessing](#data-preprocessing)
- [Data Preprocessing](#data-preprocessing)
- [Models](#models)
  - [Regression Models](#regression-models)
  - [Classification Models](#classification-models)
- [Results](#results)

## Dataset

The dataset used in this project is `Mobilephone_data_final.csv`. It contains information about mobile phones, including:

- `Brand`
- `Model`
- `Operating system`
- `Price`
- Additional features relevant to mobile phones

## Data Preprocessing

1. **Loading the Dataset**

   - The dataset is loaded into a pandas DataFrame.

2. **Data Cleaning**

   - Removed the `Sr. No.` column.
   - Selected relevant features and target variables.

3. **Feature Encoding**
   - Categorical features were encoded using Label Encoding and One-Hot Encoding.

```python
for column in ['Brand', 'Model', 'Operating system']:
    le = LabelEncoder()  # Re-initialize LabelEncoder for each column
    x[column] = le.fit_transform(x[column])  # Encode categorical column and replace in DataFrame

ct = ColumnTransformer(
    transformers=[('encoder', OneHotEncoder(), [4, 13, 14, 15, 17, 18])],  # Apply OneHotEncoder to specified columns
    remainder='passthrough'  # Leave other columns unchanged
)
```

4. **Feature Scaling**
   - Features were scaled using StandardScaler.

```python
sc = StandardScaler()  # Initialize the StandardScaler

X_train = sc.fit_transform(X_train)  # Fit to the training data and transform it
X_test = sc.transform(X_test)  # Transform the test data using the same scaler
```

## Models

### Regression Models

#### Linear Regression

- **Training**: Trained the Linear Regression model.
- **Evaluation Metrics**:
  - RMSE: 4795.8816
  - MAE: 4360 (approx.)
  - R-squared (R²): 0.7219

#### k-Nearest Neighbors (kNN) Regressor

- **Training**: Trained the kNN Regressor with `n_neighbors=5`.
- **Evaluation Metrics**:
  - RMSE: 7793.4653
  - MAE: 4079.4809
  - R-squared (R²): 0.7077

#### Decision Tree Regressor *(NEW)*

- **Training**: Trained Decision Tree Regressor with `max_depth=10`, `min_samples_split=5`.
- **Evaluation Metrics**:
  - RMSE: 5146.0053
  - MAE: ~3530
  - R-squared (R²): 0.0928

#### Random Forest Regressor *(NEW)*

- **Training**: Trained Random Forest Regressor with `n_estimators=100`, `max_depth=15`.
- **Evaluation Metrics**:
  - RMSE: 4279.8232
  - MAE: ~1899
  - R-squared (R²): 0.5805

#### Support Vector Regressor (SVR) *(NEW)*

- **Training**: Trained SVR with RBF kernel, `C=1000`.
- **Evaluation Metrics**:
  - RMSE: 4868.5940
  - MAE: ~1394.9
  - R-squared (R²): 0.1990

### Classification Models

#### Logistic Regression

- **Training**: Trained Logistic Regression for price category prediction (`max_iter=1000`).
- **Evaluation Metrics**:
  - Accuracy: 0.7684

#### k-Nearest Neighbors (kNN) Classifier

- **Training**: Trained kNN Classifier with `n_neighbors=5`.
- **Evaluation Metrics**:
  - Accuracy: 0.8088

#### Decision Tree Classifier *(NEW)*

- **Training**: Trained Decision Tree Classifier with `max_depth=10`, `min_samples_split=5`.
- **Evaluation Metrics**:
  - Accuracy: 0.7059

#### Random Forest Classifier *(NEW)*

- **Training**: Trained Random Forest Classifier with `n_estimators=100`, `max_depth=15`.
- **Evaluation Metrics**:
  - Accuracy: 0.7831

#### SVM Classifier *(NEW)*

- **Training**: Trained SVM Classifier with RBF kernel, `C=10`.
- **Evaluation Metrics**:
  - Accuracy: 0.7647

## Results Comparison

### Regression Models Summary

| Model | RMSE | R² Score |
|-------|------|----------|
| Linear Regression | 4795.88 | **0.7219** |
| kNN Regressor | 7793.47 | 0.7077 |
| Decision Tree Regressor | 5146.00 | 0.0928 |
| Random Forest Regressor | 4279.82 | 0.5805 |
| SVR (RBF Kernel) | 4868.59 | 0.1990 |

### Classification Models Summary

| Model | Accuracy |
|-------|----------|
| KNN Classifier | **0.8088** |
| Random Forest Classifier | 0.7831 |
| Logistic Regression | 0.7684 |
| SVM Classifier | 0.7647 |
| Decision Tree Classifier | 0.7059 |

### Key Findings

- **Best Regression Model**: Linear Regression (R² = 0.7219) — consistently the best predictor for continuous price values.
- **Best Classification Model**: kNN Classifier (Accuracy = 80.88%) — best at categorizing prices into bins.
- **Random Forest** models performed well in both tasks, making them strong all-round choices.
- Further hyperparameter tuning (e.g., GridSearchCV, RandomizedSearchCV) could improve results.

## How to Run

```bash
# Run all models at once
python run_all.py

# Run individual models
python "Regression Models/linear_regression.py"
python "Classification Models/knn.py"
```

