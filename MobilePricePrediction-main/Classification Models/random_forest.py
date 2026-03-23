# Random Forest Classifier for Mobile Price Prediction

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load the dataset
data = pd.read_csv('Dataset/Mobilephone_data_final.csv')
data.drop(columns='Sr. No.', inplace=True)

# Bin the 'Price' into categories
bins = [0, 10000, 20000, 30000, 40000, np.inf]
labels = ['0-10k', '10k-20k', '20k-30k', '30k-40k', '40k+']
data['PriceCategory'] = pd.cut(data['Price'], bins=bins, labels=labels, right=False)

# Feature and target selection
x = data.copy()
y = data['PriceCategory']
x.drop(columns=['Price', 'Name', 'PriceCategory'], inplace=True)

# Encode categorical features
for column in ['Brand', 'Model', 'Operating system']:
    le = LabelEncoder()
    x[column] = le.fit_transform(x[column])

# OneHot Encoding
ct = ColumnTransformer(
    transformers=[('encoder', OneHotEncoder(), [4, 13, 14, 15, 17, 18])],
    remainder='passthrough'
)
x = np.array(ct.fit_transform(x))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=441
)

# Feature Scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Initialize and train the Random Forest Classifier
rf_clf = RandomForestClassifier(n_estimators=100, random_state=441, max_depth=15, min_samples_split=5)
rf_clf.fit(X_train, y_train)

# Predict
y_pred = rf_clf.predict(X_test)

# Evaluate
print("=" * 50)
print("Random Forest Classifier Results")
print("=" * 50)
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}")
