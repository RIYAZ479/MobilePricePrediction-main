# Random Forest Regressor for Mobile Price Prediction

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Load the dataset
data = pd.read_csv('Dataset/Mobilephone_data_final.csv')
data.drop(columns='Sr. No.', inplace=True)

# Feature and target selection
x = data.copy()
y = data['Price']
x.drop(columns=['Price', 'Name'], inplace=True)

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

# Initialize and train the Random Forest Regressor
rf_reg = RandomForestRegressor(n_estimators=100, random_state=441, max_depth=15, min_samples_split=5)
rf_reg.fit(X_train, y_train)

# Predict
y_pred = rf_reg.predict(X_test)

# Evaluate
RMSE = np.sqrt(mean_squared_error(y_test, y_pred))
MAE = mean_absolute_error(y_test, y_pred)
R_squared = r2_score(y_test, y_pred)

print("=" * 50)
print("Random Forest Regressor Results")
print("=" * 50)
print(f"Root Mean Squared Error (RMSE): {RMSE:.4f}")
print(f"Mean Absolute Error (MAE): {MAE:.4f}")
print(f"R-squared (R²): {R_squared:.4f}")
