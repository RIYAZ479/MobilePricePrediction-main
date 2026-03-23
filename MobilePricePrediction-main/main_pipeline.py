import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import shap
import pickle
import os

# 1. Load Data
dataset_path = 'Dataset/Mobilephone_data_refined.csv'
df = pd.read_csv(dataset_path)

# Strip whitespace from column names
df.columns = df.columns.str.strip()

# 2. Data Preprocessing
# Drop unnecessary columns
drop_cols = ['Sr. No.', 'Name']
df = df.drop([c for c in drop_cols if c in df.columns], axis=1)

# Target
target_col = 'Price'

# Convert numeric columns, handling errors
numeric_candidates = ['Battery capacity (mAh)', 'Screen size (inches)', 'Resolution x', 'Resolution y', 
                      'RAM (MB)', 'Internal storage (GB)', 'Rear camera', 'Front camera', 
                      'Number of SIMs', 'Price']

for col in numeric_candidates:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Handle missing values for numeric
df = df.fillna(df.median(numeric_only=True))

# Identify categorical columns (remaining object types)
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

# Handle missing values for categorical
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# 3. Advanced Feature Engineering
if 'Battery capacity (mAh)' in df.columns and 'Screen size (inches)' in df.columns:
    df['Battery_Efficiency'] = df['Battery capacity (mAh)'] / (df['Screen size (inches)'] + 1e-5)

if 'Rear camera' in df.columns and 'Front camera' in df.columns:
    df['Camera_Score'] = df['Rear camera'] + df['Front camera']

if 'Internal storage (GB)' in df.columns and 'RAM (MB)' in df.columns:
    df['Storage_to_RAM'] = df['Internal storage (GB)'] / (df['RAM (MB)'] / 1024 + 1e-5)

# PPI (Pixels Per Inch)
if all(c in df.columns for c in ['Resolution x', 'Resolution y', 'Screen size (inches)']):
    df['PPI'] = np.sqrt(df['Resolution x']**2 + df['Resolution y']**2) / (df['Screen size (inches)'] + 1e-5)

# 4. Advanced Scoring Features
df['Flagship_Score'] = ((df['RAM (MB)'] / 12288 * 40) + 
                        (df['Camera_Score'] / 200 * 30) + 
                        (df['PPI'] / 500 * 30)).clip(0, 100)

df['Portability_Score'] = (100 - (df['Screen size (inches)'] - 3) / (10 - 3) * 100).clip(0, 100)

# Update numeric list with new features implicitly by using X = df.drop...

# 4. Encoding Categorical Variables
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    if col == 'Model':
        # Inject 'Custom / New Model' into the encoder to gracefully handle unseen variants
        unique_vals = list(df[col].astype(str).unique())
        if 'Custom / New Model' not in unique_vals:
            unique_vals.append('Custom / New Model')
        le.fit(unique_vals)
        df[col] = le.transform(df[col].astype(str))
    else:
        df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# 5. Feature Selection and Splitting
X = df.drop(target_col, axis=1)
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 7. Model Training
y_train_log = np.log1p(y_train)

models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'XGBoost': XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
}

results = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train_log)
    predictions_log = model.predict(X_test_scaled)
    predictions = np.expm1(predictions_log)
    
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2}
    print(f"{name} Results: MAE={mae:.2f}, RMSE={rmse:.2f}, R2={r2:.2f}")

# 8. Hybrid Model (Random Forest + XGBoost)
rf_model = models['Random Forest']
xgb_model = models['XGBoost']

rf_preds_log = rf_model.predict(X_test_scaled)
xgb_preds_log = xgb_model.predict(X_test_scaled)

hybrid_preds_log = (rf_preds_log + xgb_preds_log) / 2
hybrid_preds = np.expm1(hybrid_preds_log)
h_mae = mean_absolute_error(y_test, hybrid_preds)
h_rmse = np.sqrt(mean_squared_error(y_test, hybrid_preds))
h_r2 = r2_score(y_test, hybrid_preds)
results['Hybrid (RF+XGB)'] = {'MAE': h_mae, 'RMSE': h_rmse, 'R2': h_r2}
print(f"Hybrid Results: MAE={h_mae:.2f}, RMSE={h_rmse:.2f}, R2={h_r2:.2f}")

# 9. Explainable AI: SHAP
explainer = shap.TreeExplainer(xgb_model)
# shap_values = explainer.shap_values(X_test_scaled) # Optional, we'll do this in app

# 10. Save Artifacts
artifacts = {
    'hybrid_model': (rf_model, xgb_model),
    'scaler': scaler,
    'label_encoders': label_encoders,
    'feature_names': X.columns.tolist(),
    'categorical_cols': categorical_cols
}

with open('model_artifacts.pkl', 'wb') as f:
    pickle.dump(artifacts, f)

# Output for Journal
results_df = pd.DataFrame(results).T
results_df.to_csv('model_comparison.csv')
print("\nModel Comparison Table:")
print(results_df)

print("\nModel pipeline completed successfully!")
