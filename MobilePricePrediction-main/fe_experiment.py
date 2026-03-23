import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import os

# Load and Preprocess
df = pd.read_csv('Dataset/Mobilephone_data_final.csv')
df.columns = df.columns.str.strip()
drop_cols = ['Sr. No.', 'Name', 'Model']
df = df.drop([c for c in drop_cols if c in df.columns], axis=1)

# Categorical and Numeric
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
numeric_cols = [c for c in df.columns if c not in categorical_cols and c != 'Price']

for col in numeric_cols + ['Price']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.fillna(df.median(numeric_only=True))

# 1. Baseline Performance (No FE)
X_base = df.drop('Price', axis=1).copy()
for col in categorical_cols:
    le = LabelEncoder()
    X_base[col] = le.fit_transform(X_base[col].astype(str))

X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(X_base, df['Price'], test_size=0.2, random_state=42)
scaler = StandardScaler()
X_tr_b = scaler.fit_transform(X_train_b)
X_te_b = scaler.transform(X_test_b)

model_b = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
model_b.fit(X_tr_b, y_train_b)
preds_b = model_b.predict(X_te_b)
mae_b = mean_absolute_error(y_test_b, preds_b)
r2_b = r2_score(y_test_b, preds_b)

# 2. With Feature Engineering
df_fe = df.copy()
df_fe['Battery_Efficiency'] = df_fe['Battery capacity (mAh)'] / (df_fe['Screen size (inches)'] + 1e-5)
df_fe['Camera_Score'] = df_fe['Rear camera'] + df_fe['Front camera']
df_fe['Storage_to_RAM'] = df_fe['Internal storage (GB)'] / (df_fe['RAM (MB)'] / 1024 + 1e-5)

X_fe = df_fe.drop('Price', axis=1).copy()
for col in categorical_cols:
    le = LabelEncoder()
    X_fe[col] = le.fit_transform(X_fe[col].astype(str))

X_train_f, X_test_f, y_train_f, y_test_f = train_test_split(X_fe, df['Price'], test_size=0.2, random_state=42)
X_tr_f = scaler.fit_transform(X_train_f)
X_te_f = scaler.transform(X_test_f)

model_f = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
model_f.fit(X_tr_f, y_train_f)
preds_f = model_f.predict(X_te_f)
mae_f = mean_absolute_error(y_test_f, preds_f)
r2_f = r2_score(y_test_f, preds_f)

print(f"BASELINE: MAE={mae_b:.2f}, R2={r2_b:.2f}")
print(f"WITH FE : MAE={mae_f:.2f}, R2={r2_f:.2f}")
print(f"IMPROVEMENT: {(mae_b - mae_f)/mae_b*100:.2f}% reduction in error")
