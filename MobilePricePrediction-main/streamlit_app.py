import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Set page config
st.set_page_config(page_title="Mobile Price Predictor & Market Analyst", layout="wide")

# Custom CSS for Premium Look
st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 15px !important;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    div.block-container {
        padding-top: 2rem !important;
        padding-bottom: 0rem !important;
    }
    </style>
    """, unsafe_allow_html=True)

# Title and Description
st.title("📱 Smart Mobile Price & Market Analyst")
st.markdown("""
Enter specifications to see **Predicted Price**, **Usage Analysis**, and **Market Benchmarking**.
Now featuring **Flagship Potential** and **Portability** metrics!
""")

# Load Resources
@st.cache_resource
def load_resources():
    try:
        if os.path.exists('model_artifacts.pkl'):
            with open('model_artifacts.pkl', 'rb') as f:
                artifacts = pickle.load(f)
        else:
            return None, None
        
        dataset_path = 'Dataset/Mobilephone_data_refined.csv'
        if os.path.exists(dataset_path):
            df_full = pd.read_csv(dataset_path)
            df_full.columns = df_full.columns.str.strip()
            # Handle Price conversion in full df for charts
            df_full['Price'] = pd.to_numeric(df_full['Price'], errors='coerce').fillna(0)
            return artifacts, df_full
        return artifacts, None
    except Exception as e:
        st.error(f"Error loading resources: {e}")
        return None, None

artifacts, df_full = load_resources()

if artifacts is None:
    st.error("Model artifacts not found. Please run the training pipeline.")
    st.stop()

hybrid_model = artifacts['hybrid_model']
scaler = artifacts['scaler']
label_encoders = artifacts['label_encoders']
feature_names = artifacts['feature_names']

# Pre-compute brand-to-models index once (cached) for fast dropdown updates
@st.cache_data
def build_brand_model_index(_df):
    if _df is None:
        return {}
    index = {}
    for brand, group in _df.groupby('Brand'):
        index[brand] = sorted(group['Model'].dropna().unique().tolist())
    return index

@st.cache_data
def get_model_specs(_df, model_name):
    """Return spec dict for a model name, cached for speed."""
    if _df is None or model_name == 'Custom / New Model':
        return {}
    rows = _df[_df['Model'] == model_name]
    if rows.empty:
        return {}
    row = rows.iloc[0]
    return {
        'ram': int(row.get('RAM (MB)', 4096)) // 1024,
        'storage': int(row.get('Internal storage (GB)', 128)),
        'battery': int(row.get('Battery capacity (mAh)', 5000)),
        'screen': float(row.get('Screen size (inches)', 6.5)),
        'rear': int(row.get('Rear camera', 64)),
        'front': int(row.get('Front camera', 12)),
        'processor': row.get('Processor', '')
    }

brand_model_index = build_brand_model_index(df_full)

# Sidebar inputs
st.sidebar.header("🎯 Need Assessment")
need = st.sidebar.radio("Primary Focus", 
                       ["High-End Performance 🚀", "Pro Photography 📸", "Budget Value 💰", "Compact & Portable 📱"])

default_ram = 12 if "Performance" in need else (8 if "Photography" in need else 4)
default_screen = 6.1 if "Compact" in need else 6.7

st.sidebar.markdown("---")
st.sidebar.header("⚙️ Specifications")

def get_user_inputs():
    brand = st.sidebar.selectbox("Brand", label_encoders['Brand'].classes_)
    
    # Dynamic Model Selection - uses cached index, not a live df filter
    available_models = ["Custom / New Model"] + brand_model_index.get(brand, [])
    model_name = st.sidebar.selectbox("Model", available_models, help="Select a known model to auto-fill specs, or select Custom.")
    
    # Auto-fill specs using cached lookup
    storage_options = [32, 64, 128, 256, 512, 1024]
    specs = get_model_specs(df_full, model_name)
    d_ram = specs.get('ram', default_ram)
    d_screen = specs.get('screen', default_screen)
    d_storage = specs.get('storage', 128)
    d_battery = specs.get('battery', 5000)
    d_rear = specs.get('rear', 64)
    d_front = specs.get('front', 12)
    
    if d_storage not in storage_options:
        d_storage = min(storage_options, key=lambda x: abs(x - d_storage))

    ram_gb = st.sidebar.slider("RAM (GB)", 1, 32, value=int(d_ram))
    storage = st.sidebar.selectbox("Storage (GB)", storage_options, index=storage_options.index(d_storage))
    battery = st.sidebar.number_input("Battery (mAh)", 500, 10000, value=int(d_battery))
    screen_size = st.sidebar.slider("Screen (inches)", 3.0, 10.0, value=float(d_screen))
    
    rear_cam = st.sidebar.number_input("Rear Cam (MP)", 0, 200, value=int(d_rear))
    front_cam = st.sidebar.number_input("Front Cam (MP)", 0, 100, value=int(d_front))
    
    # Persona
    persona = "High-Performance Gaming 🎮" if "Performance" in need else \
              ("Professional Photography 📸" if "Photography" in need else \
               ("Business & Multitasking 💼" if "Value" in need else "Standard"))

    proc_map = {
        "Snapdragon 8 Gen-Series (Flagship)": "Snapdragon 8 Gen-Series",
        "MediaTek Dimensity (Premium)": "MediaTek Dimensity",
        "Apple A-Series Bionic": "Apple A-Series",
        "Google Tensor": "Google Tensor",
        "Snapdragon 7-series (Mid-Range)": "Snapdragon 7-series",
        "Snapdragon 6-series (Standard)": "Snapdragon 6-series",
        "MediaTek Helio G-Series (Budget)": "MediaTek Helio G-Series"
    }
    # Attempt to pre-select processor based on cached specs, default to 0 otherwise
    proc_index = 0
    actual_proc = specs.get('processor', '')
    for i, key in enumerate(proc_map.keys()):
        if proc_map[key] == actual_proc:
            proc_index = i
            break
                 
    proc_label = st.sidebar.selectbox("Processor Brand", list(proc_map.keys()), index=proc_index)
    proc_name = proc_map[proc_label]
    
    data = {
        'Brand': brand, 'Model': model_name, 'Battery capacity (mAh)': battery, 'Screen size (inches)': screen_size,
        'Touchscreen': "Yes", 'Resolution x': 1080, 'Resolution y': 2400,
        'Processor': proc_name, 'RAM (MB)': ram_gb * 1024, 'Internal storage (GB)': storage,
        'Rear camera': rear_cam, 'Front camera': front_cam, 'Operating system': "Android",
        'Number of SIMs': 2, '3G': "Yes", '4G/ LTE': "Yes",
        'Wi-Fi': "Yes", 'Bluetooth': "Yes", 'GPS': "Yes",
        'Persona': persona
    }
    return pd.DataFrame([data])

input_df = get_user_inputs()

if st.button("🚀 Analyze Market Position & Price"):
    # 1. Feature Engineering
    input_df['Battery_Efficiency'] = input_df['Battery capacity (mAh)'] / (input_df['Screen size (inches)'] + 1e-5)
    input_df['Camera_Score'] = input_df['Rear camera'] + input_df['Front camera']
    input_df['Storage_to_RAM'] = input_df['Internal storage (GB)'] / (input_df['RAM (MB)'] / 1024 + 1e-5)
    input_df['PPI'] = np.sqrt(1080**2 + 2400**2) / (input_df['Screen size (inches)'] + 1e-5)
    
    # NEW Advanced Scoring
    # Custom weight for Processor Brand in Flagship Score
    proc_weights = {
        'Snapdragon 8 Gen-Series': 40, 'Apple A-Series': 40, 'Google Tensor': 35,
        'MediaTek Dimensity': 35, 'Snapdragon 7-series': 25, 
        'Snapdragon 6-series': 15, 'MediaTek Helio G-Series': 10
    }
    proc_score = proc_weights.get(input_df['Processor'].iloc[0], 10)
    
    input_df['Flagship_Score'] = ((input_df['RAM (MB)'] / 12288 * 30) + 
                                  (input_df['Camera_Score'] / 200 * 30) + 
                                  (input_df['PPI'] / 500 * 20) +
                                  (proc_score)).clip(0, 100)
    input_df['Portability_Score'] = (100 - (input_df['Screen size (inches)'] - 3) / (10 - 3) * 100).clip(0, 100)

    # 2. Prediction - Robust Encoding
    input_proc = input_df.copy()
    
    for col in feature_names:
        if col in label_encoders:
            le = label_encoders[col]
            val = str(input_proc[col].iloc[0]) if col in input_proc.columns else ''
            if val in le.classes_:
                input_proc[col] = le.transform([val])[0]
            else:
                # Unknown value → use 0 (neutral encoding)
                input_proc[col] = 0
        else:
            if col in input_proc.columns:
                input_proc[col] = pd.to_numeric(input_proc[col], errors='coerce').fillna(0)
            else:
                # Missing feature → fill with 0
                input_proc[col] = 0

    try:
        input_scaled = scaler.transform(input_proc[feature_names])
        input_scaled = np.nan_to_num(input_scaled, nan=0.0, posinf=0.0, neginf=0.0)
        
        rf_model, xgb_model = hybrid_model
        rf_log = rf_model.predict(input_scaled)
        xgb_log = xgb_model.predict(input_scaled)
        prediction_log = (rf_log + xgb_log) / 2
        
        # Clamp: log(2999) ~ 8.0, log(250000) ~ 12.4
        prediction_log = np.clip(prediction_log, 8.0, 12.4)
        prediction = np.expm1(prediction_log)
        
        if not np.isfinite(prediction[0]) or prediction[0] <= 0:
            st.error("Prediction failed - please check inputs.")
            st.stop()
    except Exception as e:
        st.error(f"Prediction Error: {e}")
        st.stop()

    
    # RESULTS ROW 1
    st.markdown("---")
    res1, res2, res3 = st.columns(3)
    with res1:
        st.metric("🎯 Predicted Market Price", f"₹{prediction[0]:,.2f}")
    with res2:
        st.metric("💎 Flagship Potential", f"{int(input_df['Flagship_Score'].iloc[0])}%")
    with res3:
        st.metric("🏃 Portability Index", f"{int(input_df['Portability_Score'].iloc[0])}%")

    # RESULTS ROW 2 (Usage & Benchmarks)
    st.markdown("---")
    colA, colB = st.columns(2)
    
    with colA:
        st.subheader("🔥 Brand Popularity")
        if df_full is not None:
            brand_name = input_df['Brand'].iloc[0]
            # Calculate % share in dataset as a proxy for usage/popularity
            total_phones = len(df_full)
            brand_phones = len(df_full[df_full['Brand'] == brand_name])
            share = (brand_phones / total_phones) * 100
            
            st.write(f"Across the market, **{brand_name}** represents approximately **{share:.1f}%** of widely used models in our database.")
            st.metric("Market Usage Index", f"{int(share * 2.5)}/100", help="Relative popularity index based on model variety and prevalence.")
            
            # Simple Progress Bar for share
            st.progress(share / 100)
            st.info(f"💡 This brand has **{brand_phones}** active models currently tracked in our analysis.")

    with colB:
        st.subheader("🛒 Platform Comparison")
        base_price = float(prediction[0])
        
        # Simulate Platform Pricing Heuristics
        flipkart_price = round(base_price * 0.985, -1) # 1.5% discount
        amazon_price = round(base_price * 0.99, -1)   # 1% discount
        
        c1, c2 = st.columns(2)
        with c1:
            st.image("https://upload.wikimedia.org/wikipedia/commons/2/29/Amazon_logo.svg", width=60)
            st.write(f"**Est. Price:** ₹{amazon_price:,.0f}")
            st.caption("Prime Advantage Available")
        with c2:
            # Simple text label since I can't guarantee logo availability
            st.markdown("### Flipkart")
            st.write(f"**Est. Price:** ₹{flipkart_price:,.0f}")
            st.caption("Big Billion Days Insights")
            
        st.markdown("---")
        cheapest = "Flipkart" if flipkart_price < amazon_price else "Amazon"
        st.success(f"✅ **Market Tip:** You could save ~₹{abs(amazon_price - flipkart_price):,.0f} by checking **{cheapest}** first.")

    with colB:
        st.subheader("⚡ Usage Performance")
        active_hours = input_df['Battery capacity (mAh)'].iloc[0] / (input_df['Screen size (inches)'].iloc[0] * 50 + 100)
        lifespan = (input_df['RAM (MB)'].iloc[0] / 1024) * 0.4 + 1.5
        
        st.write(f"🚀 **Multitasking:** {'Exceptional' if input_df['RAM (MB)'].iloc[0] >= 12288 else 'Good'}")
        st.write(f"🔋 **Screen-On Time:** ~{active_hours:.1f} Hours")
        st.write(f"📅 **Estimated Life:** ~{lifespan:.1f} Years")
        
        # Compatibility Score
        persona = input_df['Persona'].iloc[0]
        st.write(f"🧠 **{persona} Match:**")
        score = input_df['Flagship_Score'].iloc[0] if "Gaming" in persona else (70 if "Photography" in persona else 85)
        st.progress(score/100)

    # EXPERT RECOMMENDATIONS
    if df_full is not None:
        st.markdown("---")
        st.subheader("🛒 Professional Recommendations for You")
        budget = prediction[0]
        # Filter by similar specs (same RAM ±2GB, similar price bracket)
        target_ram = input_df['RAM (MB)'].iloc[0]
        alts = df_full[(df_full['Price'] >= budget * 0.8) & (df_full['Price'] <= budget * 1.25) &
                       (df_full['RAM (MB)'] >= target_ram - 2048) & (df_full['RAM (MB)'] <= target_ram + 4096)].copy()
        
        # If too restrictive, fallback to just price
        if alts.empty:
            alts = df_full[(df_full['Price'] >= budget * 0.8) & (df_full['Price'] <= budget * 1.25)].copy()

        if not alts.empty:
            # Rank by closest price to predicted
            alts['Rank'] = -abs(alts['Price'] - budget)
            top_alts = alts.sort_values('Rank', ascending=False).head(4)
            rec_cols = st.columns(4)
            for i, (idx, row) in enumerate(top_alts.iterrows()):
                with rec_cols[i]:
                    st.info(f"**{row['Model']}**\n\nPrice: ₹{row['Price']:,.0f}")
                    st.caption(f"{int(row['RAM (MB)']/1024)}GB RAM | {row['Battery capacity (mAh)']}mAh\n\n{row['Processor']}")
                    st.write("Best for: " + ("Premium User" if row['Price'] > 50000 else "Smart Shopper"))

if os.path.exists('model_comparison.csv'):
    st.sidebar.markdown("---")
    st.sidebar.subheader("📈 Model Training Accuracy")
    stats = pd.read_csv('model_comparison.csv', index_col=0)
    st.sidebar.caption("Validated using 20% hold-out test set.")
    
    # Show real Rs. errors formatting nicely
    st.sidebar.dataframe(stats[['MAE', 'RMSE', 'R2']].style.format({
        'MAE': '₹{:,.0f}',
        'RMSE': '₹{:,.0f}',
        'R2': '{:.2f}'
    }))
