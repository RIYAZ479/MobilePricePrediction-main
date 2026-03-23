@echo off
title Mobile Price Predictor Launcher
cd /d "c:\Users\bruce\Downloads\MobilePricePrediction-main\MobilePricePrediction-main"
echo Activating environment...
call venv_mlprice\Scripts\activate
echo Starting Streamlit...
streamlit run streamlit_app.py
pause
