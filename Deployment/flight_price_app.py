import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import pickle

# Load model and preprocessing info
model = RandomForestRegressor()
with open(r'X:\Machine Learning\Projects\Flight Ticket\Deployment\rf_model.pkl','rb') as f:
    loaded_model = pickle.load(f)

with open(r'X:\Machine Learning\Projects\Flight Ticket\Deployment\model_preprocessing.pkl','rb') as f:
    preprocess = pickle.load(f)

st.title("✈️ Flight Ticket Price Prediction")

# Mapping dictionaries
stops_map = {'Non-stop': 0, '1 Stop': 1, 'More than 1 Stop': 2}
class_map = {'Economy': 0, 'Business': 1}

feature_order = preprocess['feature_order']

# Tabs
tab1, tab2 = st.tabs(["Flight Info", "Travel Details"])

with tab1:
    airline = st.selectbox("Select Airline", ['SpiceJet','Air Asia','Vistara','GO FIRST','Indigo','Air India'])
    source_city = st.selectbox("Source City", ["Delhi", "Mumbai", "Bangalore", "Kolkata", "Hyderabad", "Chennai"])
    departure_time = st.selectbox("Departure Time", ['Evening', 'Early Morning', 'Morning', 'Afternoon', 'Night', 'Late Night'])
    stops = st.selectbox("Number of Stops", list(stops_map.keys()))

with tab2:
    arrival_time = st.selectbox("Arrival Time", ['Night', 'Morning', 'Early Morning', 'Afternoon', 'Evening', 'Late Night'])
    destination_city = st.selectbox("Destination City", ["Delhi", "Mumbai", "Bangalore", "Kolkata", "Hyderabad", "Chennai"])
    flight_class = st.selectbox("Class", ["Economy", "Business"])
    duration = st.number_input("Duration (hours)", min_value=0.00, step=0.15)
    days_left = st.number_input("Days Left Until Flight", min_value=0, step=1)

    if st.button("Predict Ticket Price"):
        try:
            # Map categorical to numeric
            stops_val = stops_map[stops]
            class_val = class_map[flight_class]

            # Build dataframe
            input_data = pd.DataFrame([{
                "airline": airline,
                "source_city": source_city,
                "departure_time": departure_time,
                "stops": stops_val,
                "arrival_time": arrival_time,
                "destination_city": destination_city,
                "class": class_val,
                "days_left": days_left,
                "duration_minutes": round(duration * 60)
                }])
            
            # One-hot encode for categorical features
            input_encoded = pd.get_dummies(input_data)

            # Align with training columns
            input_encoded = input_encoded.reindex(columns=feature_order, fill_value=0)

            # Predict
            prediction = loaded_model.predict(input_encoded)[0]
            inr_to_usd = 0.027
            prediction_usd = prediction * inr_to_usd
            st.success(f"Predicted Ticket Price: ₹{prediction:.2f} / ${prediction_usd:.2f}")

        except Exception as e:
            st.error(f"Error: {e}")