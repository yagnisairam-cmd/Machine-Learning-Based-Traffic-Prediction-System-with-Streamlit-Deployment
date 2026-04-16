import streamlit as st
import pickle
import numpy as np
model = pickle.load(open("traffic_model.pkl","rb"))
scaler = pickle.load(open("scaler.pkl","rb"))
st.title("Traffic Situation Prediction")
st.write("Enter vehicle details to predict traffic situation.")
date = st.number_input("Date (Day of Month)",1,31)
car = st.number_input("Car Count",0)
bike = st.number_input("Bike Count",0)
bus = st.number_input("Bus Count",0)
truck = st.number_input("Truck Count",0)
hour = st.slider("Hour of Day",0,23)
day = st.slider("Day of Week (0=Mon, 6=Sun)",0,6)
if st.button("Predict Traffic"):
    data = np.array([[date,car,bike,bus,truck,hour,day]])
    data_scaled = scaler.transform(data)
    prediction = model.predict(data_scaled)[0]
    if prediction == 0:
        result = "Heavy Traffic"
    elif prediction == 1:
        result = "High Traffic"
    elif prediction == 2:
        result = "Low Traffic"
    else:
        result = "Normal Traffic"
    st.success(f"Predicted Traffic Situation: {result}")