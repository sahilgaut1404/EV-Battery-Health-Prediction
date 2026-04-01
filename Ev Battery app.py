import pickle
import pandas as pd
import streamlit as st

st.title("🔋 Battery SOH Predictor")

model = pickle.load(open("battery_model.pkl", "rb"))
cols = pickle.load(open("battery_columns.pkl", "rb"))

st.subheader("Enter Battery Details:")

cycle = st.number_input("Cycle", value=100)
chI = st.number_input("Charging Current (chI)", value=1.5)
chV = st.number_input("Charging Voltage (chV)", value=4.2)
chT = st.number_input("Charging Temperature (chT)", value=25.0)

disI = st.number_input("Discharging Current (disI)", value=1.2)
disV = st.number_input("Discharging Voltage (disV)", value=3.7)
disT = st.number_input("Discharging Temperature (disT)", value=26.0)

BCt = st.number_input("Battery Capacity Time (BCt)", value=1000.0)

input_data = {
    "cycle": cycle,
    "chI": chI,
    "chV": chV,
    "chT": chT,
    "disI": disI,
    "disV": disV,
    "disT": disT,
    "BCt": BCt
}

inp = pd.DataFrame([input_data])

inp = inp.reindex(columns=cols, fill_value=0)

if st.button("Predict SOH"):
    pred = model.predict(inp)
    st.success(f"Predicted SOH: {round(pred[0], 2)} %")
