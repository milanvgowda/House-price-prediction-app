import streamlit as st
import pickle
import numpy as np
import pandas as pd

model = pickle.load(open('Housemodel.pkl','rb'))
scaler = pickle.load(open('Housescaler.pkl','rb'))
columns = pickle.load(open('Housecolumns.pkl','rb'))

st.title("House Price Prediction App")

sqft = st.number_input("Square Footage", value=2000)
bed = st.number_input("Bedrooms", value=3)
bath = st.number_input("Bathrooms", value=2)
year = st.number_input("Year Built", value=2000)
lot = st.number_input("Lot Size", value=2.5)
garage = st.number_input("Garage Size", value=2)
quality = st.number_input("Neighborhood Quality (1-10)", value=5)

if st.button("Predict Price"):
    
    input_dict = {
        "Square_Footage": sqft,
        "Num_Bedrooms": bed,
        "Num_Bathrooms": bath,
        "Year_Built": year,
        "Lot_Size": lot,
        "Garage_Size": garage,
        "Neighborhood_Quality": quality
    }

    input_df = pd.DataFrame([input_dict])
    input_df = input_df[columns]

    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)

    st.success(f"Estimated House Price: {prediction[0]:,.2f}")