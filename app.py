import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor

st.title("Relationship Probability Predictor")

# Load data
train = pd.read_csv("train.csv")

# Prepare features
X = train.drop(['ID', 'relationship_probability'], axis=1)
y = train['relationship_probability']

# One hot encoding
X = pd.get_dummies(X)
X = X.fillna(0)

# Train model
model = RandomForestRegressor(n_estimators=300, random_state=42)
model.fit(X, y)

st.success("Model trained successfully!")

# File uploader
uploaded_file = st.file_uploader("Upload CSV for prediction")

if uploaded_file is not None:
    input_data = pd.read_csv(uploaded_file)

    ids = input_data['ID'] if 'ID' in input_data.columns else range(len(input_data))

    if 'ID' in input_data.columns:
        input_data = input_data.drop(['ID'], axis=1)

    input_data = pd.get_dummies(input_data)
    input_data = input_data.reindex(columns=X.columns, fill_value=0)

    if st.button("Predict Relationship Probability"):
        preds = model.predict(input_data)
        preds = np.clip(preds, 0, 100)

        result = pd.DataFrame({
            "ID": ids,
            "Predicted_probability": preds
        })

        st.write(result)
