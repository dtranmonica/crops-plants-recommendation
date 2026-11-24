import pandas as pd
import streamlit as st

from src.predict import load_model, predict_top_k

MODEL_PATH = "models/crop_rf.joblib"

FEATURES = {
    "N": (0.0, 140.0, 37.0),
    "P": (5.0, 145.0, 51.0),
    "K": (5.0, 205.0, 32.0),
    "temperature": (8.8, 43.7, 25.6),
    "humidity": (14.3, 100.0, 80.5),
    "ph": (3.5, 9.9, 6.4),
    "rainfall": (20.2, 298.6, 94.9),
}

st.set_page_config(page_title='Crop Recommendation (Practice Purpose Only)')
@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)

model = get_model()

st.title("Crop Recommendation (Practice App)")
st.warning("Practice project. Trained on a Kaggle dataset of unclear origin; "
           "not for real farming decisions.")

with st.form('input_form'):
    values = {}
    left, right = st.columns(2)
    for i, (name, (lo, hi, default)) in enumerate(FEATURES.items()):
        box = left if i % 2 == 0 else right
        values[name] = box.number_input(name, min_value=lo, max_value=hi, value=default)
    submitted = st.form_submit_button('Predict')

if submitted:
    row = pd.DataFrame([values], columns=list(FEATURES))
    top3 = predict_top_k(model, row, k=3)
    result = pd.DataFrame(top3).set_index("crop")
    st.subheader("Top 3")
    st.bar_chart(result)
    st.dataframe(result.style.format("{:.2f}"))
    