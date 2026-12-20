import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

CLASS_NAMES = {1: "Spruce/Fir", 2: "Lodgepole Pine", 3: "Ponderosa Pine", 4: "Cottonwood/Willow",
               5: "Aspen", 6: "Douglas-fir", 7: "Krummholz"}
BASE = Path(__file__).parent


@st.cache_resource
def load():
    model = joblib.load(BASE / "models" / "forest_cover_xgb.joblib")
    ranges = json.loads((BASE / "models" / "feature_ranges.json").read_text())
    return model, ranges


model, ranges = load()
st.title("Forest cover type predictor")
st.caption("Predicts the dominant tree cover of a 30 m x 30 m patch (UCI Covertype, XGBoost).")

left, right = st.columns(2)
values = {}
for i, (name, r) in enumerate(ranges["continuous"].items()):
    col = left if i % 2 == 0 else right
    values[name] = col.slider(name, float(r["min"]), float(r["max"]), float(r["median"]))

wild = st.selectbox("Wilderness area", list(range(4)))
soil = st.selectbox("Soil type", list(range(40)))
for i in range(4):
    values[f"Wilderness_Area_{i}"] = 1.0 if i == wild else 0.0
for i in range(40):
    values[f"Soil_Type_{i}"] = 1.0 if i == soil else 0.0

row = pd.DataFrame([values])[ranges["columns"]]
proba = model.predict_proba(row)[0]
best = int(proba.argmax())
st.subheader(f"Predicted: {CLASS_NAMES[best + 1]} ({proba[best]:.0%})")
st.bar_chart(pd.Series(proba, index=[CLASS_NAMES[i] for i in range(1, 8)]))
