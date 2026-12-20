import sys
from pathlib import Path

import joblib
import pandas as pd

CLASS_NAMES = {1: "Spruce/Fir", 2: "Lodgepole Pine", 3: "Ponderosa Pine", 4: "Cottonwood/Willow",
               5: "Aspen", 6: "Douglas-fir", 7: "Krummholz"}
MODEL_PATH = Path(__file__).parent / "models" / "forest_cover_xgb.joblib"


def predict(df):
    model = joblib.load(MODEL_PATH)
    labels = model.predict(df) + 1
    confidence = model.predict_proba(df).max(axis=1)
    return pd.DataFrame({"cover_type": labels,
                         "name": [CLASS_NAMES[i] for i in labels],
                         "confidence": confidence.round(3)})


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "sample_input.csv"
    print(predict(pd.read_csv(path)).to_string(index=False))
