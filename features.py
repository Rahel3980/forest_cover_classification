import numpy as np
import pandas as pd


def add_features(X):
    """Add engineered features to a Covertype dataframe (raw columns are kept)."""
    X = X.copy()
    h = "Horizontal_Distance_To_Hydrology"
    v = "Vertical_Distance_To_Hydrology"
    r = "Horizontal_Distance_To_Roadways"
    f = "Horizontal_Distance_To_Fire_Points"

    X["Hydro_Euclid"] = np.hypot(X[h], X[v])
    X["Elev_minus_VDH"] = X["Elevation"] - X[v]
    X["Elev_minus_HDH"] = X["Elevation"] - 0.2 * X[h]

    X["Hydro_Fire_Sum"] = X[h] + X[f]
    X["Hydro_Fire_Diff"] = X[h] - X[f]
    X["Hydro_Road_Sum"] = X[h] + X[r]
    X["Hydro_Road_Diff"] = X[h] - X[r]
    X["Fire_Road_Sum"] = X[f] + X[r]
    X["Fire_Road_Diff"] = X[f] - X[r]

    X["Aspect_sin"] = np.sin(np.deg2rad(X["Aspect"]))
    X["Aspect_cos"] = np.cos(np.deg2rad(X["Aspect"]))
    X["Hillshade_Sum"] = X["Hillshade_9am"] + X["Hillshade_Noon"] + X["Hillshade_3pm"]

    wild = [c for c in X.columns if c.startswith("Wilderness_Area")]
    soil = [c for c in X.columns if c.startswith("Soil_Type")]
    X["Wilderness_Id"] = X[wild].to_numpy().argmax(axis=1)
    X["Soil_Id"] = X[soil].to_numpy().argmax(axis=1)
    return X
