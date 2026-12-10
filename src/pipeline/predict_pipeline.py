import os
from src.utils import load_object
from src.components.data_transformation import get_cycle_features, FEATURES


def classify(soh):
    return "Healthy" if soh >= 0.85 else "Degrading" if soh >= 0.75 else "Replace soon"


class PredictPipeline:
    def __init__(self):
        self.model = load_object(os.path.join("artifacts", "model.pkl"))

    def Predict(self, features):
        """features = DataFrame of an uploaded discharge CSV (one or many cycles)."""
        cycles = get_cycle_features(features)                 # same function used in training
        cycles["pred_soh"] = self.model.predict(cycles[FEATURES])
        last = float(cycles["pred_soh"].iloc[-1])
        return {
            "soh": last * 100,
            "capacity_ah": last * 2.0,
            "status": classify(last),
            "cycles": cycles["cycle"].tolist(),
            "pred_curve": (cycles["pred_soh"] * 100).tolist(),
        }
    
# if __name__ == "__main__":
#     import pandas as pd
#     df = pd.read_csv("C:/SOH_Prediction_Data_Science_project/Dataset/B18_cycle_60.csv")          # any discharge CSV
#     result = PredictPipeline().Predict(features=df)
#     print("SOH:", round(result["soh"], 1), "%  |", result["status"])