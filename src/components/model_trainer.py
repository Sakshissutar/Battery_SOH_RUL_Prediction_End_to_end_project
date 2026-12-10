import os
import logging
import pandas as pd
from dataclasses import dataclass
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from src.utils import save_object
from src.components.data_transformation import FEATURES


@dataclass
class ModelTrainerConfig:
    model_path: str = os.path.join("artifacts", "model.pkl")


def make_models():
    fill = lambda: SimpleImputer(strategy="median")   # fills any missing feature value
    return {
        "ridge": make_pipeline(fill(), StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": make_pipeline(fill(), RandomForestRegressor(n_estimators=300, random_state=42)),
        "grad_boost": make_pipeline(fill(), GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                                                      learning_rate=0.05, random_state=42)),
    }


class ModelTrainer:
    def __init__(self):
        self.config = ModelTrainerConfig()

    def initiate_model_trainer(self, cycle_data_path):
        data = pd.read_csv(cycle_data_path)

        # Leave-one-battery-out: train on all other batteries, test on the one left out
        rows = []
        for held_out in data["battery_id"].unique():
            train = data[data["battery_id"] != held_out]
            test = data[data["battery_id"] == held_out]
            for name, model in make_models().items():
                model.fit(train[FEATURES], train["SOH"])
                pred = model.predict(test[FEATURES])
                rows.append({"battery": held_out, "model": name,
                             "MAE": mean_absolute_error(test["SOH"], pred),
                             "R2": r2_score(test["SOH"], pred)})

        results = pd.DataFrame(rows)
        print("\nMAE per held-out battery:")
        print(results.pivot(index="battery", columns="model", values="MAE").round(4))
        summary = results.groupby("model")[["MAE", "R2"]].mean().round(4)
        print("\nMean over held-out batteries:\n", summary)

        # Pick the best model, retrain it on ALL batteries, save it
        best = summary["MAE"].idxmin()
        final = make_models()[best].fit(data[FEATURES], data["SOH"])
        save_object(self.config.model_path, final)
        results.to_csv(os.path.join("artifacts", "lobo_results.csv"), index=False)
        logging.info(f"Saved {best}")
        return best
    
# if __name__ == "__main__":
#     logging.basicConfig(level=logging.INFO)
#     best = ModelTrainer().initiate_model_trainer(os.path.join("artifacts", "cycle_data.csv"))
#     print("Best model:", best)
#     print("Model file exists:", os.path.exists(os.path.join("artifacts", "model.pkl")))