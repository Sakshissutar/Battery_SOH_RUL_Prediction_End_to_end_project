import os
import logging
import numpy as np
import pandas as pd
from dataclasses import dataclass

RAW_COLS = ["terminal_voltage", "terminal_current", "temperature", "time"]
FEATURES = ["ir_proxy", "t_4p0_to_3p7", "t_3p7_to_3p5", "v_at_600s", "v_at_1200s",
            "temp_mean", "temp_rise", "i_mean"]

# B33 / B34 have wrong SOH labels in their first cycles, so start after them
FIRST_VALID_CYCLE = {"B33": 8, "B34": 2}


def _first_time_below(t, v, level):
    idx = np.where(v < level)[0]
    return t[idx[0]] if len(idx) else np.nan


def _cycle_features(g):
    """Turn the many rows of ONE discharge cycle into a single row of features."""
    g = g.sort_values("time")
    t, v = g["time"].values, g["terminal_voltage"].values
    i, temp = g["terminal_current"].values, g["temperature"].values

    load = np.where(np.abs(i) > 0.5)[0]                      # first row where load is applied
    k = load[0] if len(load) else 0
    t40, t37, t35 = (_first_time_below(t, v, x) for x in (4.0, 3.7, 3.5))

    return pd.Series({
        "ir_proxy": (v[0] - v[k]) / abs(i[k]) if len(load) else np.nan,   # internal resistance
        "t_4p0_to_3p7": t37 - t40,
        "t_3p7_to_3p5": t35 - t37,
        "v_at_600s": np.interp(600, t, v),
        "v_at_1200s": np.interp(1200, t, v),
        "temp_mean": temp.mean(),
        "temp_rise": temp.max() - temp[0],
        "i_mean": i.mean(),
    })


def get_cycle_features(df):
    """Rows -> one row per cycle. Used by BOTH training and prediction."""
    missing = [c for c in RAW_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if "cycle" not in df.columns:                             # single-cycle upload
        df = df.assign(cycle=1)

    out = df.groupby("cycle")[RAW_COLS].apply(_cycle_features).reset_index()
    if "SOH" in df.columns:                                   # keep the label when we have it (training)
        out = out.merge(df.groupby("cycle")["SOH"].first().reset_index(), on="cycle")
    return out


def drop_bad_labels(df, battery_id):
    """Remove cycles where SOH is a measurement failure (SOH = 0, sudden dips)."""
    soh = df.groupby("cycle")["SOH"].first()
    median = soh.rolling(9, center=True, min_periods=3).median()
    bad = soh[((soh - median).abs() > 0.08) | (soh < 0.5)].index
    if len(bad):
        logging.info(f"{battery_id}: dropped bad-label cycles {list(bad)}")
    return df[~df["cycle"].isin(bad)]


@dataclass
class DataTransformationConfig:
    cycle_data_path: str = os.path.join("artifacts", "cycle_data.csv")


class DataTransformation:
    def __init__(self):
        self.config = DataTransformationConfig()

    def initiate_data_transformation(self, raw_path):
        raw = pd.read_csv(raw_path)
        tables = []
        for battery, df in raw.groupby("battery_id"):
            df = df[df["cycle"] >= FIRST_VALID_CYCLE.get(battery, 1)]
            df = drop_bad_labels(df, battery)
            table = get_cycle_features(df)
            table["battery_id"] = battery
            tables.append(table)

        data = pd.concat(tables, ignore_index=True)
        data.to_csv(self.config.cycle_data_path, index=False)
        logging.info(f"Cycle table: {data.shape}")
        return self.config.cycle_data_path

# if __name__ == "__main__":
#     logging.basicConfig(level=logging.INFO)
#     cycle_path = DataTransformation().initiate_data_transformation(os.path.join("artifacts", "raw.csv"))

#     data = pd.read_csv(cycle_path)
#     print("Shape:", data.shape)
#     print("Cycles per battery:\n", data["battery_id"].value_counts().sort_index())
#     print("Missing feature values:\n", data[FEATURES].isna().sum())
#     print(data[FEATURES + ["SOH"]].corr()["SOH"].round(2))