import os
import logging
import pandas as pd
from dataclasses import dataclass


@dataclass
class DataIngestionConfig:
    raw_data_path: str = os.path.join("artifacts", "raw.csv")


class DataIngestion:
    def __init__(self):
        self.config = DataIngestionConfig()

    def initiate_data_ingestion(self, data_dir="Dataset"):
        logging.info("Reading battery files")
        frames = []
        for f in sorted(os.listdir(data_dir)):
            if f.endswith("_discharge_soh.csv"):
                d = pd.read_csv(os.path.join(data_dir, f))
                d["battery_id"] = f.split("_")[0]          # NEW: remember which battery each row came from
                frames.append(d)

        raw = pd.concat(frames, ignore_index=True)
        os.makedirs("artifacts", exist_ok=True)
        raw.to_csv(self.config.raw_data_path, index=False)  # no random split here; the trainer splits by battery
        logging.info(f"Saved {len(raw)} rows from {len(frames)} batteries")
        return self.config.raw_data_path

# if __name__ == "__main__":
#     logging.basicConfig(level=logging.INFO)
#     raw_path = DataIngestion().initiate_data_ingestion("Dataset")

#     df = pd.read_csv(raw_path)
#     print("Saved to:", raw_path)
#     print("Shape:", df.shape)
#     print("Rows per battery:\n", df["battery_id"].value_counts().sort_index())
#     print("Missing values:", int(df.isna().sum().sum()))