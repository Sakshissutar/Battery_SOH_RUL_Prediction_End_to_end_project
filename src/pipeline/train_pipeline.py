import logging
logging.basicConfig(level=logging.INFO)

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

if __name__ == "__main__":
    raw_path = DataIngestion().initiate_data_ingestion("Dataset")
    cycle_path = DataTransformation().initiate_data_transformation(raw_path)
    best = ModelTrainer().initiate_model_trainer(cycle_path)
    print("\nBest model:", best)
