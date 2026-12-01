import os
import sys
from src.exception import CustomException
from src.logger import logger
import pandas as pd
from sklearn.model_selection import train_test_split
from dataclasses import dataclass
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

@dataclass
class DataIngestionConfig:
    raw_data_path: str = os.path.join('artifact', 'data.csv')
    train_data_path: str = os.path.join('artifact', 'train.csv')
    test_data_path: str = os.path.join('artifact', 'test.csv')

class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        logger.info("Entered the data ingestion method or component")
        try:
            df = pd.read_csv('notebook\data\stud.csv') # type: ignore
            logger.info("Read the dataset as dataframe")

            os.makedirs(os.path.dirname(self.ingestion_config.train_data_path), exist_ok=True)

            df.to_csv(self.ingestion_config.raw_data_path, index = False, header = True)

            logger.info("Train Test Split initiated")
            train_set, test_set = train_test_split(df, test_size = 0.2, random_state=42)

            train_set.to_csv(self.ingestion_config.train_data_path, index = False, header = True) # type: ignore
            test_set.to_csv(self.ingestion_config.test_data_path, index = False, header = True) # type: ignore

            logger.info("Ingestion of data is completed")

            return(
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path,
            )
        except Exception as e:
            raise CustomException(e, sys)

if __name__ == "__main__":
    ob = DataIngestion()
    train_data_path, test_data_path = ob.initiate_data_ingestion()

    data_trans_ob = DataTransformation()
    train_arr, test_arr, _ = data_trans_ob.initiate_data_transformation(train_data_path, test_data_path)
    
    model_trainer_ob = ModelTrainer()
    print(model_trainer_ob.initiate_model_trainer(train_arr, test_arr))