import os
import sys
import pandas as pd
from src.exception import MyException
from src.logger import logging
from src.utils.main_utils import load_object
from src.cloud_storage.hf_storage import HuggingFaceStorage
from src.constants import HF_REPO_ID, HF_MODEL_FILENAME

class VehicleData:
    def __init__(
        self,
        Gender: str,
        Age: int,
        Driving_License: int,
        Region_Code: float,
        Previously_Insured: int,
        Vehicle_Age: str,
        Vehicle_Damage: str,
        Annual_Premium: float,
        Policy_Sales_Channel: float,
        Vintage: int,
    ):
        try:
            self.Gender = Gender
            self.Age = Age
            self.Driving_License = Driving_License
            self.Region_Code = Region_Code
            self.Previously_Insured = Previously_Insured
            self.Vehicle_Age = Vehicle_Age
            self.Vehicle_Damage = Vehicle_Damage
            self.Annual_Premium = Annual_Premium
            self.Policy_Sales_Channel = Policy_Sales_Channel
            self.Vintage = Vintage
        except Exception as e:
            raise MyException(e, sys)

    def get_vehicle_input_data_frame(self) -> pd.DataFrame:
        try:
            vehicle_input_dict = self.get_vehicle_data_as_dict()
            return pd.DataFrame(vehicle_input_dict)
        except Exception as e:
            raise MyException(e, sys)

    def get_vehicle_data_as_dict(self) -> dict:
        logging.info("Entered get_vehicle_data_as_dict method of VehicleData class")
        try:
            input_data = {
                "Gender": [self.Gender],
                "Age": [self.Age],
                "Driving_License": [self.Driving_License],
                "Region_Code": [self.Region_Code],
                "Previously_Insured": [self.Previously_Insured],
                "Vehicle_Age": [self.Vehicle_Age],
                "Vehicle_Damage": [self.Vehicle_Damage],
                "Annual_Premium": [self.Annual_Premium],
                "Policy_Sales_Channel": [self.Policy_Sales_Channel],
                "Vintage": [self.Vintage],
            }
            logging.info("Created vehicle input data dictionary.")
            return input_data
        except Exception as e:
            raise MyException(e, sys)

class VehicleDataClassifier:
    def __init__(
        self,
        hf_repo_id: str = HF_REPO_ID,
        hf_model_filename: str = HF_MODEL_FILENAME,
    ):
        try:
            self.hf_repo_id = hf_repo_id
            self.hf_model_filename = hf_model_filename
            self.hf_storage = HuggingFaceStorage(repo_id=self.hf_repo_id)
        except Exception as e:
            raise MyException(e, sys)

    def predict(self, dataframe: pd.DataFrame):
        try:
            logging.info("Entered predict method of VehicleDataClassifier class")
            local_model_dir = os.path.join("artifact", "prediction_model")
            local_model_path = self.hf_storage.download_model(
                filename=self.hf_model_filename,
                local_dir=local_model_dir,
            )
            model = load_object(file_path=local_model_path)
            result = model.predict(dataframe)
            return result
        except Exception as e:
            raise MyException(e, sys)
