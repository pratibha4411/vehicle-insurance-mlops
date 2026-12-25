import os
from datetime import datetime

TIMESTAMP: str = datetime.now().strftime("%m_%d_%Y_%H_%M_%S")

PIPELINE_NAME: str = "vehicle_insurance"
ARTIFACT_DIR: str = "artifact"

FILE_NAME: str = "data.csv"
TRAIN_FILE_NAME: str = "train.csv"
TEST_FILE_NAME: str = "test.csv"
PREPROCSSING_OBJECT_FILE_NAME: str = "preprocessing.pkl"
MODEL_FILE_NAME: str = "model.pkl"
SCHEMA_FILE_PATH: str = os.path.join("config", "schema.yaml")

DATABASE_NAME: str = "VehicleInsuranceDB"
COLLECTION_NAME: str = "InsuranceData"
DATA_INGESTION_COLLECTION_NAME: str = "InsuranceData"
DATA_INGESTION_DIR_NAME: str = "data_ingestion"
DATA_INGESTION_FEATURE_STORE_DIR: str = "feature_store"
DATA_INGESTION_INGESTED_DIR: str = "ingested"
DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO: float = 0.25

DATA_VALIDATION_DIR_NAME: str = "data_validation"
DATA_VALIDATION_REPORT_FILE_NAME: str = "report.yaml"

DATA_TRANSFORMATION_DIR_NAME: str = "data_transformation"
DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR: str = "transformed"
DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR: str = "transformed_object"

MODEL_TRAINER_DIR_NAME: str = "model_trainer"
MODEL_TRAINER_TRAINED_MODEL_DIR: str = "trained_model"
MODEL_TRAINER_EXPECTED_SCORE: float = 0.6

MODEL_EVALUATION_CHANGED_THRESHOLD_SCORE: float = 0.02
MODEL_BUCKET_NAME: str = "vehicle-insurance-model-pratibha"
MODEL_PUSHER_S3_KEY: str = "model-registry"

"""
Model Evaluation & Hugging Face Pusher Constants
"""
MODEL_EVALUATION_CHANGED_THRESHOLD_SCORE: float = 0.02
HF_REPO_ID: str = "pratibha-mlops/vehicle-insurance-model"  # <-- Your exact HF repo
HF_MODEL_FILENAME: str = "model.pkl"
TARGET_COLUMN = "Response"
