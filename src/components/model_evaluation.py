import os
import sys
import pandas as pd
from dataclasses import dataclass
from typing import Optional
from sklearn.metrics import f1_score

from src.entity.config_entity import ModelEvaluationConfig
from src.entity.artifact_entity import (
    ModelTrainerArtifact,
    DataIngestionArtifact,
    ModelEvaluationArtifact,
)
from src.exception import MyException
from src.logger import logging
from src.utils.main_utils import load_object, read_yaml_file
from src.cloud_storage.hf_storage import HuggingFaceStorage
from src.constants import TARGET_COLUMN, SCHEMA_FILE_PATH

@dataclass
class EvaluateModelResponse:
    trained_model_f1_score: float
    best_model_f1_score: Optional[float]
    is_model_accepted: bool
    difference: float

class ModelEvaluation:
    def __init__(
        self,
        model_eval_config: ModelEvaluationConfig,
        data_ingestion_artifact: DataIngestionArtifact,
        model_trainer_artifact: ModelTrainerArtifact,
    ):
        try:
            self.model_eval_config = model_eval_config
            self.data_ingestion_artifact = data_ingestion_artifact
            self.model_trainer_artifact = model_trainer_artifact
            self.hf_storage = HuggingFaceStorage(repo_id=self.model_eval_config.hf_repo_id)
            self._schema_config = read_yaml_file(file_path=SCHEMA_FILE_PATH)
        except Exception as e:
            raise MyException(e, sys)

    def get_best_model(self):
        try:
            filename = self.model_eval_config.hf_model_filename
            if self.hf_storage.check_model_exists(filename=filename):
                download_dir = os.path.join("artifact", "hf_downloaded_model")
                local_model_path = self.hf_storage.download_model(
                    filename=filename,
                    local_dir=download_dir,
                )
                return load_object(file_path=local_model_path)
            return None
        except Exception as e:
            raise MyException(e, sys)

    def _drop_id_column(self, df: pd.DataFrame) -> pd.DataFrame:
        drop_cols = self._schema_config["drop_columns"]
        for col in drop_cols:
            if col in df.columns:
                df = df.drop(columns=[col], axis=1)
        return df

    def evaluate_model(self) -> EvaluateModelResponse:
        try:
            test_df = pd.read_csv(self.data_ingestion_artifact.test_file_path)
            x = self._drop_id_column(test_df.drop(columns=[TARGET_COLUMN], axis=1))
            y = test_df[TARGET_COLUMN]

            trained_model = load_object(file_path=self.model_trainer_artifact.trained_model_file_path)
            logging.info("Loaded newly trained model for evaluation.")

            y_hat_trained_model = trained_model.predict(x)
            trained_model_f1_score = f1_score(y, y_hat_trained_model)
            logging.info(f"Trained model F1-score: {trained_model_f1_score}")

            best_model_f1_score = None
            best_model = self.get_best_model()

            if best_model is not None:
                logging.info("Evaluating existing production model from Hugging Face Hub.")
                y_hat_best_model = best_model.predict(x)
                best_model_f1_score = f1_score(y, y_hat_best_model)
                logging.info(
                    f"Existing HF Model F1: {best_model_f1_score} | New Trained Model F1: {trained_model_f1_score}"
                )

            tmp_best_model_score = 0 if best_model_f1_score is None else best_model_f1_score
            is_model_accepted = (
                trained_model_f1_score - tmp_best_model_score
            ) > self.model_eval_config.changed_threshold_score

            result = EvaluateModelResponse(
                trained_model_f1_score=trained_model_f1_score,
                best_model_f1_score=best_model_f1_score,
                is_model_accepted=is_model_accepted,
                difference=trained_model_f1_score - tmp_best_model_score,
            )
            logging.info(f"Model evaluation result: {result}")
            return result

        except Exception as e:
            raise MyException(e, sys)

    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:
        try:
            logging.info("Starting Model Evaluation component.")
            evaluate_model_response = self.evaluate_model()
            hf_model_path = f"{self.model_eval_config.hf_repo_id}/{self.model_eval_config.hf_model_filename}"

            model_evaluation_artifact = ModelEvaluationArtifact(
                is_model_accepted=evaluate_model_response.is_model_accepted,
                changed_accuracy=evaluate_model_response.difference,
                hf_model_path=hf_model_path,
                trained_model_path=self.model_trainer_artifact.trained_model_file_path,
            )
            logging.info(f"Model Evaluation Artifact created: {model_evaluation_artifact}")
            return model_evaluation_artifact
        except Exception as e:
            raise MyException(e, sys)
