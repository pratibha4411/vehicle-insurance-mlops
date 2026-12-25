import sys
from src.cloud_storage.hf_storage import HuggingFaceStorage
from src.exception import MyException
from src.logger import logging
from src.entity.artifact_entity import ModelPusherArtifact, ModelEvaluationArtifact
from src.entity.config_entity import ModelPusherConfig


class ModelPusher:
    def __init__(
        self,
        model_evaluation_artifact: ModelEvaluationArtifact,
        model_pusher_config: ModelPusherConfig,
    ):
        try:
            self.model_evaluation_artifact = model_evaluation_artifact
            self.model_pusher_config = model_pusher_config
            self.hf_storage = HuggingFaceStorage(repo_id=self.model_pusher_config.hf_repo_id)
        except Exception as e:
            raise MyException(e, sys)

    def initiate_model_pusher(self) -> ModelPusherArtifact:
        """
        Uploads the trained model to Hugging Face Hub if accepted during evaluation.
        """
        logging.info("Entered initiate_model_pusher method of ModelPusher class")
        try:
            if not self.model_evaluation_artifact.is_model_accepted:
                logging.info("Newly trained model was not accepted. Skipping upload to Hugging Face Hub.")
                return ModelPusherArtifact(
                    hf_repo_id=self.model_pusher_config.hf_repo_id,
                    hf_model_filename=self.model_pusher_config.hf_model_filename,
                )

            logging.info("Uploading accepted model to Hugging Face Hub...")
            self.hf_storage.upload_model(
                local_file_path=self.model_evaluation_artifact.trained_model_path,
                filename=self.model_pusher_config.hf_model_filename,
            )

            model_pusher_artifact = ModelPusherArtifact(
                hf_repo_id=self.model_pusher_config.hf_repo_id,
                hf_model_filename=self.model_pusher_config.hf_model_filename,
            )
            logging.info(f"Model Pusher Artifact created: {model_pusher_artifact}")
            return model_pusher_artifact
        except Exception as e:
            raise MyException(e, sys)
