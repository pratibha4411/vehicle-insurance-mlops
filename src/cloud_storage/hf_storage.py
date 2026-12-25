import os
import sys
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError
from src.exception import MyException
from src.logger import logging


class HuggingFaceStorage:
    def __init__(self, repo_id: str, token: str = None):
        """
        Initializes connection to Hugging Face Hub.
        Reads HF_TOKEN from environment variables if not passed directly.
        """
        try:
            self.repo_id = repo_id
            self.token = token or os.getenv("HF_TOKEN")
            if not self.token:
                raise Exception("HF_TOKEN environment variable is not set.")
            self.api = HfApi(token=self.token)
        except Exception as e:
            raise MyException(e, sys)

    def check_model_exists(self, filename: str) -> bool:
        """
        Checks if a model file (e.g., model.pkl) already exists in the HF repo.
        """
        try:
            files = self.api.list_repo_files(repo_id=self.repo_id, repo_type="model")
            return filename in files
        except (RepositoryNotFoundError, EntryNotFoundError):
            return False
        except Exception as e:
            raise MyException(e, sys)

    def upload_model(self, local_file_path: str, filename: str) -> None:
        """
        Uploads local model.pkl to the Hugging Face model repository.
        """
        try:
            logging.info(f"Uploading {local_file_path} to Hugging Face repo: {self.repo_id}/{filename}")
            self.api.upload_file(
                path_or_fileobj=local_file_path,
                path_in_repo=filename,
                repo_id=self.repo_id,
                repo_type="model",
            )
            logging.info("Model successfully uploaded to Hugging Face Hub.")
        except Exception as e:
            raise MyException(e, sys)

    def download_model(self, filename: str, local_dir: str) -> str:
        """
        Downloads model.pkl from Hugging Face Hub to a local directory and returns the file path.
        """
        try:
            logging.info(f"Downloading {filename} from Hugging Face repo: {self.repo_id}")
            os.makedirs(local_dir, exist_ok=True)
            downloaded_path = hf_hub_download(
                repo_id=self.repo_id,
                filename=filename,
                repo_type="model",
                local_dir=local_dir,
                token=self.token,
            )
            logging.info(f"Model downloaded to: {downloaded_path}")
            return downloaded_path
        except Exception as e:
            raise MyException(e, sys)
