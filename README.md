# Vehicle Insurance Cross-Sell Prediction (End-to-End MLOps)

An automated machine learning and MLOps pipeline that predicts customer interest in vehicle insurance (`Response = 1` vs. `0`).

- **Live Web App:** [https://onrender.com](https://vehicle-insurance-mlops-uzp8.onrender.com)
- **Model Registry:** [pratibha-mlops/vehicle-insurance-model](https://huggingface.co/pratibha-mlops/vehicle-insurance-model/tree/main)

## System Architecture

1. **Data Layer:** Ingests 381,109 customer records from **MongoDB Atlas**.
2. **Training Pipeline:** Validates schema rules, transforms features, trains a **Random Forest** classifier, and benchmarks F1-score against production.
3. **Model Registry:** Uploads approved `model.pkl` artifacts to **Hugging Face Hub**.
4. **Inference & CI/CD:** Serves real-time predictions via **FastAPI** inside a **Docker** container deployed automatically on **Render**.


## Key Highlights

- **Cloud Data Pipeline:** Pulls customer records directly from MongoDB Atlas instead of static local files.
- **Automated Quality Checks:** Validates incoming splits against `config/schema.yaml` before training.
- **Skew-Free Inference:** Bundles the `ColumnTransformer` preprocessor and Random Forest model inside one serialized `model.pkl` file.
- **Champion vs. Challenger Gate:** Compares new models against the live Hugging Face model and promotes only if F1-score improves by at least `0.02`.
- **Automated CI/CD:** Rebuilds and deploys the Docker container on Render whenever changes reach `main`.

## Tech Stack

- **Core ML:** Python 3.11, Scikit-Learn, Pandas, NumPy, Dill
- **Cloud Storage:** MongoDB Atlas, Hugging Face Hub
- **Web & Deployment:** FastAPI, Uvicorn, Jinja2, Docker, Render



## Project Structure

- `config/schema.yaml` - Dataset schema and validation rules
- `src/cloud_storage/hf_storage.py` - Hugging Face Hub upload and download helper
- `src/components/` - Core pipeline stages (`data_ingestion.py`, `data_validation.py`, `data_transformation.py`, `model_trainer.py`, `model_evaluation.py`, `model_pusher.py`)
- `src/configuration/mongo_db_connection.py` - MongoDB Atlas database client
- `src/constants/` - Pipeline constants and repository settings
- `src/entity/` - Configuration and artifact dataclasses
- `src/exception/` & `src/logger/` - Custom exception handling and timestamped logging
- `src/pipeline/` - `training_pipeline.py` and `prediction_pipeline.py` orchestrators
- `templates/vehicledata.html` - Web prediction interface
- `app.py` - FastAPI server entrypoint
- `Dockerfile` & `requirements.txt` - Container and dependency definitions

## How to Run

### 1. Live Web Predictions
Open [https://onrender.com](https://onrender.com), fill in customer details, and click **Predict Insurance Interest**.

### 2. Run the Training Pipeline
```bash
export MONGODB_URL="<your_mongodb_connection_string>"
export HF_TOKEN="<your_huggingface_write_token>"

pip install -r requirements.txt
python src/pipeline/training_pipeline.py
```

### 3. Run Locally with Docker
```bash
docker build -t vehicle-insurance-mlops .
docker run -p 8080:8080 -e HF_TOKEN="<your_huggingface_token>" vehicle-insurance-mlops
```
