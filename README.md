🚗 Vehicle Insurance Cross-Sell Prediction — End-to-End MLOps Pipeline

An end-to-end, cloud-native Machine Learning & MLOps system that predicts whether existing health insurance policyholders will be interested in purchasing vehicle insurance (Response = 1 vs. 0).
🔗 Live Web Application: vehicle-insurance-mlops-uzp8.onrender.com
🤗 Model Registry: pratibha-mlops/vehicle-insurance-model

🏗️ System Architecture

This project follows a decoupled training and inference architecture built entirely with zero-cost cloud services:
┌───────────────────┐      ┌──────────────────────────────────────────────────┐
│   MongoDB Atlas   │─────▶│          Automated 5-Stage ML Pipeline           │
│ (381,109 Records) │      │  1. Data Ingestion   ──▶  2. Data Validation     │
└───────────────────┘      │  3. Transformation   ──▶  4. Model Trainer (RF)  │
                           │  5. Model Evaluation & Pusher                    │
                           └─────────────────────────┬────────────────────────┘
                                                     │ F1-Score Gatekeeping
                                                     ▼
┌───────────────────┐      ┌──────────────────────────────────────────────────┐
│   Live End User   │◀────▶│         FastAPI + Docker Web Service             │
│  (Web Dashboard)  │      │     Hosted on Render (Auto CI/CD from GitHub)    │
└───────────────────┘      └─────────────────────────▲────────────────────────┘
                                                     │ Fetches Approved model.pkl
                           ┌─────────────────────────┴────────────────────────┐
                           │             Hugging Face Model Hub               │
                           │     (Versioned Production Artifact Storage)      │
                           └──────────────────────────────────────────────────┘


✨ Key MLOps Highlights

• Cloud Data Source (MongoDB Atlas): Ingests 381,109 customer records directly from a cloud MongoDB cluster rather than relying on static local CSV files.
• Schema-Driven Data Validation: Validates incoming training and testing splits against config/schema.yaml for column counts, names, and types before processing.
• Unified Preprocessing & Inference (MyModel): Bundles the fitted ColumnTransformer (StandardScaler, MinMaxScaler, and OneHotEncoder) together with the trained RandomForestClassifier into a single serialized model.pkl artifact to prevent training-serving skew.
• Automated Model Evaluation Gatekeeper: Benchmarks every newly trained model against the existing production model.pkl on Hugging Face Hub using F1-score, promoting a new model only if it exceeds the improvement threshold (+0.02).
• Containerized CI/CD Deployment: Packaged with Docker (python:3.11-slim + pinned scikit-learn==1.6.1) and connected to Render for automatic builds and deployments on every push to main.

🛠️ Tech Stack


Layer	Technologies
Language & ML
	Python 3.11, Scikit-Learn, Pandas, NumPy, Dill
Database
	MongoDB Atlas (pymongo, certifi)
Model Registry
	Hugging Face Hub (huggingface_hub)
Backend & UI
	FastAPI, Uvicorn, Jinja2, HTML5/CSS3 (Glassmorphism UI)
Containerization & CI/CD
	Docker, GitHub, Render Cloud

🛠️ Tech StackExport to Sheets

📂 Project Structure

vehicle-insurance-mlops/
├── config/
│   └── schema.yaml                  # Dataset schema & column validation rules
├── src/
│   ├── cloud_storage/
│   │   └── hf_storage.py            # Hugging Face Hub upload/download helper
│   ├── components/
│   │   ├── data_ingestion.py        # MongoDB Atlas extraction & train/test split
│   │   ├── data_validation.py       # Schema checks & YAML validation reporting
│   │   ├── data_transformation.py   # ColumnTransformer preprocessing pipeline
│   │   ├── model_trainer.py         # Random Forest training & MyModel wrapper
│   │   ├── model_evaluation.py      # F1-score comparison against HF production model
│   │   └── model_pusher.py          # Automated upload of approved model to HF Hub
│   ├── configuration/
│   │   └── mongo_db_connection.py   # Secure MongoDB Atlas client
│   ├── constants/                   # Pipeline constants & HF repository config
│   ├── entity/
│   │   ├── config_entity.py         # Stage configuration dataclasses
│   │   └── artifact_entity.py       # Stage output artifact dataclasses
│   ├── exception/                   # Custom traceback exception handler
│   ├── logger/                      # Timestamped file & console logging
│   ├── pipeline/
│   │   ├── training_pipeline.py     # End-to-end 5-stage training orchestrator
│   │   └── prediction_pipeline.py   # Real-time inference pipeline
│   └── utils/
│       └── main_utils.py            # YAML & object serialization utilities
├── templates/
│   └── vehicledata.html             # Responsive prediction web interface
├── app.py                           # FastAPI application entrypoint
├── Dockerfile                       # Container definition for production deployment
├── requirements.txt                 # Pinned project dependencies
└── setup.py                         # Local package installation config


🚀 How to Run


1. Run Predictions (Web App)

Visit the live application at vehicle-insurance-mlops-uzp8.onrender.com, enter customer and vehicle attributes, and click Predict Insurance Interest.

2. Run the Training Pipeline

Set your environment variables and execute the 5-stage training orchestrator:
bash
export MONGODB_URL="<your_mongodb_atlas_connection_string>"
export HF_TOKEN="<your_huggingface_write_token>"

pip install -r requirements.txt
python src/pipeline/training_pipeline.py
Use code with caution.

3. Run Locally with Docker

bash
docker build -t vehicle-insurance-mlops .
docker run -p 8080:8080 -e HF_TOKEN="<your_huggingface_token>" vehicle-insurance-mlops
Use code with caution.