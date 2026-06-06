import os
from dotenv import load_dotenv

load_dotenv()

# API Settings
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_WORKERS = int(os.getenv("API_WORKERS", "2"))

# Backend Service
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:5000")

# AI Model Settings
MODEL_PATH = os.getenv("MODEL_PATH", "./models")
DEVICE = os.getenv("DEVICE", "cpu")  # cpu or cuda

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
