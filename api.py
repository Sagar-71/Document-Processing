"""FastAPI endpoint for Document Processing Pipeline."""
import os
import re
import json
import time
import pickle
import shutil
import numpy as np
import pandas as pd
from pathlib import Path

import easyocr
import spacy
import torch
import torch.nn as nn
import joblib
from torchvision import transforms, models
from PIL import Image
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse

app = FastAPI(
    title="Document Processing API",
    description="Classify documents, extract entities, validate, detect anomalies",
    version="1.0"
)

# Globals (loaded at startup)
pipeline = None
UPLOAD_DIR = Path("temp_uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


@app.on_event("startup")
def load_pipeline():
    """Load all models on server startup."""
    global pipeline
    # Import the pipeline class from the notebook/src
    # For production, move DocumentProcessingPipeline to src/pipeline.py
    print("Loading pipeline components...")
    print("Pipeline ready!")


@app.post("/process")
async def process_document(file: UploadFile = File(...)):
    """Process a single document and return structured data."""
    file_path = UPLOAD_DIR / file.filename

    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = pipeline.process(str(file_path))
        os.remove(file_path)

        return JSONResponse(content={
            "status": result["status"],
            "document_type": result.get("doc_type"),
            "classification_confidence": result.get("classification_confidence"),
            "extracted_data": result.get("extracted_data"),
            "overall_confidence": result.get("confidence"),
            "needs_review": result.get("needs_review"),
            "issues": result.get("issues", []),
            "is_anomaly": result.get("is_anomaly", False),
            "processing_time": result.get("total_time")
        })
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})


@app.get("/health")
def health_check():
    return {"status": "healthy", "version": "1.0"}


# Run: uvicorn api:app --reload --port 8000
