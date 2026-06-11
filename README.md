# Intelligent Document Processing Pipeline

End-to-end system for automated document classification, entity extraction, validation, and anomaly detection by processing invoices, receipts, letters, forms, and memos from raw images to structured data.

## Pipeline Architecture

```
Document Image
     │
     ▼
[1. EasyOCR] ──────► Extracted Text + Bounding Boxes + Confidence
     │
     ▼
[2. Ensemble Classifier]
     ├── Text Features (29 hand-crafted + 200 TF-IDF) → Random Forest
     ├── Image (224×224) → ResNet-18 CNN
     └── Weighted Average (70/30) → Document Type (5 classes)
     │
     ▼
[3. Entity Extraction]
     ├── Generic Key-Value pair extraction (any document)
     ├── Keyword-proximity matching → Total Amount
     ├── First-line heuristic + NER → Vendor/Company
     ├── Keyword-proximity + regex → Date, Invoice #, Tax
     └── spaCy NER → Persons, Organizations, Locations
     │
     ▼
[4. Validation & Confidence Scoring]
     ├── Cross-field validation
     ├── Per-field confidence scores
     └── Flag for human review
     │
     ▼
[5. Anomaly Detection]
     ├── Isolation Forest
     └── Duplicate detection
     │
     ▼
Structured JSON Output + Streamlit Dashboard
```

## Results

| Component | Metric | Score |
|-----------|--------|-------|
| **Classification** (5 classes) | Ensemble F1 | **0.9628** |
| Text classifier (Random Forest) | F1 | 0.9515 |
| CNN classifier (ResNet-18) | F1 | 0.9355 |
| **Entity Extraction** (SROIE GT) | Overall accuracy | **57.4%** |
| Date extraction | Accuracy | 76.7% |
| Company extraction | Accuracy | 57.2% |
| Total extraction | Accuracy | 38.2% |
| **Extraction Improvement** | V1 → V2 | **+12.0 pp** |

**Dataset:** 3,473 documents (1,000 invoices, 973 receipts, 500 letters, 500 forms, 500 memos)

## Key Features

- **5-class document classification** with text + CNN ensemble achieving 96.3% F1
- **Universal key-value extraction** that works on any document type (medical, legal, financial, administrative)
- **Financial-specific extraction** with keyword-proximity matching for amounts, dates, vendors
- **Confidence scoring** with automatic flagging for human review (9% review rate on receipts)
- **Anomaly detection** using Isolation Forest + duplicate document detection
- **Interactive Streamlit dashboard** with multi-file upload, real-time processing, and analytics
- **MLflow experiment tracking** for all model training runs
- **FastAPI endpoint** for REST API integration

## Tech Stack

**ML/DL:** scikit-learn, XGBoost, LightGBM, PyTorch, ResNet-18, Isolation Forest, SHAP

**NLP/OCR:** EasyOCR (GPU-accelerated), spaCy, TF-IDF, regex-based entity extraction

**Deployment:** Streamlit, FastAPI, MLflow

**Data:** SROIE (receipts with ground truth), High-Quality Invoice Images, RVL-CDIP subset (letters/forms/memos)

## Project Structure

```
Document Processing/
├── notebooks/
│   ├── 01_data_exploration.ipynb      # Dataset analysis, labels creation
│   ├── 02_ocr_pipeline.ipynb          # EasyOCR batch processing
│   ├── 03_text_features.ipynb         # Hand-crafted + TF-IDF features
│   ├── 04_document_classification.ipynb # RF, XGBoost, LightGBM training
│   ├── 05_cnn_classification.ipynb    # ResNet-18 fine-tuning + ensemble
│   ├── 06_entity_extraction.ipynb     # Regex + NER extraction (V1)
│   ├── 07_validation.ipynb            # Confidence scoring + anomaly detection
│   ├── 08_pipeline.ipynb              # End-to-end pipeline + MLflow
│   ├── 09_extraction_improvement.ipynb # V2 extraction + evaluation
│   └── 10_generic_extraction.ipynb    # Universal key-value extractor
├── models/                            # Saved models (.joblib, .pth)
├── data/
│   ├── raw/                           # Original document images
│   └── processed/                     # OCR outputs, features, extractions
├── plots/                             # Generated visualizations
├── dashboard.py                       # Streamlit interactive dashboard
├── api.py                             # FastAPI REST endpoint
├── requirements.txt
└── README.md
```

## Setup

### Prerequisites
- Python 3.10+
- NVIDIA GPU with CUDA (recommended for OCR and CNN)

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/document-processing-pipeline.git
cd document-processing-pipeline
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Run the Dashboard

```bash
streamlit run dashboard.py
```

### Run the API

```bash
uvicorn api:app --reload --port 8000
```

## Extraction Examples

### Financial Document (Receipt)
```json
{
  "doc_type": "receipts",
  "confidence": 0.94,
  "extracted_fields": {
    "date": "14/03/2018",
    "total_amount": 22.60,
    "vendor": "Triple Six Point Enterprise 666",
    "invoice_number": "REC-0014888"
  }
}
```

### Non-Financial Document (Medical Form)
```json
{
  "doc_type": "forms",
  "confidence": 0.87,
  "key_value_pairs": [
    {"key": "Name", "value": "Sagar Chandan"},
    {"key": "Age/Sex", "value": "21 Yr / Male"},
    {"key": "Department", "value": "Medicine"},
    {"key": "Visit Date/Time", "value": "02-Jan-2026"},
    {"key": "Diagnosis", "value": "AGE with Dehydration (Food Poisoning)"},
    {"key": "Room No", "value": "7 B"}
  ]
}
```

## Methodology

### Classification
- **Feature engineering:** 29 hand-crafted structural features (number density, keyword counts, punctuation patterns, currency indicators) + 200 TF-IDF features
- **Ensemble:** Random Forest (text) + ResNet-18 (image) with 70/30 weighted probability averaging
- **Why ensemble beats either alone:** Text classifier fails on poor OCR; CNN fails on visually similar layouts. Ensemble achieves +1.13% over best single model.

### Entity Extraction
- **V1 → V2 improvement:** Moved from "pick the largest amount" to keyword-proximity matching (find numbers near "TOTAL"), yielding +12 pp overall accuracy improvement
- **Company extraction:** First-line heuristic (receipts print company name first) doubled accuracy from 27.6% to 57.2%
- **Generic extraction:** Key-value pattern matching (`Label: Value`) enables structured data extraction from any document type

### Validation
- Financial documents (invoices/receipts): 9-11% review rate
- Non-financial documents: 88-95% review rate (expected — fewer structured fields to validate)

## Limitations & Future Work

- Entity extraction accuracy on noisy receipts (57.4% overall) is limited primarily by OCR quality on thermal-printed Malaysian receipts — layout-aware extraction using bounding box coordinates would significantly improve this
- Classification is strong (96.3%) but trained on visually distinct datasets — real-world documents from the same organization would be harder
- Pipeline processes documents sequentially (~5s per document); batch parallelization would improve throughput

## Acknowledgments

- **SROIE Dataset:** ICDAR 2019 Robust Reading Challenge on Scanned Receipts
- **Invoice Dataset:** High-Quality Invoice Images for OCR (Kaggle)
- **RVL-CDIP:** Ryerson Vision Lab Complex Document Information Processing (subset)
