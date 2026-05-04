"""
Intelligent Document Processing Dashboard
Production-grade Streamlit app with multi-page navigation.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import re
import json
import pickle
import time
from pathlib import Path
from PIL import Image
from datetime import datetime

import easyocr
import spacy
import torch
import torch.nn as nn
import joblib
from torchvision import transforms, models

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="DocProcessor | IDP Pipeline",
    page_icon="\U0001f4c4",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #0e1117;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    
    /* Card styling */
    .metric-card {
        background: linear-gradient(135deg, #161b22 0%, #1c2333 100%);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 12px;
    }
    
    .metric-card h3 {
        color: #8b949e;
        font-size: 0.85rem;
        font-weight: 500;
        margin-bottom: 4px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .metric-card .value {
        color: #e6edf3;
        font-size: 2rem;
        font-weight: 700;
        line-height: 1.2;
    }
    
    .metric-card .delta {
        font-size: 0.85rem;
        margin-top: 4px;
    }
    
    .delta-positive { color: #3fb950; }
    .delta-negative { color: #f85149; }
    .delta-neutral { color: #8b949e; }
    
    /* Status badges */
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .badge-success { background: #0d3321; color: #3fb950; border: 1px solid #238636; }
    .badge-warning { background: #3d2e00; color: #d29922; border: 1px solid #9e6a03; }
    .badge-danger { background: #3d1418; color: #f85149; border: 1px solid #da3633; }
    .badge-info { background: #0c2d6b; color: #58a6ff; border: 1px solid #1f6feb; }
    
    /* Pipeline stage indicators */
    .pipeline-stage {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 8px 16px;
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        margin-right: 8px;
        font-size: 0.85rem;
    }
    
    .pipeline-stage.active {
        border-color: #58a6ff;
        background: #0c2d6b;
    }
    
    .pipeline-stage.done {
        border-color: #238636;
        background: #0d3321;
    }
    
    /* Section headers */
    .section-header {
        color: #e6edf3;
        font-size: 1.3rem;
        font-weight: 600;
        margin-top: 24px;
        margin-bottom: 16px;
        padding-bottom: 8px;
        border-bottom: 2px solid #30363d;
    }
    
    /* Extracted field cards */
    .field-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 8px;
    }
    
    .field-label {
        color: #8b949e;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .field-value {
        color: #e6edf3;
        font-size: 1.1rem;
        font-weight: 600;
        margin-top: 2px;
    }
    
    /* Hide default Streamlit elements for cleaner look */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# MODEL LOADING (cached)
# ============================================================
@st.cache_resource
def load_pipeline_components():
    """Load all ML models once and cache them."""
    MODELS_DIR = Path("models")
    PROCESSED_DIR = Path("data/processed")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ocr_reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
    nlp = spacy.load("en_core_web_sm")
    text_classifier = joblib.load(MODELS_DIR / "best_text_classifier.joblib")
    label_encoder = joblib.load(MODELS_DIR / "label_encoder.joblib")

    with open(PROCESSED_DIR / "features" / "tfidf_vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)
    with open(PROCESSED_DIR / "features" / "feature_columns.pkl", "rb") as f:
        col_info = pickle.load(f)
    with open(MODELS_DIR / "ensemble_config.pkl", "rb") as f:
        ens_config = pickle.load(f)

    class DocCNN(nn.Module):
        def __init__(self, nc):
            super().__init__()
            self.backbone = models.resnet18(weights=None)
            nf = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(
                nn.Dropout(0.3), nn.Linear(nf, 128),
                nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, nc))
        def forward(self, x):
            return self.backbone(x)

    nc = len(ens_config["class_names"])
    cnn = DocCNN(nc).to(device)
    cnn.load_state_dict(torch.load(
        MODELS_DIR / "best_cnn_classifier.pth",
        map_location=device, weights_only=True))
    cnn.eval()

    cnn_transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    return {
        "ocr": ocr_reader, "nlp": nlp, "text_clf": text_classifier,
        "label_enc": label_encoder, "tfidf": tfidf, "col_info": col_info,
        "cnn": cnn, "cnn_transform": cnn_transform, "ens_config": ens_config,
        "device": device
    }


# ============================================================
# PROCESSING FUNCTIONS
# ============================================================
def extract_handcrafted(text, handcrafted_cols):
    if not text:
        return {col: 0 for col in handcrafted_cols}
    f = {}
    words = text.split()
    text_lower = text.lower()
    f["text_length"] = len(text)
    f["word_count"] = len(words)
    f["avg_word_length"] = np.mean([len(w) for w in words]) if words else 0
    numbers = re.findall(r"\d+\.?\d*", text)
    f["number_count"] = len(numbers)
    f["number_ratio"] = len(numbers) / max(len(words), 1)
    nv = [float(n) for n in numbers if len(n) < 15] if numbers else [0]
    f["max_number"] = max(nv) if nv else 0
    f["mean_number"] = np.mean(nv) if nv else 0
    f["median_number"] = np.median(nv) if nv else 0
    f["has_dollar"] = int(bool(re.search(r"[$]", text)))
    f["has_rupee"] = int(bool(re.search(r"[\u20b9]|Rs\.?|INR", text, re.I)))
    f["has_rm"] = int(bool(re.search(r"\bRM\b|\bMYR\b", text, re.I)))
    f["currency_count"] = len(re.findall(r"[$\u20b9\u20ac\u00a3]|Rs\.?|INR|USD|RM|MYR", text, re.I))
    dp = [r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}",
          r"\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)",
          r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"]
    f["date_count"] = sum(len(re.findall(p, text, re.I)) for p in dp)
    ikw = ["invoice","bill to","ship to","purchase order","po number","payment terms",
           "due date","subtotal","tax","total due","invoice number","invoice date",
           "billing","net amount","remit to","terms","description","unit price","qty"]
    rkw = ["receipt","cash","change","paid","thank you","store","transaction",
           "card ending","visa","mastercard","cashier","counter","gst","tax invoice",
           "simplified","salesperson","item","amount","total","qty"]
    skw = ["statement","account","balance","deposit","withdrawal","opening balance",
           "closing balance","credit","debit","interest","transaction history","account number"]
    f["invoice_keyword_count"] = sum(1 for k in ikw if k in text_lower)
    f["receipt_keyword_count"] = sum(1 for k in rkw if k in text_lower)
    f["statement_keyword_count"] = sum(1 for k in skw if k in text_lower)
    f["uppercase_ratio"] = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    f["digit_ratio"] = sum(1 for c in text if c.isdigit()) / max(len(text), 1)
    f["special_char_ratio"] = sum(1 for c in text if not c.isalnum() and not c.isspace()) / max(len(text), 1)
    f["has_table_structure"] = int(bool(re.search(r"(\d+\s+\d+\s+\d+)", text)))
    f["colon_count"] = text.count(":")
    f["hash_count"] = text.count("#")
    f["dot_count"] = text.count(".")
    f["comma_count"] = text.count(",")
    f["has_email"] = int(bool(re.search(r"\S+@\S+\.\S+", text)))
    f["has_phone"] = int(bool(re.search(r"(\+\d{1,3})?[\s-]?\(?\d{2,4}\)?[\s-]?\d{3,4}[\s-]?\d{3,4}", text)))
    f["has_url"] = int(bool(re.search(r"www\.|http|\.com|\.in|\.org", text, re.I)))
    f["line_item_count"] = len(re.findall(r"[A-Za-z]+\s+\d+\s+\d+\.\d{2}", text))
    f["percentage_count"] = len(re.findall(r"\d+\.?\d*\s*%", text))
    return f


def extract_key_value_pairs(text):
    """Extract Key: Value patterns from any document."""
    if not text:
        return []
    pairs = []
    seen = set()

    # Pattern: "Key: Value" or "Key : Value"
    for m in re.finditer(r'([A-Za-z][A-Za-z\s./]{1,35})\s*:\s*(.+?)(?:\s{3,}|$)', text):
        key = m.group(1).strip().rstrip('.')
        value = m.group(2).strip().rstrip(',;.')
        key_norm = key.lower().strip()
        if (2 <= len(key) <= 40 and 1 <= len(value) <= 200
                and any(c.isalpha() for c in key)
                and not key.replace('.', '').replace(' ', '').isdigit()
                and key_norm not in seen
                and key_norm not in {'www', 'http', 'tel', 'fax'}):
            seen.add(key_norm)
            pairs.append({'key': key, 'value': value})

    # Specific patterns for medical/admin docs
    specific = [
        r'((?:CR|Episode|Token|Room|OPD)\s*(?:No\.?|Code|Number)?)\s*[:\s]+\s*(\S+(?:\s+\S+){0,3})',
        r'((?:Visit|Admission)\s*Date/?Time)\s*[:\s]+\s*(.+?)(?=\s{2,}|$)',
        r'((?:Blood|BP|Pulse|Temp|Height|Weight|BMI|SpO2)[A-Za-z\s]*)\s*[:\s]+\s*(\S+(?:\s+\S+){0,3})',
        r'(Diagnosis)\s*[:\s]+\s*(.{5,100}?)(?=\s*c/o|$)',
    ]
    for pat in specific:
        for m in re.finditer(pat, text, re.I):
            key = m.group(1).strip()
            value = m.group(2).strip().rstrip(',;.')
            key_norm = key.lower().strip()
            if key_norm not in seen and len(value) > 0:
                seen.add(key_norm)
                pairs.append({'key': key, 'value': value})

    return pairs


def extract_named_entities(text, nlp_model):
    """Extract named entities using spaCy."""
    if not text:
        return {}
    doc = nlp_model(text[:2000])
    entities = {'persons': [], 'organizations': [], 'dates': [], 'locations': [], 'money': []}
    label_map = {'PERSON': 'persons', 'ORG': 'organizations', 'DATE': 'dates',
                 'GPE': 'locations', 'LOC': 'locations', 'MONEY': 'money'}
    seen = set()
    for ent in doc.ents:
        cat = label_map.get(ent.label_)
        if cat:
            t = ent.text.strip()
            if len(t) > 1 and t not in seen:
                seen.add(t)
                entities[cat].append(t)
    return entities


def process_document(image_path, components):
    """Full pipeline: OCR -> Classification -> Extraction."""
    t0 = time.time()
    result = {"status": "success", "timings": {}}

    # --- OCR ---
    t_ocr = time.time()
    ocr_raw = components["ocr"].readtext(str(image_path))
    ocr_text = " ".join([t for _, t, _ in ocr_raw])
    confs = [c for _, _, c in ocr_raw]
    result["ocr_text"] = ocr_text
    result["ocr_confidence"] = float(np.mean(confs)) if confs else 0
    result["ocr_regions"] = len(ocr_raw)
    result["ocr_details"] = [{"text": t, "confidence": float(c),
                               "bbox": [[float(p[0]), float(p[1])] for p in b]}
                              for b, t, c in ocr_raw]
    result["timings"]["ocr"] = time.time() - t_ocr

    # --- Classification ---
    t_cls = time.time()
    cleaned = re.sub(r"\s+", " ", ocr_text).strip()
    hc = extract_handcrafted(cleaned, components["col_info"]["handcrafted_cols"])
    hc_vals = [hc[c] for c in components["col_info"]["handcrafted_cols"]]
    tfidf_vals = components["tfidf"].transform([cleaned]).toarray()[0]
    features = np.concatenate([hc_vals, tfidf_vals]).reshape(1, -1)

    text_probs_raw = components["text_clf"].predict_proba(features)[0]
    text_classes = components["label_enc"].classes_
    class_names = components["ens_config"]["class_names"]

    text_probs = np.zeros(len(class_names))
    for i, cls in enumerate(text_classes):
        if cls in class_names:
            text_probs[class_names.index(cls)] = text_probs_raw[i]

    img = Image.open(image_path).convert("RGB")
    img_tensor = components["cnn_transform"](img).unsqueeze(0).to(components["device"])
    with torch.no_grad():
        cnn_probs = torch.softmax(components["cnn"](img_tensor), dim=1).cpu().numpy()[0]

    tw = components["ens_config"]["text_weight"]
    cw = components["ens_config"]["cnn_weight"]
    ens_probs = tw * text_probs + cw * cnn_probs
    pred_idx = np.argmax(ens_probs)

    result["doc_type"] = class_names[pred_idx]
    result["class_confidence"] = float(ens_probs[pred_idx])
    result["all_probs"] = {cn: float(p) for cn, p in zip(class_names, ens_probs)}
    result["text_probs"] = {cn: float(p) for cn, p in zip(class_names, text_probs)}
    result["cnn_probs"] = {cn: float(p) for cn, p in zip(class_names, cnn_probs)}
    result["timings"]["classification"] = time.time() - t_cls

    # --- Extraction (V2 improved) ---
    t_ext = time.time()
    text_lower = ocr_text.lower()

    # Total
    total_kw = ["grand total", "total amount", "total due", "total (rm)",
                "total(rm)", "total rm", "total", "amount", "balance"]
    likely_total = None
    total_source = None
    for kw in total_kw:
        pos = text_lower.find(kw)
        if pos != -1:
            region = ocr_text[pos + len(kw):pos + len(kw) + 60]
            m = re.search(r"[:\s=]*\s*(?:[$\u20b9\u20ac\u00a3]|RM|MYR)?\s*(\d{1,3}(?:[,.]\d{3})*(?:\.\d{1,2}))", region)
            if not m:
                m = re.search(r"[:\s=]*\s*(?:[$\u20b9\u20ac\u00a3]|RM|MYR)?\s*(\d+\.\d{2})", region)
            if m:
                try:
                    likely_total = float(m.group(1).replace(",", ""))
                    total_source = kw
                    break
                except ValueError:
                    pass

    # Date
    date_kw = ["date:", "date :", "invoice date", "receipt date", "date of issue"]
    date_patterns = [
        r"(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})",
        r"(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4})",
        r"((?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4})",
    ]
    likely_date = None
    date_source = "first_found"

    # Try keyword-proximity first
    for kw in date_kw:
        kw_pos = text_lower.find(kw)
        if kw_pos != -1:
            region = ocr_text[kw_pos:kw_pos + 60]
            for dp in date_patterns:
                m = re.search(dp, region, re.I)
                if m:
                    likely_date = m.group(1)
                    date_source = f"near '{kw}'"
                    break
            if likely_date:
                break

    # Fallback: first date in text
    if not likely_date:
        for dp in date_patterns:
            m = re.search(dp, ocr_text, re.I)
            if m:
                likely_date = m.group(1)
                break

    # Vendor (first-line heuristic + NER)
    likely_vendor = None
    vendor_source = None
    words_list = ocr_text.split()
    if len(words_list) >= 2:
        first_chunk = " ".join(words_list[:8])
        first_chunk = re.sub(r"^[\d\s.,:;#()\-]+", "", first_chunk).strip()
        company_match = re.match(
            r"([A-Za-z][A-Za-z\s.&,'-]{2,60}?)(?:\s*(?:\(|\d{3,}|No\.|Tel|Fax|GST|BR|REG))",
            first_chunk, re.I)
        if company_match:
            name = company_match.group(1).strip().rstrip(".,;:")
            if len(name) > 3:
                likely_vendor = name
                vendor_source = "first_line"

    # Keyword-based vendor
    if not likely_vendor:
        seller_match = re.search(
            r"(?:seller|vendor|from|company|merchant)[\s:]\s*([A-Za-z][A-Za-z\s.&,'-]{3,60})",
            ocr_text[:500], re.I)
        if seller_match:
            name = seller_match.group(1).strip().rstrip(".,;:")
            name = re.split(r"\s+(?:Client|Bill To|Ship|Address|Tax Id|IBAN)", name)[0].strip()
            if len(name) > 3:
                likely_vendor = name
                vendor_source = "keyword"

    # NER fallback
    if not likely_vendor:
        doc = components["nlp"](ocr_text[:800])
        vendors = [e.text.strip() for e in doc.ents if e.label_ == "ORG" and len(e.text.strip()) > 2]
        if vendors:
            likely_vendor = vendors[0]
            vendor_source = "NER"

    # Invoice number
    invoice_number = None
    inv_patterns = [
        r"(?:invoice|inv|receipt|bill|doc)\s*(?:#|no\.?|number|num)\s*[:\s]*([A-Za-z0-9][A-Za-z0-9\-/]{2,})",
        r"(?:ref|reference|transaction|trn)\s*[:\s]*([A-Za-z0-9][A-Za-z0-9\-/]{2,})",
    ]
    for pattern in inv_patterns:
        match = re.search(pattern, ocr_text, re.I)
        if match:
            val = match.group(1).strip()
            if any(c.isdigit() for c in val) and 3 <= len(val) <= 30:
                invoice_number = val
                break

    # Tax info
    tax_info = []
    tax_patterns = [
        (r"(?:GST|VAT)\s*(?:#|no\.?|id)?[:\s]*([A-Z0-9]{5,})", "tax_number"),
        (r"(?:tax\s*id|tin)[:\s]*([A-Z0-9\-]{5,})", "tax_id"),
        (r"(?:CGST|SGST|IGST|GST|VAT|tax)\s*(?:@?\s*\d+\.?\d*%?)?\s*[:\s]*(?:[$\u20b9\u20ac\u00a3]|RM)?\s*(\d+\.\d{2})", "tax_amount"),
    ]
    for pattern, field_type in tax_patterns:
        for match in re.finditer(pattern, ocr_text, re.I):
            tax_info.append({"type": field_type, "value": match.group(1).strip()})

    # All amounts for analysis
    all_amounts = []
    for match in re.finditer(r"(?:[$\u20b9\u20ac\u00a3]|RM)\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?)", ocr_text, re.I):
        try:
            all_amounts.append(float(match.group(1).replace(",", "")))
        except ValueError:
            pass

    result["extracted"] = {
        "date": likely_date,
        "date_source": date_source,
        "total_amount": likely_total,
        "total_source": total_source,
        "vendor": likely_vendor,
        "vendor_source": vendor_source,
        "invoice_number": invoice_number,
        "tax_info": tax_info,
        "all_amounts": all_amounts,
    }

    # Generic extraction (works on ANY document type)
    result["key_value_pairs"] = extract_key_value_pairs(ocr_text)
    result["named_entities"] = extract_named_entities(ocr_text, components["nlp"])

    # Document structure
    sections = re.findall(r'\b([A-Z][A-Za-z\s]{2,25}):\s', ocr_text)
    numbered_items = re.findall(r'(?:^|\s)(\d+\.\s+[A-Z].{5,80})', ocr_text)
    result["structure"] = {
        "sections": list(dict.fromkeys(sections))[:15],
        "numbered_items": numbered_items[:10],
        "word_count": len(ocr_text.split()),
    }

    # Validation
    issues = []
    is_financial = result["doc_type"] in ("invoices", "receipts")
    if result["ocr_confidence"] < 0.5:
        issues.append(f"Low OCR confidence ({result['ocr_confidence']:.0%})")
    if is_financial and not likely_date:
        issues.append("No date found on financial document")
    if is_financial and not likely_total:
        issues.append("No amount found on financial document")
    if likely_total and likely_total > 10_000_000:
        issues.append(f"Suspiciously large amount: {likely_total:,.2f}")

    conf_scores = [result["ocr_confidence"]]
    if likely_date:
        conf_scores.append(0.85)
    if likely_total and 0 < likely_total < 10_000_000:
        conf_scores.append(0.85)
    if likely_vendor:
        conf_scores.append(0.7)

    result["validation"] = {
        "overall_confidence": float(np.mean(conf_scores)),
        "needs_review": len(issues) > 2 or np.mean(conf_scores) < 0.5,
        "issues": issues,
    }

    result["timings"]["extraction"] = time.time() - t_ext
    result["total_time"] = time.time() - t0
    return result


# ============================================================
# LOAD COMPONENTS
# ============================================================
with st.spinner("Loading pipeline models (first time takes ~30s)..."):
    components = load_pipeline_components()


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
with st.sidebar:
    st.markdown("### \U0001f4c4 DocProcessor")
    st.caption("Intelligent Document Processing")
    st.divider()

    page = st.radio(
        "Navigate",
        ["\U0001f3e0 Overview", "\U0001f50d Process Document",
         "\U0001f4ca Batch Analytics", "\U0001f916 Model Performance"],
        label_visibility="collapsed"
    )

    st.divider()
    st.caption(f"Device: `{components['device']}`")
    st.caption(f"Classes: `{len(components['ens_config']['class_names'])}`")
    st.caption(f"Ensemble: Text {components['ens_config']['text_weight']:.0%} / CNN {components['ens_config']['cnn_weight']:.0%}")


# ============================================================
# PAGE: OVERVIEW
# ============================================================
if page == "\U0001f3e0 Overview":
    st.title("\U0001f4c4 Document Processing Pipeline")
    st.markdown("End-to-end system: OCR \u2192 Classification \u2192 Extraction \u2192 Validation \u2192 Anomaly Detection")

    val_path = Path("data/processed/extractions/validated_results.csv")
    if val_path.exists():
        val_df = pd.read_csv(val_path)

        # Key metrics
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Documents Processed", f"{len(val_df):,}")
        c2.metric("Avg Confidence", f"{val_df['overall_confidence'].mean():.1%}")
        c3.metric("Review Rate", f"{val_df['needs_review'].mean():.0%}")
        c4.metric("Anomalies Found", f"{int(val_df['is_anomaly'].sum())}")

        st.divider()

        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("Document Distribution")
            type_counts = val_df['doc_type'].value_counts()
            fig = px.pie(
                values=type_counts.values, names=type_counts.index,
                color_discrete_sequence=px.colors.qualitative.Set2,
                hole=0.4
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e6edf3", height=350, margin=dict(t=20, b=20, l=20, r=20)
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_right:
            st.subheader("Confidence by Document Type")
            type_stats = val_df.groupby("doc_type").agg(
                avg_confidence=("overall_confidence", "mean"),
                count=("filename", "count")
            ).reset_index()

            fig = px.bar(
                type_stats, x="doc_type", y="avg_confidence",
                color="avg_confidence",
                color_continuous_scale=["#f85149", "#d29922", "#3fb950"],
                text=type_stats["avg_confidence"].apply(lambda x: f"{x:.1%}"),
                range_color=[0, 1]
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e6edf3", height=350, margin=dict(t=20, b=20),
                xaxis_title="", yaxis_title="Avg Confidence",
                showlegend=False, coloraxis_showscale=False
            )
            fig.update_traces(textposition="outside")
            st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # Confidence distribution
        st.subheader("Confidence Score Distribution")
        fig = px.histogram(
            val_df, x="overall_confidence", color="doc_type",
            nbins=40, barmode="overlay", opacity=0.7,
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e6edf3", height=300, margin=dict(t=20, b=20),
            xaxis_title="Overall Confidence", yaxis_title="Count"
        )
        st.plotly_chart(fig, use_container_width=True)

        # Anomalies table
        st.subheader("\U0001f6a8 Flagged Anomalies")
        anomalies = val_df[val_df["is_anomaly"]].sort_values("anomaly_score").head(15)
        if len(anomalies) > 0:
            display_cols = ["filename", "doc_type", "overall_confidence", "likely_total", "anomaly_score"]
            available = [c for c in display_cols if c in anomalies.columns]
            st.dataframe(anomalies[available], use_container_width=True, height=300)
        else:
            st.success("No anomalies detected.")
    else:
        st.info("No processed data found. Run the pipeline notebooks first, then come back here.")


# ============================================================
# PAGE: PROCESS DOCUMENT
# ============================================================
elif page == "\U0001f50d Process Document":
    st.title("\U0001f50d Process Document")
    st.markdown("Upload a document image to run the full pipeline.")

    uploaded_files = st.file_uploader(
        "Choose document image(s)",
        type=["png", "jpg", "jpeg", "tiff"],
        accept_multiple_files=True
    )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            st.divider()
            st.subheader(f"\U0001f4c3 {uploaded_file.name}")

            col_img, col_results = st.columns([1, 1.2])

            with col_img:
                image = Image.open(uploaded_file)
                st.image(image, use_container_width=True)

            with col_results:
                # Save temp and process
                temp_path = f"temp_{uploaded_file.name}"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getvalue())

                with st.spinner("Running pipeline..."):
                    result = process_document(temp_path, components)

                os.remove(temp_path)

                # Pipeline stages timing
                timings = result.get("timings", {})
                stage_cols = st.columns(3)
                stage_cols[0].metric("OCR", f"{timings.get('ocr', 0):.1f}s")
                stage_cols[1].metric("Classification", f"{timings.get('classification', 0):.1f}s")
                stage_cols[2].metric("Extraction", f"{timings.get('extraction', 0):.1f}s")

                st.divider()

                # Classification result
                doc_type = result["doc_type"]
                conf = result["class_confidence"]

                if conf > 0.8:
                    badge = "badge-success"
                elif conf > 0.5:
                    badge = "badge-warning"
                else:
                    badge = "badge-danger"

                st.markdown(f"""
                **Document Type:** <span class="{badge} badge">{doc_type.upper()}</span>
                &nbsp;&nbsp; **Confidence:** {conf:.1%}
                """, unsafe_allow_html=True)

                # Class probability comparison (text vs CNN vs ensemble)
                prob_data = []
                for cls in components["ens_config"]["class_names"]:
                    prob_data.append({"Class": cls, "Text": result["text_probs"].get(cls, 0),
                                      "CNN": result["cnn_probs"].get(cls, 0),
                                      "Ensemble": result["all_probs"].get(cls, 0)})
                prob_df = pd.DataFrame(prob_data)

                fig = go.Figure()
                fig.add_trace(go.Bar(name="Text", x=prob_df["Class"], y=prob_df["Text"],
                                     marker_color="#58a6ff", opacity=0.7))
                fig.add_trace(go.Bar(name="CNN", x=prob_df["Class"], y=prob_df["CNN"],
                                     marker_color="#f0883e", opacity=0.7))
                fig.add_trace(go.Bar(name="Ensemble", x=prob_df["Class"], y=prob_df["Ensemble"],
                                     marker_color="#3fb950", opacity=0.9))
                fig.update_layout(
                    barmode="group", height=250, margin=dict(t=30, b=20, l=20, r=20),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#e6edf3", legend=dict(orientation="h", y=1.15),
                    yaxis_title="Probability"
                )
                st.plotly_chart(fig, use_container_width=True)

                st.divider()

                # Extracted fields
                st.markdown("**Extracted Fields**")
                ext = result["extracted"]

                fc1, fc2 = st.columns(2)
                with fc1:
                    st.markdown(f"""
                    <div class="field-card">
                        <div class="field-label">\U0001f4c5 Date</div>
                        <div class="field-value">{ext['date'] or 'Not found'}</div>
                    </div>
                    """, unsafe_allow_html=True)

                    st.markdown(f"""
                    <div class="field-card">
                        <div class="field-label">\U0001f3e2 Vendor</div>
                        <div class="field-value">{ext['vendor'] or 'Not found'}</div>
                    </div>
                    """, unsafe_allow_html=True)

                with fc2:
                    total_display = f"{ext['total_amount']:,.2f}" if ext['total_amount'] else "Not found"
                    st.markdown(f"""
                    <div class="field-card">
                        <div class="field-label">\U0001f4b0 Total Amount</div>
                        <div class="field-value">{total_display}</div>
                    </div>
                    """, unsafe_allow_html=True)

                    st.markdown(f"""
                    <div class="field-card">
                        <div class="field-label">\U0001f522 Invoice #</div>
                        <div class="field-value">{ext['invoice_number'] or 'Not found'}</div>
                    </div>
                    """, unsafe_allow_html=True)

                # Tax info
                if ext["tax_info"]:
                    st.markdown("**Tax Information**")
                    for tax in ext["tax_info"][:5]:
                        st.caption(f"`{tax['type']}`: {tax['value']}")

                # ===== GENERIC KEY-VALUE PAIRS =====
                kv_pairs = result.get("key_value_pairs", [])
                if kv_pairs:
                    st.divider()
                    st.markdown(f"**All Extracted Fields** ({len(kv_pairs)} found)")
                    kv_display = pd.DataFrame(kv_pairs)
                    kv_display.columns = ["Field", "Value"]
                    st.dataframe(kv_display, use_container_width=True, hide_index=True, height=min(35 * len(kv_pairs) + 38, 400))

                # ===== NAMED ENTITIES =====
                ner = result.get("named_entities", {})
                non_empty_ner = {k: v for k, v in ner.items() if v}
                if non_empty_ner:
                    st.divider()
                    st.markdown("**Named Entities (NER)**")
                    ner_cols = st.columns(min(len(non_empty_ner), 3))
                    for i, (category, entities) in enumerate(non_empty_ner.items()):
                        col_idx = i % min(len(non_empty_ner), 3)
                        icon = {"persons": "\U0001f464", "organizations": "\U0001f3e2",
                                "dates": "\U0001f4c5", "locations": "\U0001f4cd",
                                "money": "\U0001f4b0"}.get(category, "\U0001f50d")
                        with ner_cols[col_idx]:
                            st.markdown(f"**{icon} {category.title()}**")
                            for ent in entities[:8]:
                                st.caption(f"  {ent}")

                # ===== DOCUMENT STRUCTURE =====
                structure = result.get("structure", {})
                if structure.get("numbered_items"):
                    with st.expander(f"Numbered Items ({len(structure['numbered_items'])})"):
                        for item in structure["numbered_items"]:
                            st.caption(item[:80])

                # Validation
                validation = result["validation"]
                st.divider()

                if validation["needs_review"]:
                    st.warning(f"\u26a0\ufe0f Needs Review | Confidence: {validation['overall_confidence']:.0%}")
                    for issue in validation["issues"]:
                        st.caption(f"\u2022 {issue}")
                else:
                    st.success(f"\u2705 Validated | Confidence: {validation['overall_confidence']:.0%}")

                # OCR details expandable
                with st.expander(f"View OCR Text ({result['ocr_regions']} regions, {result['ocr_confidence']:.0%} confidence)"):
                    st.text(result["ocr_text"][:2000])

                # All amounts found
                if ext["all_amounts"]:
                    with st.expander(f"All Amounts Detected ({len(ext['all_amounts'])})"):
                        st.write(sorted(ext["all_amounts"], reverse=True)[:20])

                st.caption(f"Total processing time: {result['total_time']:.1f}s")

                # JSON export
                with st.expander("Export as JSON"):
                    export = {
                        "filename": uploaded_file.name,
                        "doc_type": result["doc_type"],
                        "confidence": result["class_confidence"],
                        "extracted_fields": {k: v for k, v in ext.items() if k != "all_amounts"},
                        "key_value_pairs": result.get("key_value_pairs", []),
                        "named_entities": result.get("named_entities", {}),
                        "validation": validation,
                        "ocr_confidence": result["ocr_confidence"],
                    }
                    st.code(json.dumps(export, indent=2, default=str), language="json")
                    st.download_button(
                        "Download JSON",
                        json.dumps(export, indent=2, default=str),
                        f"{uploaded_file.name.rsplit('.', 1)[0]}_extracted.json",
                        "application/json"
                    )


# ============================================================
# PAGE: BATCH ANALYTICS
# ============================================================
elif page == "\U0001f4ca Batch Analytics":
    st.title("\U0001f4ca Batch Analytics")

    val_path = Path("data/processed/extractions/validated_results.csv")
    ext_path = Path("data/processed/extractions/extraction_results.csv")
    ocr_path = Path("data/processed/ocr_outputs/ocr_results.csv")

    if not val_path.exists():
        st.info("No batch data available. Run the pipeline notebooks first.")
    else:
        val_df = pd.read_csv(val_path)
        ext_df = pd.read_csv(ext_path) if ext_path.exists() else None
        ocr_df = pd.read_csv(ocr_path) if ocr_path.exists() else None

        # Filters
        st.sidebar.divider()
        st.sidebar.subheader("Filters")
        selected_types = st.sidebar.multiselect(
            "Document Types",
            val_df["doc_type"].unique().tolist(),
            default=val_df["doc_type"].unique().tolist()
        )
        conf_range = st.sidebar.slider("Confidence Range", 0.0, 1.0, (0.0, 1.0), 0.05)
        show_anomalies_only = st.sidebar.checkbox("Show anomalies only")

        # Apply filters
        filtered = val_df[
            (val_df["doc_type"].isin(selected_types)) &
            (val_df["overall_confidence"] >= conf_range[0]) &
            (val_df["overall_confidence"] <= conf_range[1])
        ]
        if show_anomalies_only:
            filtered = filtered[filtered["is_anomaly"]]

        st.caption(f"Showing {len(filtered)} of {len(val_df)} documents")

        # Summary metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Documents", len(filtered))
        m2.metric("Avg Confidence", f"{filtered['overall_confidence'].mean():.1%}")
        m3.metric("Needs Review", f"{filtered['needs_review'].sum()}")
        m4.metric("Anomalies", f"{filtered['is_anomaly'].sum()}")

        tab1, tab2, tab3, tab4 = st.tabs(["Distribution", "Extraction Coverage", "OCR Quality", "Raw Data"])

        with tab1:
            col1, col2 = st.columns(2)
            with col1:
                # Confidence by type (violin plot)
                fig = px.violin(
                    filtered, x="doc_type", y="overall_confidence",
                    color="doc_type", box=True, points="outliers",
                    color_discrete_sequence=px.colors.qualitative.Set2
                )
                fig.update_layout(
                    title="Confidence Distribution by Type",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#e6edf3", height=400, showlegend=False,
                    xaxis_title="", yaxis_title="Confidence"
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                # Review rate by type
                review_data = filtered.groupby("doc_type").agg(
                    review_rate=("needs_review", "mean"),
                    count=("filename", "count")
                ).reset_index()
                review_data["review_rate"] = review_data["review_rate"] * 100

                fig = px.bar(
                    review_data, x="doc_type", y="review_rate",
                    color="review_rate",
                    color_continuous_scale=["#3fb950", "#d29922", "#f85149"],
                    text=review_data["review_rate"].apply(lambda x: f"{x:.0f}%"),
                    range_color=[0, 100]
                )
                fig.update_layout(
                    title="Review Rate by Document Type",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#e6edf3", height=400, showlegend=False,
                    coloraxis_showscale=False,
                    xaxis_title="", yaxis_title="% Needing Review"
                )
                fig.update_traces(textposition="outside")
                st.plotly_chart(fig, use_container_width=True)

        with tab2:
            if ext_df is not None:
                # Coverage heatmap
                coverage_data = []
                for dt in ext_df["doc_type"].unique():
                    sub = ext_df[ext_df["doc_type"] == dt]
                    coverage_data.append({
                        "Type": dt,
                        "Date": sub["likely_date"].notna().mean() * 100,
                        "Amount": sub["likely_total"].notna().mean() * 100,
                        "Vendor": sub["likely_vendor"].notna().mean() * 100,
                        "Invoice #": sub["has_invoice_number"].mean() * 100,
                    })
                cov_df = pd.DataFrame(coverage_data).set_index("Type")

                fig = px.imshow(
                    cov_df.values, x=cov_df.columns.tolist(), y=cov_df.index.tolist(),
                    color_continuous_scale=["#3d1418", "#9e6a03", "#238636"],
                    text_auto=".0f", aspect="auto",
                    labels=dict(color="Coverage %")
                )
                fig.update_layout(
                    title="Entity Extraction Coverage (%)",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#e6edf3", height=350, margin=dict(t=40, b=20)
                )
                st.plotly_chart(fig, use_container_width=True)

                # Amount distributions
                financial = ext_df[ext_df["doc_type"].isin(["invoices", "receipts"])]
                financial = financial[financial["likely_total"].notna() & (financial["likely_total"] > 0)]
                if len(financial) > 0:
                    fig = px.histogram(
                        financial, x="likely_total", color="doc_type",
                        nbins=50, barmode="overlay", opacity=0.7,
                        log_y=True,
                        color_discrete_sequence=["#58a6ff", "#f0883e"]
                    )
                    fig.update_layout(
                        title="Extracted Amount Distribution (Financial Documents)",
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#e6edf3", height=350,
                        xaxis_title="Amount", yaxis_title="Count (log)"
                    )
                    st.plotly_chart(fig, use_container_width=True)

        with tab3:
            if ocr_df is not None:
                col1, col2 = st.columns(2)
                with col1:
                    fig = px.box(
                        ocr_df, x="doc_type", y="avg_confidence",
                        color="doc_type",
                        color_discrete_sequence=px.colors.qualitative.Set2
                    )
                    fig.update_layout(
                        title="OCR Confidence by Document Type",
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#e6edf3", height=400, showlegend=False,
                        xaxis_title="", yaxis_title="OCR Confidence"
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with col2:
                    fig = px.scatter(
                        ocr_df, x="text_length", y="avg_confidence",
                        color="doc_type", opacity=0.4, size_max=8,
                        color_discrete_sequence=px.colors.qualitative.Set2
                    )
                    fig.update_layout(
                        title="Text Length vs OCR Confidence",
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#e6edf3", height=400,
                        xaxis_title="Extracted Text Length", yaxis_title="OCR Confidence"
                    )
                    st.plotly_chart(fig, use_container_width=True)

        with tab4:
            st.dataframe(filtered, use_container_width=True, height=500)
            csv = filtered.to_csv(index=False).encode("utf-8")
            st.download_button("Download CSV", csv, "filtered_results.csv", "text/csv")


# ============================================================
# PAGE: MODEL PERFORMANCE
# ============================================================
elif page == "\U0001f916 Model Performance":
    st.title("\U0001f916 Model Performance")

    ens = components["ens_config"]

    # Key metrics
    c1, c2, c3 = st.columns(3)
    c1.metric("Text Model F1", f"{ens['text_f1']:.4f}")
    c2.metric("CNN Model F1", f"{ens['cnn_f1']:.4f}")
    c3.metric("Ensemble F1", f"{ens['ensemble_f1']:.4f}", delta=f"+{(ens['ensemble_f1'] - max(ens['text_f1'], ens['cnn_f1']))*100:.2f}%")

    st.divider()

    # Model comparison bar chart
    model_data = pd.DataFrame({
        "Model": ["Text (Random Forest)", "CNN (ResNet-18)", "Ensemble"],
        "F1 Score": [ens["text_f1"], ens["cnn_f1"], ens["ensemble_f1"]]
    })

    fig = px.bar(
        model_data, x="Model", y="F1 Score",
        color="F1 Score",
        color_continuous_scale=["#f85149", "#d29922", "#3fb950"],
        text=model_data["F1 Score"].apply(lambda x: f"{x:.4f}"),
        range_color=[0.9, 1.0]
    )
    fig.update_layout(
        title="Classification Model Comparison",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e6edf3", height=350, showlegend=False,
        coloraxis_showscale=False, yaxis_range=[0.85, 1.0]
    )
    fig.update_traces(textposition="outside")
    st.plotly_chart(fig, use_container_width=True)

    # Extraction improvement
    comp_path = Path("data/processed/extractions/extraction_comparison.json")
    if comp_path.exists():
        with open(comp_path, "r") as f:
            comp = json.load(f)

        st.divider()
        st.subheader("Entity Extraction Improvement (V1 vs V2)")

        fields = ["company", "date", "total", "overall"]
        v1_vals = [comp["v1"][f] for f in fields]
        v2_vals = [comp["v2"][f] for f in fields]

        fig = go.Figure()
        fig.add_trace(go.Bar(name="V1 (Baseline)", x=fields, y=v1_vals,
                              marker_color="#f85149", opacity=0.7,
                              text=[f"{v:.1f}%" for v in v1_vals], textposition="outside"))
        fig.add_trace(go.Bar(name="V2 (Improved)", x=fields, y=v2_vals,
                              marker_color="#3fb950", opacity=0.9,
                              text=[f"{v:.1f}%" for v in v2_vals], textposition="outside"))
        fig.update_layout(
            barmode="group", height=400,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e6edf3", yaxis_title="Accuracy (%)",
            yaxis_range=[0, 100], legend=dict(orientation="h", y=1.12)
        )
        st.plotly_chart(fig, use_container_width=True)

        # Improvement deltas
        imp_cols = st.columns(4)
        for i, field in enumerate(fields):
            delta = comp["improvements"][field]
            imp_cols[i].metric(
                field.capitalize(),
                f"{comp['v2'][field]:.1f}%",
                delta=f"{delta:+.1f}%"
            )

    # Architecture diagram
    st.divider()
    st.subheader("Pipeline Architecture")
    st.markdown("""
    ```
    Document Image
         |
         v
    [1. EasyOCR] -----> Extracted Text + Bounding Boxes + Confidence
         |
         v
    [2. Ensemble Classifier]
         |--- Text Features (29 hand-crafted + 200 TF-IDF) --> Random Forest
         |--- Image (224x224) --> ResNet-18 CNN
         |--- Weighted Average (70/30) --> Document Type
         |
         v
    [3. Entity Extraction V2]
         |--- Keyword-proximity matching --> Total Amount
         |--- First-line heuristic + NER --> Vendor/Company
         |--- Keyword-proximity + regex --> Date
         |--- Pattern matching --> Invoice #, Tax Info
         |
         v
    [4. Validation & Confidence Scoring]
         |--- Cross-field checks
         |--- Confidence scoring per field
         |--- Flag for human review
         |
         v
    [5. Anomaly Detection]
         |--- Isolation Forest
         |--- Duplicate detection
         |
         v
    Structured JSON Output
    ```
    """)

    st.caption(f"Ensemble weights: Text {ens['text_weight']:.0%} / CNN {ens['cnn_weight']:.0%}")
    st.caption(f"Classes: {', '.join(ens['class_names'])}")
