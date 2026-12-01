# Business Requirements Document (BRD)
**Project Title:** AI-Powered Document Classification System  
**Program:** MPOnline AI/ML Internship Program  

---

## 1. Problem Statement & Business Objective
Manual verification and sorting of identity and academic documents (Aadhaar Cards, PAN Cards, and Marksheets) is slow, repetitive, and prone to human error. This project builds an automated, web-based AI classification system that accepts uploaded document images/PDFs, predicts the document category, and outputs a confidence score via a FastAPI backend and a React frontend.

## 2. Project Scope
### In-Scope
* **Document Classification:** Classify uploaded documents into three classes: `Aadhaar Card`, `PAN Card`, and `Marksheet`.
* **Confidence Scoring:** Return probability/confidence scores alongside predicted labels.
* **REST API Backend:** FastAPI service exposing `/upload`, `/predict`, `/health`, and `/model-info` endpoints with interactive Swagger UI (`/docs`) enabled.
* **Authentication & Persistence:** JWT-based user authentication and relational database storage (SQLite/PostgreSQL) for users, uploaded document metadata, and classification logs.
* **Frontend UI:** React application allowing users to log in, upload documents, view predictions/confidence scores, and browse upload history.

### Out-of-Scope
* Full OCR field extraction (e.g., parsing individual names, dates, or ID numbers).
* Production cloud deployment or multi-tenant enterprise scaling.
* Processing real personal sensitive documents (testing uses public/synthetic non-sensitive sample datasets only).

## 3. Functional Requirements
1. **User Authentication (FR-1):** Users can register and log in to receive a JWT access token required for protected endpoints.
2. **Document Upload (FR-2):** Authenticated users can upload image files (`.jpg`, `.jpeg`, `.png`) via `/upload`, storing file metadata in the database.
3. **Document Prediction (FR-3):** The `/predict` endpoint preprocesses the uploaded image, runs inference using the trained ML model, logs the result, and returns the predicted class and confidence score.
4. **System Health & Model Metadata (FR-4):** `/health` reports API/model readiness; `/model-info` returns model architecture, version, supported classes, and evaluation metrics.
5. **Interactive API Documentation (FR-5):** Swagger UI (`/docs`) is enabled for testing all endpoints.

## 4. Non-Functional Requirements
* **Performance:** Single-image inference response time under 2 seconds on standard CPU hardware.
* **Security:** Password hashing (bcrypt), JWT token validation, file-type/size validation on uploads, and environment-based secret management.
* **Maintainability:** Modular separation across `model/`, `backend/`, and `frontend/` directories with clean documentation.

## 5. AI/ML Approach & Model Selection Justification
* **Primary Approach (Transfer Learning):** Fine-tuned **MobileNetV2** (pre-trained on ImageNet) with a custom classification head for the 3 target classes. MobileNetV2 offers strong visual feature extraction for document layouts/logos while remaining lightweight enough for fast CPU training and low-latency FastAPI inference.
* **Baseline Alternatives for Comparison:**
  1. **Custom Lightweight CNN (trained from scratch):** Fast to run, but requires larger datasets to avoid overfitting on varied document backgrounds.
  2. **Classical ML Baseline (HOG/Color Histograms + Random Forest / SVM):** Interpretable and lightweight, but less robust to rotation, lighting, and scan quality variations compared to deep visual features.
* **Evaluation Metrics:** Accuracy, Precision, Recall, F1-Score, Confusion Matrix, and average inference latency (ms).

## 6. Database Schema & Entity-Relationship (ER) Diagram
```mermaid
erDiagram
    USERS ||--o{ DOCUMENTS : uploads
    DOCUMENTS ||--|| CLASSIFICATION_LOGS : generates

    USERS {
        int id PK
        string username
        string email
        string hashed_password
        datetime created_at
    }

    DOCUMENTS {
        int id PK
        int user_id FK
        string filename
        string file_path
        string content_type
        datetime uploaded_at
    }

    CLASSIFICATION_LOGS {
        int id PK
        int document_id FK
        string predicted_class
        float confidence_score
        string model_version
        datetime predicted_at
    }
    ```