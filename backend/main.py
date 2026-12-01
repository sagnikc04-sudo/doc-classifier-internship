from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

app = FastAPI(
    title="AI-Powered Document Classification API",
    description="Backend API for classifying Aadhaar Cards, PAN Cards, and Marksheets.",
    version="0.1.0",
)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
CLASSES = ["Aadhaar Card", "PAN Card", "Marksheet"]


class HealthResponse(BaseModel):
    status: str
    service: str


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    classes: list[str]
    status: str


class UploadResponse(BaseModel):
    filename: str
    content_type: str | None
    message: str


class PredictionResponse(BaseModel):
    filename: str
    predicted_class: str
    confidence_score: float
    note: str


@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(status="ok", service="document-classifier-api")


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info():
    return ModelInfoResponse(
        model_name="MobileNetV2 (planned)",
        model_version="0.1.0-placeholder",
        classes=CLASSES,
        status="placeholder_loaded",
    )


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    filename = file.filename or ""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a .jpg, .jpeg, or .png file.",
        )

    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    return UploadResponse(
        filename=filename,
        content_type=file.content_type,
        message="File validated successfully (DB storage will be wired next).",
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_document(file: UploadFile = File(...)):
    filename = file.filename or ""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a .jpg, .jpeg, or .png file.",
        )

    return PredictionResponse(
        filename=filename,
        predicted_class="Marksheet",
        confidence_score=0.50,
        note="Placeholder prediction active; replace with trained model inference.",
    )