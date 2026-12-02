from contextlib import asynccontextmanager
import io
from pathlib import Path

from database import PredictionLog, SessionLocal, init_db
from fastapi import FastAPI, File, HTTPException, UploadFile
import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
import tensorflow as tf
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "model" / "classifier.keras"
IMG_SIZE = (224, 224)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
CLASSES = ["Aadhaar Card", "PAN Card", "Marksheet"]
# Alphabetical order matching image_dataset_from_directory: ["aadhaar", "marksheet", "pan"]
MODEL_INDEX_TO_LABEL = {
    0: "Aadhaar Card",
    1: "Marksheet",
    2: "PAN Card",
}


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


class PredictionLogItem(BaseModel):
  id: int
  filename: str
  predicted_class: str
  confidence_score: float
  created_at: str


@asynccontextmanager
async def lifespan(app: FastAPI):
  if not MODEL_PATH.exists():
    raise RuntimeError(f"Trained model not found at {MODEL_PATH}")
  init_db()
  app.state.model = tf.keras.models.load_model(MODEL_PATH)
  yield


app = FastAPI(
    title="AI-Powered Document Classification API",
    description=(
        "Backend API for classifying Aadhaar Cards, PAN Cards, and Marksheets."
    ),
    version="0.3.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:3000",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _validate_extension(filename: str) -> str:
  ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
  if ext not in ALLOWED_EXTENSIONS:
    raise HTTPException(
        status_code=400,
        detail=(
            "Unsupported file type. Please upload a .jpg, .jpeg, or .png file."
        ),
    )
  return ext


def _preprocess_image(image_bytes: bytes) -> np.ndarray:
  try:
    with Image.open(io.BytesIO(image_bytes)) as img:
      resized_rgb = img.convert("RGB").resize(IMG_SIZE)
  except UnidentifiedImageError as exc:
    raise HTTPException(
        status_code=400,
        detail="Could not decode image file.",
    ) from exc

  arr = np.asarray(resized_rgb, dtype=np.float32)
  batch = np.expand_dims(arr, axis=0)
  return tf.keras.applications.mobilenet_v2.preprocess_input(batch)


def _save_prediction_log(
    filename: str, predicted_class: str, confidence_score: float
) -> None:
  db = SessionLocal()
  try:
    record = PredictionLog(
        filename=filename,
        predicted_class=predicted_class,
        confidence_score=confidence_score,
    )
    db.add(record)
    db.commit()
  finally:
    db.close()


@app.get("/health", response_model=HealthResponse)
def health_check():
  return HealthResponse(status="ok", service="document-classifier-api")


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info():
  return ModelInfoResponse(
      model_name="MobileNetV2",
      model_version="0.3.0",
      classes=CLASSES,
      status="loaded" if hasattr(app.state, "model") else "not_loaded",
  )


@app.get("/predictions", response_model=list[PredictionLogItem])
def list_predictions(limit: int = 20):
  db = SessionLocal()
  try:
    rows = (
        db.query(PredictionLog)
        .order_by(PredictionLog.id.desc())
        .limit(limit)
        .all()
    )
    return [
        PredictionLogItem(
            id=row.id,
            filename=row.filename,
            predicted_class=row.predicted_class,
            confidence_score=row.confidence_score,
            created_at=row.created_at.isoformat(),
        )
        for row in rows
    ]
  finally:
    db.close()


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
  filename = file.filename or ""
  _validate_extension(filename)

  content = await file.read()
  if len(content) == 0:
    raise HTTPException(status_code=400, detail="Uploaded file is empty.")

  return UploadResponse(
      filename=filename,
      content_type=file.content_type,
      message="File validated successfully.",
  )


@app.post("/predict", response_model=PredictionResponse)
async def predict_document(file: UploadFile = File(...)):
  filename = file.filename or ""
  _validate_extension(filename)

  content = await file.read()
  if len(content) == 0:
    raise HTTPException(status_code=400, detail="Uploaded file is empty.")

  input_batch = _preprocess_image(content)
  probs = app.state.model.predict(input_batch, verbose=0)[0]
  pred_idx = int(np.argmax(probs))
  label = MODEL_INDEX_TO_LABEL[pred_idx]
  confidence = round(float(probs[pred_idx]), 4)

  _save_prediction_log(filename, label, confidence)

  return PredictionResponse(
      filename=filename,
      predicted_class=label,
      confidence_score=confidence,
      note="Inference powered by MobileNetV2 (classifier.keras); logged to SQLite.",
  )