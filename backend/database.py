from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import Column, DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "predictions.db"
DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class PredictionLog(Base):
  __tablename__ = "prediction_logs"

  id = Column(Integer, primary_key=True, index=True)
  filename = Column(String, nullable=False)
  predicted_class = Column(String, nullable=False)
  confidence_score = Column(Float, nullable=False)
  created_at = Column(
      DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
  )


def init_db() -> None:
  Base.metadata.create_all(bind=engine)