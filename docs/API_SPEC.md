# API Specification Summary
**Project:** AI-Powered Document Classification System  
**Backend Framework:** FastAPI (Interactive Swagger UI available at `/docs`)

## Endpoints Overview
| Method | Endpoint | Auth Required | Purpose | Expected Output |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/health` | No | Verify backend service and model readiness | Status (`ok`) and model loaded state |
| `GET` | `/model-info` | No | Inspect active model metadata and evaluation summary | Model name, version, classes, metrics |
| `POST` | `/auth/register` | No | Register a new user account | Created user profile / confirmation |
| `POST` | `/auth/login` | No | Authenticate user credentials | JWT access token |
| `POST` | `/upload` | Yes (JWT) | Upload a document file and record metadata | Document ID, filename, status |
| `POST` | `/predict` | Yes (JWT) | Classify a document and log the result | Predicted class + confidence score |