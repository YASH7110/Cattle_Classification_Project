

# # src/api.py
# import uvicorn, os
# from fastapi import FastAPI, UploadFile, File
# from fastapi.middleware.cors import CORSMiddleware
# import shutil
# from pathlib import Path
# from src.predict import predict


# app = FastAPI()

# # Allow frontend
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # change to your frontend URL in production
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# UPLOAD_DIR = Path("uploads")
# UPLOAD_DIR.mkdir(exist_ok=True)

# @app.post("/predict/")
# async def predict_cattle(file: UploadFile = File(...)):
#     file_path = UPLOAD_DIR / file.filename
#     with open(file_path, "wb") as buffer:
#         shutil.copyfileobj(file.file, buffer)

#     results = predict(str(file_path))
#     return results

# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000)


# # src/api.py
# import uvicorn, shutil
# from fastapi import FastAPI, UploadFile, File
# from fastapi.middleware.cors import CORSMiddleware
# from pathlib import Path

# from src.predict import predict
# from src.database import SessionLocal, Breed   # ✅ import database session & model

# app = FastAPI()

# # Allow frontend
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # change to your frontend URL in production
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# UPLOAD_DIR = Path("uploads")
# UPLOAD_DIR.mkdir(exist_ok=True)

# @app.post("/predict/")
# async def predict_cattle(file: UploadFile = File(...)):
#     # Save uploaded image
#     file_path = UPLOAD_DIR / file.filename
#     with open(file_path, "wb") as buffer:
#         shutil.copyfileobj(file.file, buffer)

#     # Run prediction (this should return dict with predicted_class, confidence, gradcam, top3)
#     results = predict(str(file_path))

#     # ✅ Fetch breed info from DB
#     db = SessionLocal()
#     breed = db.query(Breed).filter(Breed.name == results["predicted_class"]).first()
#     db.close()

#     # Add DB info to results
#     results["breed_info"] = {
#         "origin": breed.origin if breed else "Unknown",
#         "features": breed.features if breed else "No data",
#         "milk": breed.milk if breed else "No data",
#     }

#     return results

# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000)


# # src/api.py
# import uvicorn, os, shutil
# from fastapi import FastAPI, UploadFile, File, Form
# from fastapi.middleware.cors import CORSMiddleware
# from pathlib import Path

# from src.predict import predict
# from src.database import add_feedback   # ✅ feedback DB helper import

# app = FastAPI()

# # Allow frontend
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # in prod, set specific frontend URL
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# UPLOAD_DIR = Path("uploads")
# UPLOAD_DIR.mkdir(exist_ok=True)

# # ---------------------------
# # Prediction Route
# # ---------------------------
# @app.post("/predict/")
# async def predict_cattle(file: UploadFile = File(...)):
#     file_path = UPLOAD_DIR / file.filename
#     with open(file_path, "wb") as buffer:
#         shutil.copyfileobj(file.file, buffer)

#     results = predict(str(file_path))
#     results["image_path"] = str(file_path)   # ✅ save path for feedback reference
#     return results

# # ---------------------------
# # Feedback Route
# # ---------------------------
# @app.post("/feedback/")
# async def feedback(
#     image_path: str = Form(...),
#     predicted_class: str = Form(...),
#     user_flagged_as: str = Form(...)
# ):
#     try:
#         add_feedback(image_path, predicted_class, user_flagged_as)
#         return {"status": "success", "msg": "✅ Feedback stored!"}
#     except Exception as e:
#         return {"status": "error", "msg": str(e)}

# # ---------------------------
# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000)


# # src/api.py
# import uvicorn, os, shutil, sqlite3
# from fastapi import FastAPI, UploadFile, File, HTTPException
# from fastapi.middleware.cors import CORSMiddleware
# from pathlib import Path
# from pydantic import BaseModel
# from datetime import datetime
# from src.predict import predict

# app = FastAPI()

# # Allow frontend
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # change to your frontend URL in production
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# UPLOAD_DIR = Path("uploads")
# UPLOAD_DIR.mkdir(exist_ok=True)

# # ---------- PREDICT ----------
# @app.post("/predict/")
# async def predict_cattle(file: UploadFile = File(...)):
#     file_path = UPLOAD_DIR / file.filename
#     with open(file_path, "wb") as buffer:
#         shutil.copyfileobj(file.file, buffer)

#     results = predict(str(file_path))
#     # also attach image path for feedback
#     results["image_path"] = str(file_path)
#     return results


# # ---------- FEEDBACK ----------
# FEEDBACK_DB = "feedback.db"

# def init_feedback_db():
#     conn = sqlite3.connect(FEEDBACK_DB)
#     c = conn.cursor()
#     c.execute("""
#         CREATE TABLE IF NOT EXISTS feedback (
#             id INTEGER PRIMARY KEY AUTOINCREMENT,
#             image_path TEXT,
#             predicted_class TEXT,
#             user_flagged_as TEXT,
#             timestamp TEXT
#         )
#     """)
#     conn.commit()
#     conn.close()

# init_feedback_db()

# class FeedbackItem(BaseModel):
#     image_path: str
#     predicted_class: str
#     user_flagged_as: str

# @app.post("/feedback/")
# async def save_feedback(item: FeedbackItem):
#     try:
#         conn = sqlite3.connect(FEEDBACK_DB)
#         c = conn.cursor()
#         c.execute(
#             "INSERT INTO feedback (image_path, predicted_class, user_flagged_as, timestamp) VALUES (?, ?, ?, ?)",
#             (item.image_path, item.predicted_class, item.user_flagged_as, datetime.now().isoformat())
#         )
#         conn.commit()
#         conn.close()
#         return {"status": "success", "msg": "Feedback stored"}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)


import uvicorn, shutil
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from src.predict import predict
from src.database import init_db, SessionLocal, Feedback

# Initialize DB
init_db()

app = FastAPI()

# Allow frontend (change origin in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.post("/predict/")
async def predict_cattle(file: UploadFile = File(...)):
    file_path = UPLOAD_DIR / file.filename
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    results = predict(str(file_path))
    results["image_path"] = str(file_path)  # add path for feedback reference
    return results

@app.post("/feedback/")
async def submit_feedback(payload: dict, db: Session = Depends(get_db)):
    fb = Feedback(
        image_path=payload["image_path"],
        predicted_class=payload["predicted_class"],
        user_flagged_as=payload["user_flagged_as"]
    )
    db.add(fb)
    db.commit()
    db.refresh(fb)
    return {"ok": True, "id": fb.id}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
