# # src/database.py
# import sqlite3
# from pathlib import Path

# DB_PATH = Path("feedback.db")

# def init_db():
#     conn = sqlite3.connect(DB_PATH)
#     cur = conn.cursor()
#     cur.execute("""
#     CREATE TABLE IF NOT EXISTS feedback (
#         id INTEGER PRIMARY KEY AUTOINCREMENT,
#         image_path TEXT,
#         predicted_class TEXT,
#         user_flagged_as TEXT,
#         timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
#     )
#     """)
#     conn.commit()
#     conn.close()

# def add_feedback(image_path, predicted_class, user_flagged_as):
#     conn = sqlite3.connect(DB_PATH)
#     cur = conn.cursor()
#     cur.execute("""
#     INSERT INTO feedback (image_path, predicted_class, user_flagged_as)
#     VALUES (?, ?, ?)
#     """, (image_path, predicted_class, user_flagged_as))
#     conn.commit()
#     conn.close()

# def get_all_feedback():
#     conn = sqlite3.connect(DB_PATH)
#     cur = conn.cursor()
#     cur.execute("SELECT * FROM feedback ORDER BY timestamp DESC")
#     rows = cur.fetchall()
#     conn.close()
#     return rows

# # Run once to create DB
# if __name__ == "__main__":
#     init_db()
#     print("✅ Database initialized!")


from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime

DATABASE_URL = "sqlite:///./cattle.db"  # SQLite file based database

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

# -------------------
# Feedback Table
# -------------------
class Feedback(Base):
    __tablename__ = "feedbacks"

    id = Column(Integer, primary_key=True, index=True)
    image_path = Column(String, nullable=False)            # Uploaded image path
    predicted_class = Column(String, nullable=False)       # What model predicted
    user_flagged_as = Column(String, nullable=False)       # User said actual breed
    timestamp = Column(DateTime, default=datetime.utcnow)  # Auto timestamp


def init_db():
    """Creates all tables"""
    Base.metadata.create_all(bind=engine)
