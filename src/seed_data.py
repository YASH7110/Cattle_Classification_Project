from src.database import SessionLocal, Breed, init_db
from src.breeds_data import breeds

init_db()
db = SessionLocal()

for b in breeds:
    if not db.query(Breed).filter_by(name=b["name"]).first():
        db.add(Breed(**b))

db.commit()
db.close()
print("✅ All 41 breeds inserted into database!")
