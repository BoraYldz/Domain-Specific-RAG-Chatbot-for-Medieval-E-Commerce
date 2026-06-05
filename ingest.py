__import__('pysqlite3') if False else None  # removed chroma
import os
import json
import pickle
import numpy as np
import faiss
from pymongo import MongoClient
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

print("Connecting to MongoDB Atlas...")
client = MongoClient(os.getenv("MONGODB_URI"))
db = client[os.getenv("MONGODB_DB")]
products = list(db["products"].find({}))
client.close()
print(f"Loaded {len(products)} products from Atlas.")

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

texts = [p["text"] for p in products]
metadatas = [
    {
        "name": p["name"],
        "price": float(p["price"]),
        "discount": float(p.get("discount", 0)),
        "quantity": int(p["quantity"]),
        "category": p["category"],
        "warranty": p.get("warranty", ""),
        "distributor": p.get("distributor", ""),
        "tags": ", ".join(p.get("tags", [])),
        "text": p["text"],
    }
    for p in products
]

print("Generating embeddings...")
embeddings = model.encode(texts, show_progress_bar=True).astype("float32")

# Normalize for cosine similarity
faiss.normalize_L2(embeddings)

# Build FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)  # Inner product = cosine after normalization
index.add(embeddings)

# Save index and metadata
os.makedirs("faiss_db", exist_ok=True)
faiss.write_index(index, "faiss_db/index.faiss")
with open("faiss_db/metadata.pkl", "wb") as f:
    pickle.dump({"texts": texts, "metadatas": metadatas}, f)

print(f"Done! {len(products)} products embedded and stored in FAISS.")