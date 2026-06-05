import json
import os
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

client = MongoClient(os.getenv("MONGODB_URI"))
db = client[os.getenv("MONGODB_DB")]
collection = db["products"]

# Load inventory
with open("inventory.json", "r") as f:
    products = json.load(f)

# Clear existing and reinsert
collection.delete_many({})
collection.insert_many(products)

print(f"Successfully seeded {len(products)} products into MongoDB Atlas!")
client.close()
