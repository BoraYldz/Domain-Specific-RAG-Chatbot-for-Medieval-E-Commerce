import os
from pymongo import MongoClient
from dotenv import load_dotenv
from collections import Counter

load_dotenv()
client = MongoClient(os.getenv("MONGODB_URI"))
db = client[os.getenv("MONGODB_DB")]
products = list(db["products"].find({}))

print(f"Total products: {len(products)}")
print(f"Categories: {Counter(p['category'] for p in products)}")
print(f"Out of stock: {sum(1 for p in products if p['quantity'] == 0)}")
print(f"Has 'aliases' field: {sum(1 for p in products if 'aliases' in p)}")
client.close()