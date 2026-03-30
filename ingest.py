import json
import os
import sys
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import psycopg2
from pgvector.psycopg2 import register_vector

load_dotenv()

DATABASE_URL = os.environ.get("DATABASE_URL")
if not DATABASE_URL:
    print("Error: DATABASE_URL not set in .env")
    sys.exit(1)

DATA_FILE = "phones.json"
if not os.path.exists(DATA_FILE):
    print(f"Error: {DATA_FILE} not found.")
    sys.exit(1)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

def embed(text: str) -> list[float]:
    return embedding_model.encode(text).tolist()

conn = psycopg2.connect(DATABASE_URL)
register_vector(conn)
cur = conn.cursor()

cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
cur.execute("""
    CREATE TABLE IF NOT EXISTS phones (
        id TEXT PRIMARY KEY,
        name TEXT,
        brand TEXT,
        price INTEGER,
        document TEXT,
        embedding vector(384)
    )
""")
conn.commit()

with open(DATA_FILE) as f:
    phones = json.load(f)

for p in phones:
    document = f"{p['name']} by {p['brand']}. Price: ₹{p['price']}. {p['specs']}"
    embedding = embed(document)
    cur.execute("""
        INSERT INTO phones (id, name, brand, price, document, embedding)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (id) DO UPDATE
        SET name=EXCLUDED.name, brand=EXCLUDED.brand, price=EXCLUDED.price,
            document=EXCLUDED.document, embedding=EXCLUDED.embedding
    """, (p["id"], p["name"], p["brand"], p["price"], document, embedding))

conn.commit()
cur.close()
conn.close()
print(f"Ingested {len(phones)} phones into pgvector.")
