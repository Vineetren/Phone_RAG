from fastapi import FastAPI
from pydantic import BaseModel
from rag import ask

app = FastAPI()

class Query(BaseModel):
    message: str

@app.post("/ask")
def ask_endpoint(query: Query):
    return {"response": ask(query.message)}
