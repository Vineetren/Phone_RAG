import json
import re
from sentence_transformers import SentenceTransformer, util

with open("blocked_phones.json") as f:
    BLOCKED_BRANDS = json.load(f)["blocked_brands"]

_model = SentenceTransformer("all-MiniLM-L6-v2")
_PHONE_REF = _model.encode("smartphone phone recommendation camera battery specs price display")
_GREETING_REF = _model.encode("hi hello how are you good morning hey wassup")

def get_model() -> SentenceTransformer:
    return _model

def _is_allowed(query: str) -> bool:
    vec = _model.encode(query)
    phone_score = util.cos_sim(vec, _PHONE_REF).item()
    greeting_score = util.cos_sim(vec, _GREETING_REF).item()
    return phone_score > 0.1 or greeting_score > 0.3

def check(query: str) -> str | None:
    """Returns a rejection message or None if the query is allowed."""
    if not _is_allowed(query):
        return "I can only help with phone-related questions."

    q = query.lower()
    for brand in BLOCKED_BRANDS:
        if re.search(r'\b' + re.escape(brand.lower()) + r'\b', q):
            return f"I don't support recommendations for {brand} devices. Try asking about other brands!"

    return None
