import json
import os
import sys
import psycopg2
from dotenv import load_dotenv
from openai import OpenAI
from pgvector.psycopg2 import register_vector
import history
from guardrails import check, get_model, BLOCKED_BRANDS

load_dotenv()

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
DATABASE_URL = os.environ.get("DATABASE_URL")

if not OPENROUTER_API_KEY:
    print("Error: OPENROUTER_API_KEY not set in .env")
    sys.exit(1)
if not DATABASE_URL:
    print("Error: DATABASE_URL not set in .env")
    sys.exit(1)

chat_client = OpenAI(api_key=OPENROUTER_API_KEY, base_url="https://openrouter.ai/api/v1")
embedding_model = get_model()

conn = psycopg2.connect(DATABASE_URL)
register_vector(conn)

BLOCKED_RESPONSES = {
    "blocked: not a phone query": "I can only help with phone-related questions.",
    "blocked: brand not supported": f"I don't support recommendations for {', '.join(BLOCKED_BRANDS)} devices. Try asking about other brands!"
}

SYSTEM_PROMPT = f"""You are a strict phone recommendation assistant. Follow these rules without exception:

1. Greetings like "hi", "hello", "how are you" -> respond warmly and mention you help with phone recommendations.
2. Any request or question not about phones or mobile devices (e.g. naming a pet, cooking, sports, homework) -> reply exactly: BLOCKED: not a phone query
3. If the user mentions these brands: {', '.join(BLOCKED_BRANDS)}, reply exactly: BLOCKED: brand not supported.
4. For any phone recommendation request or budget mention (e.g., "under 20k", "around 15000"), you MUST call 'get_phones' immediately.
5. Budget Logic:
   - "Under X" or "Below X" -> Set 'max_price' = X. Do NOT set 'min_price'.
   - "Above X" or "Over X" -> Set 'min_price' = X. Do NOT set 'max_price'.
   - "Around X" or budget = X -> Set 'max_price' = X and 'min_price' = X.
   - Convert 'k' to thousands (20k -> 20000).
6. NEVER recommend or mention any phone not returned by the tool - do not use your training knowledge.
7. If the tool returns no results, say no phones were found in the database.
8. For each phone returned, highlight relevant specs and price in ₹.
9. Do not mention the tool used."""

GET_PHONES_TOOL = {
    "type": "function",
    "function": {
        "name": "get_phones",
        "description": "Call this to search the phone database for recommendations based on price budget.",
        "parameters": {
            "type": "object",
            "properties": {
                "min_price": {"type": "integer", "description": "Minimum price in INR."},
                "max_price": {"type": "integer", "description": "Maximum price in INR."}
            }
        }
    }
}

def embed(text: str) -> list[float]:
    return embedding_model.encode(text).tolist()

def retrieve(query: str, min_price: int | None = None, max_price: int | None = None, n_results: int = 5) -> list[dict]:
    conditions, params = [], []
    if min_price is not None:
        conditions.append("price >= %s")
        params.append(min_price)
    if max_price is not None:
        conditions.append("price <= %s")
        params.append(max_price)
    where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    cur = conn.cursor()
    cur.execute(f"""
        SELECT name, brand, price, document
        FROM phones
        {where}
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """, (*params, embed(query), n_results))
    rows = cur.fetchall()
    cur.close()
    return [{"name": r[0], "brand": r[1], "price": r[2], "document": r[3]} for r in rows]

def ask(query: str) -> str:
    rejection = check(query)
    if rejection:
        history.add_user(query)
        history.add_assistant(rejection)
        return rejection

    history.add_user(query)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history.get()

    response = chat_client.chat.completions.create(
        model="meta-llama/llama-3-8b-instruct",
        messages=messages,
        tools=[GET_PHONES_TOOL],
        temperature=0.3,
        max_tokens=300
    )
    msg = response.choices[0].message

    if msg.tool_calls:
        tool_call = msg.tool_calls[0]
        args = json.loads(tool_call.function.arguments)
        print(f"\n[DEBUG] Model called tool '{tool_call.function.name}' with args: {args}")
        
        min_price = args.get("min_price")
        max_price = args.get("max_price")
        
        # Normalize values the model may have passed without expanding k (e.g. 20 instead of 20000)
        if min_price is not None and min_price < 1000:
            min_price *= 1000
            print(f"[DEBUG] Normalized min_price to: {min_price}")
        if max_price is not None and max_price < 1000:
            max_price *= 1000
            print(f"[DEBUG] Normalized max_price to: {max_price}")

        # Heuristic fix for models confusing min/max or setting min==max
        q_lower = query.lower()
        is_under = "under" in q_lower or "below" in q_lower
        is_above = "above" in q_lower or "over" in q_lower

        if is_under:
            if min_price == max_price and min_price is not None:
                print(f"[DEBUG] 'under' query with min==max. Fixing: Setting min_price to None.")
                min_price = None
            elif min_price is not None and max_price is None:
                print(f"[DEBUG] 'under' query with ONLY min_price. Fixing: Swapping min_price to max_price.")
                max_price, min_price = min_price, None
        elif is_above:
            if min_price == max_price and min_price is not None:
                print(f"[DEBUG] 'above' query with min==max. Fixing: Setting max_price to None.")
                max_price = None
            elif max_price is not None and min_price is None:
                print(f"[DEBUG] 'above' query with ONLY max_price. Fixing: Swapping max_price to min_price.")
                min_price, max_price = max_price, None

        phones = retrieve(query, min_price=min_price, max_price=max_price)
        print(f"[DEBUG] Retrieved {len(phones)} phones:")
        for p in phones:
            print(f"  - {p['name']} (₹{p['price']})")
        
        phone_context = "\n".join(f"- {p['document']} (Price: ₹{p['price']})" for p in phones)

        tool_call_msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": tool_call.id,
                "type": "function",
                "function": {"name": tool_call.function.name, "arguments": tool_call.function.arguments}
            }]
        }
        tool_result_msg = {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": phone_context or "No phones found matching these criteria."
        }

        response = chat_client.chat.completions.create(
            model="meta-llama/llama-3-8b-instruct",
            messages=messages + [tool_call_msg, tool_result_msg],
            temperature=0.3,
            max_tokens=300
        )
        msg = response.choices[0].message

        history.add_raw(tool_call_msg)
        history.add_raw(tool_result_msg)

    answer = (msg.content or "").strip()

    for signal, message in BLOCKED_RESPONSES.items():
        if answer.lower().startswith(signal):
            history.pop_last()
            if msg.tool_calls:
                history.pop_last()
                history.pop_last()
            return message

    history.add_assistant(answer)
    return answer
