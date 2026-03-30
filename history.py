_history: list[dict] = []

def get() -> list[dict]:
    return _history

def add_user(query: str) -> None:
    _history.append({"role": "user", "content": query})

def add_assistant(response: str) -> None:
    _history.append({"role": "assistant", "content": response})

def add_raw(message: dict) -> None:
    _history.append(message)

def pop_last() -> None:
    if _history:
        _history.pop()

