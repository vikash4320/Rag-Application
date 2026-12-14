"""Thin wrapper over free LLM APIs (Groq / Gemini) using plain REST."""
import time
import requests
import config


def _post(url, headers, payload, retries=3):
    last = None
    for attempt in range(retries):
        r = requests.post(url, headers=headers, json=payload, timeout=90)
        if r.status_code == 200:
            return r.json()
        last = r
        if r.status_code in (429, 500, 503):  # rate limit / transient
            time.sleep(2 * (attempt + 1))
            continue
        break
    raise RuntimeError(f"LLM API error {last.status_code}: {last.text[:300]}")


def chat(system: str, messages: list[dict], temperature: float = 0.2) -> str:
    """messages: [{'role': 'user'|'assistant', 'content': str}, ...]"""
    if config.LLM_PROVIDER == "gemini":
        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY missing in .env")
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
               f"{config.GEMINI_MODEL}:generateContent?key={config.GEMINI_API_KEY}")
        contents = [{"role": "model" if m["role"] == "assistant" else "user",
                     "parts": [{"text": m["content"]}]} for m in messages]
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": contents,
            "generationConfig": {"temperature": temperature},
        }
        data = _post(url, {"Content-Type": "application/json"}, payload)
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    # default: Groq (OpenAI-compatible)
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY missing in .env")
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {config.GROQ_API_KEY}",
               "Content-Type": "application/json"}
    payload = {
        "model": config.GROQ_MODEL,
        "temperature": temperature,
        "messages": [{"role": "system", "content": system}] + messages,
    }
    data = _post(url, headers, payload)
    return data["choices"][0]["message"]["content"].strip()
