"""Tiny LLM client using plain HTTP (requests). No SDKs.
Providers: any OpenAI-compatible endpoint (OpenAI, Gemini, OpenRouter, Groq) and Anthropic.
Config comes from environment variables, never from code.
"""
import json, os, time
import requests

OPENAI_COMPAT = {
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "openrouter": "https://openrouter.ai/api/v1",
    "groq": "https://api.groq.com/openai/v1",
}

class LLMError(Exception):
    pass

def _post(url, headers, payload, retries=3, timeout=60):
    last = None
    for attempt in range(retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                time.sleep(min(2 ** attempt * 0.2, 4))
                continue
            if r.status_code >= 400:
                raise LLMError(f"HTTP {r.status_code}: {r.text[:200]}")
            return r.json()
        except requests.RequestException as e:
            last = str(e)
            time.sleep(min(2 ** attempt * 0.2, 4))
    raise LLMError(f"failed after {retries} tries: {last}")

def chat(prompt, provider="gemini", model=None, system=None, base_url=None, api_key=None, json_mode=False):
    """Return the model's reply text."""
    key = api_key or os.environ.get(f"{provider.upper()}_API_KEY")
    if not key:
        raise LLMError(f"set {provider.upper()}_API_KEY")
    if provider == "anthropic":
        url = (base_url or "https://api.anthropic.com") + "/v1/messages"
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        payload = {"model": model or "claude-3-5-haiku-latest", "max_tokens": 1024,
                   "messages": [{"role": "user", "content": prompt}]}
        if system:
            payload["system"] = system
        data = _post(url, headers, payload)
        return "".join(b.get("text", "") for b in data["content"])
    base = base_url or OPENAI_COMPAT[provider]
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    payload = {"model": model or os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite"), "messages": msgs}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    data = _post(base + "/chat/completions", {"Authorization": f"Bearer {key}"}, payload)
    return data["choices"][0]["message"]["content"]

def chat_json(prompt, **kw):
    """Ask for JSON and parse it; strips code fences if the model adds them."""
    text = chat(prompt, json_mode=kw.pop("json_mode", True), **kw).strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise LLMError(f"model did not return valid JSON: {e}")
