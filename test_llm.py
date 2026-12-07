import json, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import pytest
import llm

CALLS = {"n": 0, "last": None}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        CALLS["last"] = (self.path, dict(self.headers), body)
        CALLS["n"] += 1
        if self.path.endswith("/flaky") or (self.path.startswith("/flaky") and CALLS["n"] < 3):
            self.send_response(503); self.end_headers(); return
        if self.path.startswith("/v1/messages"):
            out = {"content": [{"type": "text", "text": "anthropic ok"}]}
        else:
            txt = '```json\n{"a": 1}\n```' if "json" in json.dumps(body).lower() else "openai ok"
            out = {"choices": [{"message": {"content": txt}}]}
        b = json.dumps(out).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

@pytest.fixture(scope="module")
def server():
    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()

def test_openai_compatible_request_shape(server):
    out = llm.chat("hi", provider="openai", base_url=server + "/v1", api_key="k", system="be brief")
    assert out == "openai ok"
    path, headers, body = CALLS["last"]
    assert path == "/v1/chat/completions" and headers["Authorization"] == "Bearer k"
    assert body["messages"][0]["role"] == "system"

def test_anthropic_request_shape(server):
    out = llm.chat("hi", provider="anthropic", base_url=server, api_key="k")
    assert out == "anthropic ok"
    assert CALLS["last"][1]["x-api-key"] == "k"

def test_json_fences_stripped(server):
    assert llm.chat_json("give json", provider="openai", base_url=server + "/v1", api_key="k") == {"a": 1}

def test_retries_on_503_then_succeeds(server):
    CALLS["n"] = 0
    assert llm.chat("hi", provider="openai", base_url=server + "/flaky", api_key="k") == "openai ok"
    assert CALLS["n"] == 3

def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(llm.LLMError):
        llm.chat("hi", provider="openai")
