"""Small client for a local Ollama server. Every call returns None if it is unavailable."""
import os
import time

import requests

RETRY_AFTER = 20  # seconds to wait before trying an unavailable model again


class Ollama:
    def __init__(self, url=None, chat_model=None, embed_model=None):
        self.url = url or os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
        self.chat_model = chat_model or os.getenv("ORGLLM_MODEL", "llama3.2")
        self.embed_model = embed_model or os.getenv("ORGLLM_EMBED_MODEL", "nomic-embed-text")
        self._down = {}

    def _post(self, kind, path, payload):
        if time.monotonic() < self._down.get(kind, 0):
            return None
        try:
            response = requests.post(self.url + path, json=payload, timeout=(2, 180))
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError):
            self._down[kind] = time.monotonic() + RETRY_AFTER
            return None

    def status(self):
        """Which of the two models are installed in a running Ollama."""
        try:
            response = requests.get(self.url + "/api/tags", timeout=(1, 3))
            response.raise_for_status()
            names = [m["name"] for m in response.json()["models"]]
        except (requests.RequestException, ValueError, KeyError, TypeError):
            names = []

        def has(model):
            return any(n == model or n == f"{model}:latest" for n in names)

        return {"chat": has(self.chat_model), "embed": has(self.embed_model)}

    def chat(self, system, user):
        data = self._post("chat", "/api/chat", {
            "model": self.chat_model, "stream": False, "options": {"temperature": 0},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]})
        try:
            return data["message"]["content"].strip() or None
        except (TypeError, KeyError, AttributeError):
            return None

    def embed(self, texts, kind):
        """kind is 'query' or 'document'; nomic models expect it as a prefix."""
        if "nomic" in self.embed_model:
            texts = [f"search_{kind}: {t}" for t in texts]
        data = self._post("embed", "/api/embed",
                          {"model": self.embed_model, "input": texts})
        vectors = data.get("embeddings") if isinstance(data, dict) else None
        return vectors if vectors and len(vectors) == len(texts) else None


class NoModel:
    """Used for offline tests and the keyword-only baseline."""
    chat_model = embed_model = "none"

    def status(self):
        return {"chat": False, "embed": False}

    def chat(self, system, user):
        return None

    def embed(self, texts, kind):
        return None
