from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class Message:
    role: str
    content: str


@dataclass(slots=True)
class AssistantSession:
    backend: str
    base_url: str
    model: str
    system_prompt_path: str
    timeout_sec: float = 60
    max_tokens: int = 256
    temperature: float = 0.4
    messages: list[Message] = field(default_factory=list)

    def __post_init__(self) -> None:
        prompt = self._load_system_prompt()
        if prompt:
            self.messages.append(Message("system", prompt))

    def ask(self, prompt: str) -> str:
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("Assistant prompt cannot be empty.")
        if self.backend == "off":
            raise RuntimeError("LLM backend is off. Start with `--llm llama-cpp` or `--llm openai-compatible`.")
        if self.backend not in {"openai-compatible", "llama-cpp"}:
            raise NotImplementedError(f"LLM backend {self.backend!r} is not implemented yet.")
        self._resolve_model()
        self.messages.append(Message("user", prompt))
        try:
            response = self._chat_completions()
        except Exception:
            self.messages.pop()
            raise
        self.messages.append(Message("assistant", response))
        return response

    def reset(self) -> None:
        self.messages.clear()
        prompt = self._load_system_prompt()
        if prompt:
            self.messages.append(Message("system", prompt))

    def list_models(self) -> list[str]:
        if self.backend not in {"openai-compatible", "llama-cpp"}:
            raise RuntimeError("Model discovery requires an OpenAI-compatible LLM backend.")
        url = self.base_url.rstrip("/") + "/models"
        request = urllib.request.Request(url, method="GET")
        data = self._read_json(request, url)
        try:
            return [
                str(model["id"])
                for model in data["data"]
                if isinstance(model, dict) and model.get("id")
            ]
        except (KeyError, TypeError) as exc:
            raise RuntimeError(f"Unexpected LLM models response shape: {data!r}") from exc

    def _resolve_model(self) -> None:
        if self.model not in {"", "auto", "local-model"}:
            return
        models = self.list_models()
        if len(models) == 1:
            self.model = models[0]
            return
        if not models:
            raise RuntimeError(
                "The LLM server advertised no models; configure `--llm-model`."
            )
        raise RuntimeError(
            "The LLM server advertises multiple models; configure `--llm-model` "
            f"with one of: {', '.join(models)}"
        )

    def _load_system_prompt(self) -> str:
        path = Path(self.system_prompt_path)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8").strip()

    def _chat_completions(self) -> str:
        url = self.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in self.messages
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        data = self._read_json(request, url)
        try:
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                finish_reason = data.get("choices", [{}])[0].get("finish_reason")
                raise TypeError(
                    f"response content is empty (finish_reason={finish_reason!r}); "
                    "the model may have exhausted max_tokens on reasoning"
                )
            return content.strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected LLM response shape: {data!r}; {exc}") from exc

    def _read_json(self, request: urllib.request.Request, url: str):
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace").strip()
            detail = f": {body[:500]}" if body else ""
            raise RuntimeError(
                f"LLM request failed with HTTP {exc.code} for {url}{detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"LLM request failed for {url}: {exc}") from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RuntimeError(f"LLM returned invalid JSON from {url}: {exc}") from exc
