"""Model providers for the agent loop.

Each provider keeps one conversation and exposes two methods:
  next()               -> list of ToolCall the model wants to make (empty if it answered in text)
  add_results(results) -> send the tool results back
Chosen with LLM_PROVIDER in .env: gemini (default, free tier), claude, or ollama (free, runs locally).
"""

import json
import os
from dataclasses import dataclass, field

DEFAULT_MODELS = {"gemini": "gemini-3.8-flash", "claude": "claude-sonnet-5-5", "ollama": "qwen3:8b"}


@dataclass
class ToolCall:
    name: str
    args: dict
    id: str = ""


@dataclass
class Turn:
    calls: list[ToolCall] = field(default_factory=list)
    text: str = ""


def current_provider() -> str:
    p = os.getenv("LLM_PROVIDER", "gemini").lower()
    if p not in DEFAULT_MODELS:
        raise ValueError(f"LLM_PROVIDER must be one of {list(DEFAULT_MODELS)}, got '{p}'")
    return p


def current_model() -> str:
    return os.getenv("AGENT_MODEL", DEFAULT_MODELS[current_provider()])


def new_conversation(system: str, tools: list[dict], user_text: str):
    """tools: [{"name", "description", "parameters"}] with JSON-schema parameters."""
    provider = current_provider()
    if provider == "claude":
        return ClaudeConversation(system, tools, user_text, current_model())
    if provider == "ollama":
        return OllamaConversation(system, tools, user_text, current_model())
    return GeminiConversation(system, tools, user_text, current_model())


class GeminiConversation:
    def __init__(self, system, tools, user_text, model):
        from google import genai
        from google.genai import types

        self.types = types
        self.model = model
        # reads GEMINI_API_KEY; retries overloaded/timed-out calls (429, 500, 503, 504) with backoff
        self.client = genai.Client(http_options=types.HttpOptions(
            timeout=120_000,
            retry_options=types.HttpRetryOptions(attempts=4, initial_delay=2, max_delay=20,
                                                 http_status_codes=[429, 500, 502, 503, 504]),
        ))
        self.config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.2,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t["name"], description=t["description"],
                                          parameters_json_schema=t["parameters"])
                for t in tools
            ])],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        self.contents = [types.Content(role="user", parts=[types.Part.from_text(text=user_text)])]

    def next(self) -> Turn:
        response = self.client.models.generate_content(model=self.model, contents=self.contents, config=self.config)
        if response.candidates and response.candidates[0].content:
            self.contents.append(response.candidates[0].content)  # keeps thought signatures
        calls = [ToolCall(name=fc.name, args=dict(fc.args or {}), id=fc.id or "") for fc in (response.function_calls or [])]
        return Turn(calls=calls, text="" if calls else (response.text or ""))

    def add_results(self, results: list[tuple[ToolCall, object]]):
        parts = [self.types.Part.from_function_response(name=c.name, response={"result": _jsonable(r)})
                 for c, r in results]
        self.contents.append(self.types.Content(role="user", parts=parts))

    def add_user_text(self, text: str):
        self.contents.append(self.types.Content(role="user", parts=[self.types.Part.from_text(text=text)]))


class ClaudeConversation:
    def __init__(self, system, tools, user_text, model):
        import anthropic

        self.client = anthropic.Anthropic(timeout=120)  # reads ANTHROPIC_API_KEY
        self.model = model
        self.system = system
        self.tools = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools]
        self.messages = [{"role": "user", "content": user_text}]

    def next(self) -> Turn:
        r = self.client.messages.create(model=self.model, max_tokens=4000, system=self.system,
                                        tools=self.tools, messages=self.messages)
        self.messages.append({"role": "assistant", "content": r.content})
        calls = [ToolCall(name=b.name, args=b.input or {}, id=b.id) for b in r.content if b.type == "tool_use"]
        text = "".join(b.text for b in r.content if b.type == "text")
        return Turn(calls=calls, text=text if not calls else "")

    def add_results(self, results):
        self.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": c.id, "content": json.dumps(_jsonable(r), ensure_ascii=False)}
            for c, r in results
        ]})

    def add_user_text(self, text: str):
        self.messages.append({"role": "user", "content": text})


class OllamaConversation:
    """Local model through Ollama's chat API (https://ollama.com). Free, no API key, no rate limits."""

    def __init__(self, system, tools, user_text, model):
        import httpx

        self.http = httpx.Client(base_url=os.getenv("OLLAMA_URL", "http://localhost:11434"), timeout=600)
        self.model = model
        self.tools = [{"type": "function", "function": t} for t in tools]
        self.messages = [{"role": "system", "content": system}, {"role": "user", "content": user_text}]

    def next(self) -> Turn:
        body = {"model": self.model, "messages": self.messages, "tools": self.tools,
                "stream": False,
                # the prompt, tool schemas and tool results need more than Ollama's default 4096-token window
                "options": {"temperature": 0.2, "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "8192"))}}
        think = os.getenv("OLLAMA_THINK")  # "false" makes thinking models like qwen3 much faster
        if think:
            body["think"] = think.lower() == "true"
        r = self.http.post("/api/chat", json=body)
        r.raise_for_status()
        msg = r.json()["message"]
        self.messages.append(msg)
        calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc["function"]
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args or "{}")
            calls.append(ToolCall(name=fn["name"], args=args, id=str(i)))
        return Turn(calls=calls, text="" if calls else msg.get("content", ""))

    def add_results(self, results):
        for c, r in results:
            self.messages.append({"role": "tool", "tool_name": c.name,
                                  "content": json.dumps(_jsonable(r), ensure_ascii=False)})

    def add_user_text(self, text: str):
        self.messages.append({"role": "user", "content": text})


def _jsonable(x):
    return json.loads(json.dumps(x, default=str))
