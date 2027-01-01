"""Small provider boundary; no banking tools or database access in this module."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import random
import time
from typing import Any, Protocol


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: Any
    call_id: str | None = None


class Session(Protocol):
    def next_calls(self) -> list[ToolCall]: ...
    def add_results(self, calls: list[ToolCall], results: list[dict]) -> None: ...


class Provider(Protocol):
    name: str
    model: str
    def start(self, system: str, user: str, tools: list[ToolSpec]) -> Session: ...


@dataclass(frozen=True)
class RetrySettings:
    sleep_seconds: float = 6.0
    max_retries: int = 4
    initial_delay: float = 2.0
    max_delay: float = 60.0

    def __post_init__(self):
        values = (self.sleep_seconds, self.initial_delay, self.max_delay)
        if any(not math.isfinite(v) or v < 0 for v in values) or not 0 <= self.max_retries <= 10:
            raise ValueError("Invalid retry settings")


def status_code(exc):
    for name in ("status_code", "code"):
        value = getattr(exc, name, None)
        if isinstance(value, int):
            return value
    return None


class RetryingSession:
    """Retry only remote generation, not tool execution or result insertion."""
    def __init__(self, session: Session, settings: RetrySettings, sleeper=time.sleep):
        self.session, self.settings, self.sleeper = session, settings, sleeper
        self.requests = 0
        self.retries = 0

    def next_calls(self):
        for attempt in range(self.settings.max_retries + 1):
            if self.settings.sleep_seconds:
                self.sleeper(self.settings.sleep_seconds)
            self.requests += 1
            try:
                return self.session.next_calls()
            except Exception as exc:
                if status_code(exc) not in {429, 503} or attempt == self.settings.max_retries:
                    raise
                self.retries += 1
                delay = min(self.settings.max_delay, self.settings.initial_delay * 2**attempt)
                self.sleeper(min(self.settings.max_delay, delay + random.uniform(0, delay * .2)))
        raise AssertionError("retry loop exhausted")

    def add_results(self, calls, results):
        self.session.add_results(calls, results)


class GeminiProvider:
    name = "gemini"

    def __init__(self, model: str, key: str):
        from google import genai
        from google.genai import types
        self.model, self.types = model, types
        # Only our shared retry wrapper is responsible for retries.
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(
            timeout=120_000, retry_options=types.HttpRetryOptions(attempts=1)))

    def start(self, system, user, tools):
        return _GeminiSession(self, system, user, tools)


class _GeminiSession:
    def __init__(self, provider, system, user, tools):
        self.provider = provider
        t = provider.types
        self.history = [t.Content(role="user", parts=[t.Part(text=user)])]
        self.config = t.GenerateContentConfig(
            system_instruction=system,
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True),
            tools=[t.Tool(function_declarations=[
                t.FunctionDeclaration(name=s.name, description=s.description,
                                      parameters_json_schema=s.parameters) for s in tools
            ])],
            tool_config=t.ToolConfig(function_calling_config=t.FunctionCallingConfig(mode="ANY")),
            candidate_count=1, temperature=0, max_output_tokens=8192,
        )

    def next_calls(self):
        response = self.provider.client.models.generate_content(
            model=self.provider.model, contents=self.history, config=self.config)
        candidates = response.candidates or []
        if not candidates or not candidates[0].content:
            return []
        content = candidates[0].content
        # Preserve the complete returned content, including Gemini thought signatures.
        self.history.append(content)
        return [ToolCall(p.function_call.name or "", p.function_call.args or {},
                         p.function_call.id)
                for p in (content.parts or []) if p.function_call is not None]

    def add_results(self, calls, results):
        t = self.provider.types
        parts = []
        for call, result in zip(calls, results, strict=True):
            kwargs = dict(name=call.name, response=result)
            if call.call_id is not None:
                kwargs["id"] = call.call_id
            parts.append(t.Part(function_response=t.FunctionResponse(**kwargs)))
        self.history.append(t.Content(role="user", parts=parts))


class GroqProvider:
    name = "groq"

    def __init__(self, model: str, key: str):
        from groq import Groq
        self.model = model
        self.client = Groq(api_key=key, timeout=120, max_retries=0)

    def start(self, system, user, tools):
        return _GroqSession(self, system, user, tools)


class _GroqSession:
    def __init__(self, provider, system, user, tools):
        self.provider = provider
        self.messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        self.tools = [{"type": "function", "function": {
            "name": s.name, "description": s.description, "parameters": s.parameters}} for s in tools]

    def next_calls(self):
        response = self.provider.client.chat.completions.create(
            model=self.provider.model, messages=self.messages, tools=self.tools,
            tool_choice="required", temperature=0, max_completion_tokens=8192)
        message = response.choices[0].message
        raw = message.tool_calls or []
        self.messages.append({"role": "assistant", "content": message.content or "",
                              "tool_calls": [c.model_dump(exclude_none=True) for c in raw]})
        calls = []
        for c in raw:
            try:
                args = json.loads(c.function.arguments)
            except (TypeError, ValueError):
                args = None
            calls.append(ToolCall(c.function.name, args, c.id))
        return calls

    def add_results(self, calls, results):
        for call, result in zip(calls, results, strict=True):
            self.messages.append({"role": "tool", "tool_call_id": call.call_id,
                                  "content": json.dumps(result, allow_nan=False)})


def provider_from_env() -> Provider:
    name = os.getenv("LLM_PROVIDER", "gemini").lower().strip()
    if name == "gemini":
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("Set GEMINI_API_KEY in your environment or .env")
        return GeminiProvider(os.getenv("LLM_MODEL", "gemini-3.5-flash-lite"), key)
    if name == "groq":
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("Set GROQ_API_KEY in your environment or .env")
        return GroqProvider(os.getenv("LLM_MODEL", "openai/gpt-oss-120b"), key)
    raise ValueError("LLM_PROVIDER must be gemini or groq")
