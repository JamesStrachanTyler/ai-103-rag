"""Chat completion client for LM Studio's OpenAI-compatible API.

Learning focus: the generator is interchangeable. Point the same OpenAI SDK
at a local server and you keep cloud-style APIs without leaving your machine.
"""

from __future__ import annotations

from openai import OpenAI

from .config import Settings


class LLM:
    def __init__(self, settings: Settings, client: OpenAI | None = None) -> None:
        self.settings = settings
        self.client = client or OpenAI(
            base_url=settings.lm_studio_base_url,
            api_key="lm-studio",
        )
        self.model = settings.chat_model
        if not self.model:
            raise ValueError(
                "LM_STUDIO_CHAT_MODEL is empty. Copy .env.example to .env and "
                "set the chat model id from LM Studio's /v1/models."
            )

    def chat(self, messages: list[dict[str, str]], *, temperature: float = 0.2) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
        )
        content = response.choices[0].message.content
        return (content or "").strip()
