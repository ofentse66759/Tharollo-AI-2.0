"""OpenAI adapter for the NavigatorModel port (Responses API with structured output)."""

from __future__ import annotations

from openai import OpenAI, OpenAIError
from pydantic import BaseModel, Field

from .ports import AssistantUnavailable, ChatTurn, Draft
from .site_map import Page


class _DraftSchema(BaseModel):
    reply: str = Field(description="The answer to show the user.")
    links: list[str] = Field(description="Up to 3 page paths copied exactly from the page list.")


class OpenAINavigator:
    def __init__(self, client: OpenAI, model: str, reasoning_effort: str | None = None) -> None:
        self._client = client
        self._model = model
        self._reasoning = {"effort": reasoning_effort} if reasoning_effort else None

    def draft(self, instructions: str, history: list[ChatTurn], question: str, pages: tuple[Page, ...]) -> Draft:
        messages = [{"role": turn.speaker, "content": turn.text} for turn in history]
        messages.append({"role": "user", "content": question})
        options = {"reasoning": self._reasoning} if self._reasoning else {}
        try:
            response = self._client.responses.parse(
                model=self._model,
                instructions=instructions,
                input=messages,
                text_format=_DraftSchema,
                max_output_tokens=1500,
                store=False,  # do not retain conversations on the provider side
                **options,
            )
        except OpenAIError as error:
            raise AssistantUnavailable("The assistant is unavailable right now.") from error
        parsed = response.output_parsed
        if parsed is None:
            raise AssistantUnavailable("The assistant returned no answer.")
        return Draft(reply=parsed.reply, link_paths=list(parsed.links))
