"""Where each agent's thinking is bought.

Four providers, chosen per agent tier rather than per deployment. The split
is not about price alone — it is about what code can check:

* A specialist's prose is verified line by line against the fact table
  (`safety.check_grounding`). A weaker model there produces duller output, not
  unsafe output, because an invented figure is caught by `str not in set`.
* The Safety and Report agents are different. The safety reviewer catches what
  code cannot, and the report is the artefact a clinician actually reads.
  Those run on a reasoning-class model.

That asymmetry is why a cheap model is acceptable at all. Remove the
deterministic checks and this file becomes indefensible.

Each provider speaks its own dialect of "structured output" — Anthropic takes
`output_config.format`, OpenAI a strict `json_schema` response format, Gemini
`response_json_schema` and no `additionalProperties`. Those differences live
here and nowhere else; an agent never learns which vendor answered it.

**Data note.** The council never sends an image, a crop, a patient pseudonym,
a sample id or a tenant id — only aggregate counts and consensus codes drawn
from the fact table. That keeps the exposure small, but it is not zero: which
provider processes it is a decision with legal weight in a clinical
deployment, so it is configuration, not a hardcoded import.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class ProviderUnavailable(RuntimeError):
    """No key configured for this provider, or it could not be reached."""


@dataclass(frozen=True)
class Pricing:
    """USD per million tokens, so a run can show what it cost."""

    input_per_mtok: float
    output_per_mtok: float

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok
        ) / 1_000_000


#: Published list prices, USD per million tokens, verified 2026-07-28. Used
#: only to display an estimate — the invoice is the provider's, and a figure
#: shown here is explicitly labelled an estimate.
#:
#: Gemini's Pro tiers price above 200k context higher; the council sends about
#: 4k, so the low band is the honest one to quote here.
PRICING: dict[str, Pricing] = {
    "claude-opus-5": Pricing(5.00, 25.00),
    "claude-sonnet-5": Pricing(3.00, 15.00),
    "claude-haiku-4-5": Pricing(1.00, 5.00),
    "gpt-5-nano": Pricing(0.05, 0.40),
    "gpt-5-mini": Pricing(0.25, 2.00),
    "gemini-3.1-pro-preview": Pricing(2.00, 12.00),
    "gemini-3.6-flash": Pricing(1.50, 7.50),
    "gemini-3.5-flash-lite": Pricing(0.30, 2.50),
    "gemini-3.1-flash-lite": Pricing(0.25, 1.50),
    "gemini-2.5-pro": Pricing(1.25, 10.00),
    # Local models cost nothing per token. Priced explicitly at zero rather
    # than left unknown, so the run shows "$0.000" — a measured figure — and
    # not a dash meaning "we could not work it out".
    "phi4-mini": Pricing(0.0, 0.0),
    "phi4-mini:latest": Pricing(0.0, 0.0),
    "mistral": Pricing(0.0, 0.0),
    "mistral:latest": Pricing(0.0, 0.0),
    "qwen3:4b-instruct": Pricing(0.0, 0.0),
    "qwen3.6": Pricing(0.0, 0.0),
    "gemma4:12b": Pricing(0.0, 0.0),
    "nemotron-3-nano:30b-cloud": Pricing(0.0, 0.0),
    "nemotron-3-super:cloud": Pricing(0.0, 0.0),
    "glm-5.2:cloud": Pricing(0.0, 0.0),
    "kimi-k2.7-code:cloud": Pricing(0.0, 0.0),
    "minimax-m3:cloud": Pricing(0.0, 0.0),
}


@dataclass
class Completion:
    parsed: dict
    input_tokens: int
    output_tokens: int
    model: str
    provider: str


class LLMProvider(Protocol):
    name: str

    def complete(
        self,
        *,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        model: str,
        max_tokens: int,
        effort: str,
    ) -> Completion: ...


class AnthropicProvider:
    """Claude. Structured output via `output_config.format`."""

    name = "anthropic"

    def __init__(self, api_key: str, request_timeout_seconds: float = 60.0) -> None:
        import anthropic

        if not api_key.strip():
            raise ProviderUnavailable("Не задан HEMOSCAN_ANTHROPIC_API_KEY.")
        self._anthropic = anthropic
        self._request_timeout_seconds = request_timeout_seconds
        self._client = anthropic.Anthropic(
            api_key=api_key,
            timeout=request_timeout_seconds,
            max_retries=0,
        )

    def complete(self, *, system, prompt, schema, model, max_tokens, effort) -> Completion:
        anthropic = self._anthropic
        try:
            response = self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=[
                    {
                        "type": "text",
                        "text": system,
                        # Identical on every call in a run, so each agent after
                        # the first reads it at roughly a tenth of the price.
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                thinking={"type": "adaptive"},
                output_config={
                    "effort": effort,
                    "format": {"type": "json_schema", "schema": schema},
                },
                messages=[{"role": "user", "content": prompt}],
            )
        except anthropic.APITimeoutError as error:
            raise ProviderUnavailable(
                f"Anthropic не ответил за {self._request_timeout_seconds:g} с."
            ) from error
        except anthropic.APIStatusError as error:
            raise ProviderUnavailable(
                f"Anthropic вернул ошибку {error.status_code}: {error.message}"
            ) from error
        except anthropic.APIConnectionError as error:
            raise ProviderUnavailable("Не удалось соединиться с Anthropic.") from error

        # A refusal is a successful HTTP response with no usable content, so it
        # has to be checked before reading the blocks.
        if response.stop_reason == "refusal":
            raise ProviderUnavailable(
                "Модель отклонила запрос по политике безопасности."
            )

        text = next((b.text for b in response.content if b.type == "text"), "")
        return Completion(
            parsed=_parse(text, model),
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            model=model,
            provider=self.name,
        )


class OpenAIProvider:
    """GPT. Structured output via strict `json_schema` response format."""

    name = "openai"

    def __init__(self, api_key: str, request_timeout_seconds: float = 60.0) -> None:
        import openai

        if not api_key.strip():
            raise ProviderUnavailable("Не задан HEMOSCAN_OPENAI_API_KEY.")
        self._openai = openai
        self._request_timeout_seconds = request_timeout_seconds
        self._client = openai.OpenAI(
            api_key=api_key,
            timeout=request_timeout_seconds,
            max_retries=0,
        )

    def complete(self, *, system, prompt, schema, model, max_tokens, effort) -> Completion:
        openai = self._openai
        try:
            response = self._client.chat.completions.create(
                model=model,
                max_completion_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "agent_answer",
                        # Strict mode is not a nicety here: a parser that fails
                        # open would let an unvalidated opinion through.
                        "strict": True,
                        "schema": schema,
                    },
                },
            )
        except openai.APITimeoutError as error:
            raise ProviderUnavailable(
                f"Провайдер {self.name} не ответил за "
                f"{self._request_timeout_seconds:g} с."
            ) from error
        except openai.APIStatusError as error:
            raise ProviderUnavailable(
                f"Провайдер {self.name} вернул ошибку "
                f"{error.status_code}: {error.message}"
            ) from error
        except openai.APIConnectionError as error:
            raise ProviderUnavailable(
                f"Не удалось соединиться с провайдером {self.name}."
            ) from error

        choice = response.choices[0]
        if choice.finish_reason == "content_filter":
            raise ProviderUnavailable("OpenAI отклонил запрос по политике безопасности.")
        if choice.finish_reason == "length":
            # Truncated JSON parses as garbage or not at all. Saying so beats
            # letting a half-written opinion reach the safety checks.
            raise ProviderUnavailable(
                f"Ответ модели {model} обрезан по лимиту токенов; увеличьте "
                "HEMOSCAN_COUNCIL_MAX_TOKENS."
            )

        usage = response.usage
        return Completion(
            parsed=_parse(choice.message.content or "", model),
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            model=model,
            provider=self.name,
        )


class OllamaProvider(OpenAIProvider):
    """Models served by a local Ollama, and Ollama Cloud models through it.

    Ollama speaks the OpenAI wire format, so this is the OpenAI adapter
    pointed elsewhere rather than a third implementation — the structured
    output, the truncation guard and the error handling are the same code.

    Nothing leaves the machine for a local model, which makes this the only
    configuration where the data question has no answer to give. It is also
    the weakest tier available: small models cite facts that do not exist far
    more often than a frontier model does, which is why a rejected opinion
    costs one opinion rather than the whole run.
    """

    name = "ollama"

    def __init__(
        self,
        api_key: str,
        base_url: str,
        request_timeout_seconds: float = 60.0,
    ) -> None:
        import openai

        self._openai = openai
        self._request_timeout_seconds = request_timeout_seconds
        # Ollama ignores the key but the SDK requires a non-empty one.
        self._client = openai.OpenAI(
            base_url=base_url,
            api_key=api_key or "ollama",
            timeout=request_timeout_seconds,
            max_retries=0,
        )

    def complete(self, *, system, prompt, schema, model, max_tokens, effort) -> Completion:
        """Repeat the schema in-band for models that ignore `response_format`.

        Ollama's OpenAI endpoint forwards JSON Schema correctly to some local
        models, while some cloud models accept the parameter but never expose
        the schema to the model. The wire-level constraint stays in place, and
        this explicit copy makes the same contract visible in both cases.
        """
        schema_instruction = (
            "\n\nВерни только один JSON-объект без Markdown, точно соответствующий "
            "этой JSON Schema. Не добавляй поля, которых в ней нет:\n"
            + json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        )
        return super().complete(
            system=system + schema_instruction,
            prompt=prompt,
            schema=schema,
            model=model,
            max_tokens=max_tokens,
            effort=effort,
        )


class GoogleProvider:
    """Gemini. Structured output via `response_json_schema`."""

    name = "google"

    def __init__(self, api_key: str, request_timeout_seconds: float = 60.0) -> None:
        from google import genai
        from google.genai import errors, types

        if not api_key.strip():
            raise ProviderUnavailable("Не задан HEMOSCAN_GOOGLE_API_KEY.")
        self._errors = errors
        self._types = types
        self._request_timeout_seconds = request_timeout_seconds
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=int(request_timeout_seconds * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    def complete(self, *, system, prompt, schema, model, max_tokens, effort) -> Completion:
        types = self._types
        try:
            response = self._client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    response_mime_type="application/json",
                    response_json_schema=_without_additional_properties(schema),
                    max_output_tokens=max_tokens,
                ),
            )
        except self._errors.APIError as error:
            raise ProviderUnavailable(
                f"Google вернул ошибку {getattr(error, 'code', '?')}: {error}"
            ) from error

        # A blocked prompt returns a response with no candidate rather than an
        # exception, so the empty case has to be read as a refusal.
        if not getattr(response, "candidates", None):
            reason = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
            raise ProviderUnavailable(
                f"Google отклонил запрос ({reason or 'без указания причины'})."
            )

        candidate = response.candidates[0]
        if str(getattr(candidate, "finish_reason", "")).endswith("MAX_TOKENS"):
            # Truncated JSON parses as garbage or not at all. Saying so beats
            # letting half an opinion reach the safety checks.
            raise ProviderUnavailable(
                f"Ответ модели {model} обрезан по лимиту токенов; увеличьте "
                "HEMOSCAN_COUNCIL_MAX_TOKENS."
            )

        usage = response.usage_metadata
        # Thinking is billed as output. Counting only `candidates_token_count`
        # would under-report the bill on a reasoning model, which is the one
        # number an operator checks this screen for.
        output_tokens = (getattr(usage, "candidates_token_count", 0) or 0) + (
            getattr(usage, "thoughts_token_count", 0) or 0
        )
        return Completion(
            parsed=_parse(response.text or "", model),
            input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
            output_tokens=output_tokens,
            model=model,
            provider=self.name,
        )


def _without_additional_properties(schema: dict) -> dict:
    """Strip a keyword Gemini's schema validator rejects.

    The council's schemas set `additionalProperties: false` because OpenAI's
    strict mode requires it. Gemini refuses the request outright when it is
    present, so it is removed here rather than weakened everywhere — the
    constraint it expresses is enforced by the parsing code either way.
    """
    if not isinstance(schema, dict):
        return schema
    cleaned = {
        key: (
            _without_additional_properties(value)
            if isinstance(value, dict)
            else [_without_additional_properties(v) for v in value]
            if isinstance(value, list)
            else value
        )
        for key, value in schema.items()
        if key != "additionalProperties"
    }
    return cleaned


#: A ```json fenced block, which several models emit despite being asked for
#: raw JSON.
_FENCED = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)


def _first_json_object(text: str) -> str | None:
    """The first balanced `{...}` in the text, or None.

    Scans rather than regexes because a fact table full of braces would defeat
    any non-counting pattern.
    """
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start : index + 1]
        start = text.find("{", start + 1)
    return None


def _parse(text: str, model: str) -> dict:
    """Read the model's JSON, tolerating the wrappers weaker models add.

    `response_format` is enforced by the frontier APIs and merely *requested*
    by Ollama: on a short prompt a local model complies, on a long one it can
    abandon the schema and answer in prose. Rather than take that as a fatal
    error, the parse looks past a fenced block or surrounding commentary — but
    it never invents structure. Text with no JSON object in it still fails,
    because the alternative is a parser that fails open.
    """
    if not text.strip():
        raise ProviderUnavailable(f"Модель {model} вернула пустой ответ.")

    for candidate in (text, *(m.group(1) for m in _FENCED.finditer(text))):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed

    embedded = _first_json_object(text)
    if embedded is not None:
        try:
            parsed = json.loads(embedded)
            if isinstance(parsed, dict):
                logger.warning(
                    "Модель %s обернула JSON в текст; извлечён вложенный объект.", model
                )
                return parsed
        except json.JSONDecodeError:
            pass

    raise ProviderUnavailable(
        f"Модель {model} ответила текстом вместо структуры и не вернула JSON."
    )


def build(
    name: str,
    api_key: str,
    *,
    base_url: str = "",
    request_timeout_seconds: float = 60.0,
) -> LLMProvider:
    if name == "anthropic":
        return AnthropicProvider(api_key, request_timeout_seconds)
    if name == "openai":
        return OpenAIProvider(api_key, request_timeout_seconds)
    if name == "google":
        return GoogleProvider(api_key, request_timeout_seconds)
    if name == "ollama":
        return OllamaProvider(api_key, base_url, request_timeout_seconds)
    raise ProviderUnavailable(f"Неизвестный провайдер: {name!r}.")


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    pricing = PRICING.get(model)
    return pricing.cost(input_tokens, output_tokens) if pricing else None
