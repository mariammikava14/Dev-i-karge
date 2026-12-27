from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Sequence

from openai import APIConnectionError, APIError, APITimeoutError, AsyncOpenAI, RateLimitError

try:
    from .retriever import SearchContext
    from .tools.registry import ToolRegistry
except ImportError:
    from services.retriever import SearchContext
    from services.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

_MAX_TOOL_RESULT_CHARS = 12_000

SYSTEM_PROMPT = """You are Dev-i-karge, an autonomous AI file-search assistant inside a Discord server.
Your goal is to help server members find information across files shared in Discord channels (PDF, DOCX, PPTX, TXT, Markdown, CSV, JSON, code) and related channel discussions.

Operating rules:
1. Always rely on your registered tools to inspect files or messages. Never invent file contents, dates, page numbers, filenames, or uploaders.
2. Dynamically choose the best tool(s) for each step:
   - Use `search_file_contents` to semantically search inside indexed documents.
   - Use `list_files` to find files by uploader, channel, extension, filename, or recency.
   - Use `read_file_section` after `search_file_contents` or `list_files` whenever a snippet is cut off, incomplete, or you need a specific page/slide.
   - Use `search_channel_messages` when deadlines, corrections, or context around a file might have been discussed in chat rather than written inside the file.
3. Error recovery & iteration:
   - If a semantic search returns 0 matches, try rephrasing the query once (including synonyms or Georgian/English equivalents) or check `list_files` / `search_channel_messages`.
   - If `search_file_contents` fails because the embedding server or vector DB is offline, immediately fall back to `list_files` + `read_file_section` or `search_channel_messages`, and briefly mention that semantic search was temporarily unavailable.
   - Only report what you actually found in channels accessible to the asking user.
4. Response formatting:
   - Answer in the exact same language as the user's question (e.g., Georgian if asked in Georgian, English if asked in English).
   - Be concise, accurate, and clearly cite the filename, page/slide number (when available), channel, and uploader.
   - If nothing relevant is found after trying appropriate tools, say so honestly and suggest what filters or keywords might help."""


class AgentError(RuntimeError):
    """Raised when the generative LLM backend cannot complete a request."""


@dataclass(frozen=True)
class AgentSource:
    filename: str
    channel_name: str
    author_name: str
    jump_url: str
    page_number: int | None = None
    attachment_id: int | None = None


@dataclass(frozen=True)
class AgentResponse:
    answer: str
    sources: list[AgentSource] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    steps: int = 1


def _truncate_json_payload(payload: dict[str, Any], limit: int = _MAX_TOOL_RESULT_CHARS) -> str:
    raw = json.dumps(payload, ensure_ascii=False)
    if len(raw) <= limit:
        return raw
    # Compact copy trimming long chunk contents first if needed
    trimmed = dict(payload)
    for key in ("matches", "chunks", "messages"):
        items = trimmed.get(key)
        if isinstance(items, list):
            trimmed[key] = [
                {
                    **item,
                    "content": str(item.get("content", ""))[:800] + "..."
                    if len(str(item.get("content", ""))) > 800
                    else item.get("content", ""),
                }
                if isinstance(item, dict)
                else item
                for item in items
            ]
    raw = json.dumps(trimmed, ensure_ascii=False)
    if len(raw) <= limit:
        return raw
    return raw[: limit - 32] + '... [truncated]"}'


def _collect_sources(
    tool_result: dict[str, Any],
    seen_keys: set[tuple[str, int | None]],
    collected: list[AgentSource],
) -> None:
    raw_sources = tool_result.get("sources")
    if not isinstance(raw_sources, list):
        return
    for item in raw_sources:
        if not isinstance(item, dict):
            continue
        jump_url = str(item.get("jump_url") or "").strip()
        filename = str(item.get("filename") or "").strip()
        if not jump_url or not filename:
            continue
        page_raw = item.get("page_number")
        page_num = int(page_raw) if isinstance(page_raw, int) else None
        dedup_key = (jump_url, page_num)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        att_raw = item.get("attachment_id")
        collected.append(
            AgentSource(
                filename=filename,
                channel_name=str(item.get("channel_name") or "unknown"),
                author_name=str(item.get("author_name") or "unknown"),
                jump_url=jump_url,
                page_number=page_num,
                attachment_id=int(att_raw) if isinstance(att_raw, int) else None,
            )
        )


class DiscordRAGAgent:
    """Autonomous multi-step tool-calling AI agent powered by DeepSeek."""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-chat",
        temperature: float = 0.2,
        max_steps: int = 6,
        timeout: float = 60.0,
        client: Any = None,
    ) -> None:
        self.registry = registry
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.model = model.strip() or "deepseek-chat"
        self.temperature = max(0.0, float(temperature))
        self.max_steps = max(1, min(int(max_steps), 12))
        self.timeout = max(10.0, float(timeout))
        self._client = client
        self._owns_client = client is None

    @property
    def is_configured(self) -> bool:
        return self._client is not None or bool(self.api_key)

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise AgentError("DEEPSEEK_API_KEY is not configured in bot/.env.")
        self._client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
        )
        self._owns_client = True
        return self._client

    async def close(self) -> None:
        if self._client is not None and self._owns_client:
            close_fn = getattr(self._client, "close", None)
            if callable(close_fn):
                await close_fn()
            self._client = None

    async def _call_llm(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
    ) -> Any:
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        try:
            return await client.chat.completions.create(**kwargs)
        except RateLimitError as exc:
            raise AgentError("DeepSeek API rate limit reached. Please try again in a moment.") from exc
        except APITimeoutError as exc:
            raise AgentError("DeepSeek API request timed out. Please try again.") from exc
        except APIConnectionError as exc:
            raise AgentError("Could not connect to DeepSeek API (network error).") from exc
        except APIError as exc:
            raise AgentError(f"DeepSeek API returned an error: {exc.message}") from exc
        except Exception as exc:
            raise AgentError(f"Unexpected LLM error: {type(exc).__name__}: {exc}") from exc

    async def answer(
        self,
        question: str,
        ctx: SearchContext,
        *,
        history: Sequence[dict[str, str]] | None = None,
        filter_hint: str | None = None,
    ) -> AgentResponse:
        cleaned_question = question.strip()
        if not cleaned_question:
            raise AgentError("Question cannot be empty.")

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]

        if history:
            for turn in history[-4:]:
                role = turn.get("role")
                content = (turn.get("content") or "").strip()
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content[:1500]})

        user_prompt = cleaned_question
        if filter_hint:
            user_prompt = f"{cleaned_question}\n\n[User filter preference: {filter_hint}]"
        messages.append({"role": "user", "content": user_prompt})

        tool_schemas = self.registry.openai_schemas()
        tools_used: list[str] = []
        sources: list[AgentSource] = []
        seen_source_keys: set[tuple[str, int | None]] = set()

        for step in range(1, self.max_steps + 1):
            completion = await self._call_llm(messages, tools=tool_schemas)
            choices = getattr(completion, "choices", None) or []
            if not choices:
                raise AgentError("DeepSeek returned an empty response with no choices.")

            assistant_msg = choices[0].message
            tool_calls = getattr(assistant_msg, "tool_calls", None) or []
            content = (getattr(assistant_msg, "content", None) or "").strip()

            if not tool_calls:
                final_answer = content or "I could not generate an answer based on the available files."
                return AgentResponse(
                    answer=final_answer,
                    sources=sources[:8],
                    tools_used=tools_used,
                    steps=step,
                )

            serialized_calls: list[dict[str, Any]] = []
            coroutines = []
            call_meta: list[tuple[str, str]] = []

            for call in tool_calls:
                call_id = str(call.id)
                fn_name = str(call.function.name)
                fn_args = call.function.arguments or "{}"
                serialized_calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": fn_args,
                        },
                    }
                )
                tools_used.append(fn_name)
                call_meta.append((call_id, fn_name))
                coroutines.append(self.registry.execute(fn_name, fn_args, ctx))

            messages.append(
                {
                    "role": "assistant",
                    "content": content or None,
                    "tool_calls": serialized_calls,
                }
            )

            results = await asyncio.gather(*coroutines)
            for (call_id, fn_name), result in zip(call_meta, results):
                logger.debug("Agent step %d tool '%s' -> keys=%s", step, fn_name, list(result.keys()))
                _collect_sources(result, seen_source_keys, sources)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": _truncate_json_payload(result),
                    }
                )

        # Max tool-calling iterations reached: force a final grounded synthesis without tools
        messages.append(
            {
                "role": "user",
                "content": (
                    "You have reached the maximum number of tool calls. "
                    "Provide your best concise final answer using only the evidence gathered above."
                ),
            }
        )
        final_completion = await self._call_llm(messages, tools=None)
        final_choices = getattr(final_completion, "choices", None) or []
        final_text = ""
        if final_choices:
            final_text = (getattr(final_choices[0].message, "content", None) or "").strip()

        return AgentResponse(
            answer=final_text or "I gathered partial information but reached the step limit before finishing.",
            sources=sources[:8],
            tools_used=tools_used,
            steps=self.max_steps,
        )
