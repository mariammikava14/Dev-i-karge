from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

ToolHandler = Callable[[Any, dict[str, Any]], Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    author: str = ""

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Dynamic tool registry enabling LLM function calling without static if/else routing."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(
        self,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: ToolHandler,
        author: str = "",
    ) -> None:
        cleaned_name = name.strip()
        if not cleaned_name:
            raise ValueError("Tool name must be non-empty.")
        self._tools[cleaned_name] = ToolSpec(
            name=cleaned_name,
            description=description.strip(),
            parameters=parameters,
            handler=handler,
            author=author.strip(),
        )

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools.keys())

    def specs(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def openai_schemas(self) -> list[dict[str, Any]]:
        return [spec.to_openai_tool() for spec in self._tools.values()]

    async def execute(
        self,
        name: str,
        raw_arguments: dict[str, Any] | str | None,
        ctx: Any,
    ) -> dict[str, Any]:
        spec = self._tools.get(name)
        if spec is None:
            return {
                "error": f"Unknown tool '{name}'.",
                "available_tools": self.tool_names,
                "recoverable": True,
                "hint": "Select one of the available tools listed in available_tools.",
            }

        if raw_arguments is None or raw_arguments == "":
            args: dict[str, Any] = {}
        elif isinstance(raw_arguments, str):
            try:
                parsed = json.loads(raw_arguments)
            except json.JSONDecodeError as exc:
                return {
                    "error": f"Invalid JSON arguments for tool '{name}': {exc.msg}",
                    "recoverable": True,
                    "hint": "Pass valid JSON matching the tool parameter schema.",
                }
            if not isinstance(parsed, dict):
                return {
                    "error": f"Arguments for tool '{name}' must decode to a JSON object.",
                    "recoverable": True,
                }
            args = parsed
        elif isinstance(raw_arguments, dict):
            args = raw_arguments
        else:
            return {
                "error": f"Unsupported argument payload type for tool '{name}': {type(raw_arguments).__name__}",
                "recoverable": True,
            }

        try:
            result = await spec.handler(ctx, args)
            if not isinstance(result, dict):
                return {"result": result}
            return result
        except Exception as exc:
            logger.exception("Unhandled error executing tool '%s'", name)
            return {
                "error": f"Tool '{name}' failed unexpectedly: {type(exc).__name__}: {exc}",
                "recoverable": True,
            }
