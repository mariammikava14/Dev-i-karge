from __future__ import annotations

try:
    from ...db.database import Database
    from ..retriever import RAGRetriever
    from .file_tools import register_file_tools
    from .registry import ToolRegistry, ToolSpec
    from .search_tools import register_search_tools
except ImportError:
    from db.database import Database
    from services.retriever import RAGRetriever
    from services.tools.file_tools import register_file_tools
    from services.tools.registry import ToolRegistry, ToolSpec
    from services.tools.search_tools import register_search_tools


def build_default_registry(db: Database, retriever: RAGRetriever) -> ToolRegistry:
    """Create a ToolRegistry wired with all four agent tools from both authors."""
    registry = ToolRegistry()
    register_file_tools(registry, db)
    register_search_tools(registry, retriever)
    return registry


__all__ = [
    "ToolRegistry",
    "ToolSpec",
    "build_default_registry",
    "register_file_tools",
    "register_search_tools",
]
