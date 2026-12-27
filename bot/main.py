from __future__ import annotations

import logging

import discord
from discord.ext import commands

try:
    from .config import Settings, settings
    from .db.database import Database
    from .services.agent import DiscordRAGAgent
    from .services.embedder import EmbedAPIError, EmbedClient
    from .services.ingestion import IngestionService
    from .services.retriever import RAGRetriever
    from .services.tools import ToolRegistry, build_default_registry
    from .services.vector_store import VectorStore, VectorStoreError
except ImportError:
    from config import Settings, settings
    from db.database import Database
    from services.agent import DiscordRAGAgent
    from services.embedder import EmbedAPIError, EmbedClient
    from services.ingestion import IngestionService
    from services.retriever import RAGRetriever
    from services.tools import ToolRegistry, build_default_registry
    from services.vector_store import VectorStore, VectorStoreError

logger = logging.getLogger("devikarge")

COGS_PREFIX = f"{__package__}.cogs" if __package__ else "cogs"
INITIAL_EXTENSIONS = ("general", "indexer", "search")


class Devikarge(commands.Bot):
    """Discord RAG AI Agent bot managing DB, Embed API, Qdrant, Ingestion, and DeepSeek Agent."""

    def __init__(self, cfg: Settings, **kwargs) -> None:
        super().__init__(**kwargs)
        self.settings = cfg
        self.db = Database(cfg.sqlite_path)
        self.embedder = EmbedClient(
            base_url=cfg.embed_api_url,
            api_key=cfg.embed_api_key,
            batch_size=cfg.embed_batch_size,
            timeout=cfg.embed_timeout,
        )
        self.vector_store = VectorStore(
            url=cfg.qdrant_url,
            collection_name=cfg.qdrant_collection,
            api_key=cfg.qdrant_api_key,
        )
        self.ingestion = IngestionService(
            db=self.db,
            embedder=self.embedder,
            vector_store=self.vector_store,
            max_file_size_mb=cfg.max_file_size_mb,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            workers=cfg.ingestion_workers,
        )
        self.retriever = RAGRetriever(
            db=self.db,
            embedder=self.embedder,
            vector_store=self.vector_store,
        )
        self.tool_registry: ToolRegistry = build_default_registry(self.db, self.retriever)
        self.agent = DiscordRAGAgent(
            registry=self.tool_registry,
            api_key=cfg.deepseek_api_key,
            base_url=cfg.deepseek_base_url,
            model=cfg.deepseek_model,
            temperature=cfg.deepseek_temperature,
            max_steps=cfg.agent_max_steps,
        )

    async def setup_hook(self) -> None:
        await self.db.connect()
        await self.embedder.start()
        await self.vector_store.connect()

        # Non-fatal startup probe: pre-initialize Qdrant collection if the remote RTX Embed API is online
        try:
            health = await self.embedder.health()
            if health.dimensions > 0:
                await self.vector_store.ensure_collection(health.dimensions)
            logger.info(
                "Embed API online: model=%s device=%s dim=%d",
                health.model,
                health.gpu or health.device,
                health.dimensions,
            )
        except (EmbedAPIError, VectorStoreError) as exc:
            logger.warning("Startup health check deferred (will retry on first request): %s", exc)

        if not self.agent.is_configured:
            logger.warning("DEEPSEEK_API_KEY is not set; /ask and @mention will report an error until configured.")

        await self.ingestion.start()

        for ext in INITIAL_EXTENSIONS:
            await self.load_extension(f"{COGS_PREFIX}.{ext}")
            logger.info("Loaded extension %s.%s", COGS_PREFIX, ext)

        if self.settings.sync_guild_id is not None:
            guild = discord.Object(id=self.settings.sync_guild_id)
            self.tree.copy_global_to(guild=guild)
            synced = await self.tree.sync(guild=guild)
            logger.info("Synced %d slash command(s) to guild %d", len(synced), self.settings.sync_guild_id)
        else:
            synced = await self.tree.sync()
            logger.info("Synced %d global slash command(s)", len(synced))

    async def on_ready(self) -> None:
        if self.user is not None:
            logger.info(
                "Logged in as %s (ID: %s) | Tools loaded: %s",
                self.user,
                self.user.id,
                ", ".join(self.tool_registry.tool_names),
            )

    async def close(self) -> None:
        await self.ingestion.stop()
        await self.agent.close()
        await self.embedder.close()
        await self.vector_store.close()
        await self.db.close()
        await super().close()


def create_bot(cfg: Settings = settings) -> Devikarge:
    intents = discord.Intents.default()
    intents.message_content = True
    bot = Devikarge(cfg, command_prefix=cfg.command_prefix, intents=intents)

    @bot.command()
    @commands.is_owner()
    async def reload(ctx: commands.Context, ext: str = "general") -> None:
        await bot.reload_extension(f"{COGS_PREFIX}.{ext}")
        await ctx.send(f"Reloaded `{COGS_PREFIX}.{ext}`")

    @bot.command()
    @commands.is_owner()
    async def sync_commands(ctx: commands.Context, scope: str = "guild") -> None:
        if scope == "global" or ctx.guild is None:
            synced = await bot.tree.sync()
            await ctx.send(f"Synced {len(synced)} global slash command(s).")
        else:
            bot.tree.copy_global_to(guild=ctx.guild)
            synced = await bot.tree.sync(guild=ctx.guild)
            await ctx.send(f"Synced {len(synced)} slash command(s) to `{ctx.guild.name}`.")

    return bot


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    if not settings.discord_token:
        raise RuntimeError("DISCORD_TOKEN is not set in bot/.env or .env")
    bot = create_bot(settings)
    bot.run(settings.discord_token)


if __name__ == "__main__":
    main()
