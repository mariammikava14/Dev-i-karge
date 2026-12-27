from __future__ import annotations

import logging
import re
from typing import Any

import discord
from discord import app_commands
from discord.ext import commands

try:
    from ..services.agent import AgentError, AgentResponse
    from ..services.embedder import EmbedAPIError
    from ..services.retriever import SearchContext
    from ..services.vector_store import VectorStoreError
except ImportError:
    from services.agent import AgentError, AgentResponse
    from services.embedder import EmbedAPIError
    from services.retriever import SearchContext
    from services.vector_store import VectorStoreError

logger = logging.getLogger(__name__)

_EMBED_DESC_LIMIT = 3900


def build_search_context(
    guild: discord.Guild,
    member: discord.Member,
    current_channel_id: int,
) -> SearchContext:
    allowed: list[int] = []
    seen: set[int] = set()

    for channel in guild.text_channels:
        perms = channel.permissions_for(member)
        if perms.view_channel and perms.read_message_history and channel.id not in seen:
            seen.add(channel.id)
            allowed.append(channel.id)

    for thread in guild.threads:
        perms = thread.permissions_for(member)
        if perms.view_channel and perms.read_message_history and thread.id not in seen:
            seen.add(thread.id)
            allowed.append(thread.id)

    return SearchContext(
        guild_id=guild.id,
        user_id=member.id,
        user_name=member.display_name or member.name,
        current_channel_id=current_channel_id,
        allowed_channel_ids=tuple(allowed),
        guild=guild,
    )


def _split_long_text(text: str, limit: int = _EMBED_DESC_LIMIT) -> list[str]:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return [cleaned]
    chunks: list[str] = []
    remaining = cleaned
    while len(remaining) > limit:
        cut = remaining.rfind("\n\n", 0, limit)
        if cut < limit // 2:
            cut = remaining.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = remaining.rfind(" ", 0, limit)
        if cut < limit // 2:
            cut = limit
        chunks.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


def _format_sources_field(response: AgentResponse) -> str:
    lines: list[str] = []
    total_len = 0
    for src in response.sources[:6]:
        page_str = f" (p. {src.page_number})" if src.page_number is not None else ""
        line = f"• [{src.filename}{page_str}]({src.jump_url}) — `#{src.channel_name}` · {src.author_name}"
        if total_len + len(line) + 1 > 1000:
            break
        lines.append(line)
        total_len += len(line) + 1
    return "\n".join(lines)


def build_agent_embeds(question: str, response: AgentResponse) -> list[discord.Embed]:
    parts = _split_long_text(response.answer)
    embeds: list[discord.Embed] = []
    title = question.strip()
    if len(title) > 200:
        title = title[:197] + "..."

    for idx, part in enumerate(parts):
        embed = discord.Embed(
            title=title if idx == 0 else f"{title[:180]} (cont.)",
            description=part,
            color=discord.Color.blurple(),
        )
        embeds.append(embed)

    last_embed = embeds[-1]
    sources_text = _format_sources_field(response)
    if sources_text:
        last_embed.add_field(name="Sources", value=sources_text, inline=False)

    if response.tools_used:
        tool_chain = " -> ".join(response.tools_used[:8])
        last_embed.set_footer(text=f"Tools: {tool_chain} ({response.steps} step{'s' if response.steps != 1 else ''})")
    else:
        last_embed.set_footer(text=f"Direct response ({response.steps} step{'s' if response.steps != 1 else ''})")

    return embeds[:4]


def _format_file_size(size_bytes: int | None) -> str:
    if not size_bytes:
        return "?"
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


class SearchCog(commands.Cog):
    """User-facing slash commands (/ask, /search, /files) and @mention AI agent chat."""

    def __init__(self, bot: Any) -> None:
        self.bot = bot

    @app_commands.command(
        name="ask",
        description="Ask the AI agent a question about files and discussions in this server",
    )
    @app_commands.guild_only()
    @app_commands.describe(
        question="Your question in Georgian, English, or any supported language",
        channel="Optional channel to prioritize or filter by",
        author="Optional uploader to filter by",
        file_type="Optional file extension (e.g. pdf, docx, pptx, py, txt)",
    )
    async def ask_agent(
        self,
        interaction: discord.Interaction,
        question: str,
        channel: discord.TextChannel | None = None,
        author: discord.Member | None = None,
        file_type: str | None = None,
    ) -> None:
        if interaction.guild is None or not isinstance(interaction.user, discord.Member):
            await interaction.response.send_message(
                "This command can only be used inside a server.",
                ephemeral=True,
            )
            return

        await interaction.response.defer(thinking=True)

        ctx = build_search_context(
            interaction.guild,
            interaction.user,
            interaction.channel_id or 0,
        )

        hints: list[str] = []
        if channel is not None:
            hints.append(f"channel_name='{channel.name}'")
        if author is not None:
            hints.append(f"author_name='{author.display_name}'")
        if file_type:
            hints.append(f"file_ext='{file_type.strip().lstrip('.').lower()}'")
        filter_hint = ", ".join(hints) if hints else None

        try:
            response = await self.bot.agent.answer(question, ctx, filter_hint=filter_hint)
        except AgentError as exc:
            embed = discord.Embed(
                title="AI Agent Unavailable",
                description=str(exc),
                color=discord.Color.red(),
            )
            await interaction.followup.send(embed=embed)
            return
        except Exception as exc:
            logger.exception("Unhandled error in /ask")
            embed = discord.Embed(
                title="Unexpected Error",
                description=f"Something went wrong while answering your question ({type(exc).__name__}).",
                color=discord.Color.red(),
            )
            await interaction.followup.send(embed=embed)
            return

        embeds = build_agent_embeds(question, response)
        await interaction.followup.send(embeds=embeds)

    @app_commands.command(
        name="search",
        description="Fast semantic search across indexed files (direct RAG without LLM latency)",
    )
    @app_commands.guild_only()
    @app_commands.describe(
        query="What you are looking for inside uploaded files",
        channel="Optional channel filter",
        author="Optional uploader filter",
        file_type="Optional file extension (e.g. pdf, docx, pptx)",
        limit="Number of excerpts to return (1-10, default 5)",
    )
    async def direct_search(
        self,
        interaction: discord.Interaction,
        query: str,
        channel: discord.TextChannel | None = None,
        author: discord.Member | None = None,
        file_type: str | None = None,
        limit: app_commands.Range[int, 1, 10] = 5,
    ) -> None:
        if interaction.guild is None or not isinstance(interaction.user, discord.Member):
            await interaction.response.send_message(
                "This command can only be used inside a server.",
                ephemeral=True,
            )
            return

        await interaction.response.defer(thinking=True)

        ctx = build_search_context(
            interaction.guild,
            interaction.user,
            interaction.channel_id or 0,
        )

        try:
            hits = await self.bot.retriever.search_chunks(
                ctx,
                query,
                channel_id=channel.id if channel else None,
                author_id=author.id if author else None,
                file_ext=file_type,
                limit=limit,
            )
        except (EmbedAPIError, VectorStoreError) as exc:
            embed = discord.Embed(
                title="Semantic Search Unavailable",
                description=f"{exc}\n\nTip: you can still browse files with `/files` or ask with `/ask`.",
                color=discord.Color.orange(),
            )
            await interaction.followup.send(embed=embed)
            return

        if not hits:
            await interaction.followup.send(
                embed=discord.Embed(
                    title=f"No matches for: {query[:180]}",
                    description="No relevant excerpts were found in channels you have access to.",
                    color=discord.Color.light_grey(),
                )
            )
            return

        embed = discord.Embed(
            title=f"Search Results: {query[:180]}",
            color=discord.Color.teal(),
        )
        for idx, hit in enumerate(hits, start=1):
            page_part = f" · p. {hit.page_number}" if hit.page_number is not None else ""
            snippet = hit.content.replace("\n", " ").strip()
            if len(snippet) > 260:
                snippet = snippet[:257] + "..."
            score_pct = int(round(hit.score * 100))
            field_name = f"{idx}. {hit.filename}{page_part} ({score_pct}%)"
            field_val = (
                f"{snippet}\n"
                f"[Jump to message]({hit.jump_url}) · `#{hit.channel_name or 'unknown'}` · {hit.author_name or 'unknown'}"
            )
            embed.add_field(name=field_name[:256], value=field_val[:1024], inline=False)

        await interaction.followup.send(embed=embed)

    @app_commands.command(
        name="files",
        description="Browse recently indexed files uploaded in readable channels",
    )
    @app_commands.guild_only()
    @app_commands.describe(
        channel="Optional channel filter",
        author="Optional uploader filter",
        file_type="Optional file extension (e.g. pdf, docx, pptx)",
        name="Optional substring to match in filename",
        limit="Maximum files to show (1-20, default 10)",
    )
    async def list_indexed_files(
        self,
        interaction: discord.Interaction,
        channel: discord.TextChannel | None = None,
        author: discord.Member | None = None,
        file_type: str | None = None,
        name: str | None = None,
        limit: app_commands.Range[int, 1, 20] = 10,
    ) -> None:
        if interaction.guild is None or not isinstance(interaction.user, discord.Member):
            await interaction.response.send_message(
                "This command can only be used inside a server.",
                ephemeral=True,
            )
            return

        await interaction.response.defer(thinking=True)

        ctx = build_search_context(
            interaction.guild,
            interaction.user,
            interaction.channel_id or 0,
        )

        records = await self.bot.db.list_files(
            guild_id=interaction.guild.id,
            allowed_channel_ids=ctx.allowed_channel_ids,
            channel_id=channel.id if channel else None,
            author_id=author.id if author else None,
            file_ext=file_type,
            filename_contains=name,
            status="indexed",
            limit=limit,
        )

        if not records:
            await interaction.followup.send(
                embed=discord.Embed(
                    title="Indexed Files",
                    description="No indexed files matched those filters in channels you can view.",
                    color=discord.Color.light_grey(),
                )
            )
            return

        lines: list[str] = []
        for idx, rec in enumerate(records, start=1):
            size_str = _format_file_size(rec.file_size)
            lines.append(
                f"**{idx}.** [{rec.filename}]({rec.jump_url}) (`{size_str}`) — "
                f"`#{rec.channel_name or 'unknown'}` · {rec.author_name or 'unknown'}"
            )

        embed = discord.Embed(
            title=f"Indexed Files ({len(records)})",
            description="\n".join(lines)[:_EMBED_DESC_LIMIT],
            color=discord.Color.blue(),
        )
        await interaction.followup.send(embed=embed)

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot or message.guild is None:
            return
        if self.bot.user is None:
            return

        # Ignore prefix commands so normal !commands still work cleanly
        prefix = getattr(self.bot, "command_prefix", "!")
        if isinstance(prefix, str) and message.content.startswith(prefix):
            return

        mentioned = self.bot.user in message.mentions
        replied_to_bot = False
        history: list[dict[str, str]] = []

        if message.reference and message.reference.message_id:
            ref_msg = message.reference.resolved
            if ref_msg is None:
                try:
                    ref_msg = await message.channel.fetch_message(message.reference.message_id)
                except (discord.NotFound, discord.Forbidden, discord.HTTPException):
                    ref_msg = None
            if isinstance(ref_msg, discord.Message):
                if ref_msg.author.id == self.bot.user.id:
                    replied_to_bot = True
                    prev_text = ref_msg.content.strip()
                    if not prev_text and ref_msg.embeds:
                        prev_text = (ref_msg.embeds[0].description or "").strip()
                    if prev_text:
                        history.append({"role": "assistant", "content": prev_text})
                elif mentioned and ref_msg.content.strip():
                    history.append(
                        {
                            "role": "user",
                            "content": f"[Referenced message by {ref_msg.author.display_name}]: {ref_msg.content.strip()}",
                        }
                    )

        if not mentioned and not replied_to_bot:
            return

        cleaned_question = re.sub(rf"<@!?{self.bot.user.id}>", "", message.content).strip()
        if not cleaned_question:
            await message.reply(
                "მომწერე კითხვა ფაილების შესახებ (ან გამოიყენე `/ask`, `/search`, `/files`).",
                mention_author=False,
            )
            return

        if not isinstance(message.author, discord.Member):
            return

        ctx = build_search_context(message.guild, message.author, message.channel.id)

        async with message.channel.typing():
            try:
                response = await self.bot.agent.answer(
                    cleaned_question,
                    ctx,
                    history=history or None,
                )
            except AgentError as exc:
                await message.reply(
                    embed=discord.Embed(
                        title="AI Agent Unavailable",
                        description=str(exc),
                        color=discord.Color.red(),
                    ),
                    mention_author=False,
                )
                return
            except Exception as exc:
                logger.exception("Unhandled error in @mention handler")
                await message.reply(
                    embed=discord.Embed(
                        title="Unexpected Error",
                        description=f"Failed to process request ({type(exc).__name__}).",
                        color=discord.Color.red(),
                    ),
                    mention_author=False,
                )
                return

        embeds = build_agent_embeds(cleaned_question, response)
        await message.reply(embeds=embeds, mention_author=False)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(SearchCog(bot))
