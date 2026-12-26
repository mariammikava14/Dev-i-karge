from __future__ import annotations

import logging
from typing import Any

import discord
from discord import app_commands
from discord.ext import commands

try:
    from ..services.embedder import EmbedAPIError
    from ..services.ingestion import AttachmentInput
except ImportError:
    from services.embedder import EmbedAPIError
    from services.ingestion import AttachmentInput

logger = logging.getLogger(__name__)


def _readable_channel_ids(guild: discord.Guild, member: discord.Member) -> list[int]:
    allowed: list[int] = []
    for channel in guild.text_channels:
        perms = channel.permissions_for(member)
        if perms.view_channel and perms.read_message_history:
            allowed.append(channel.id)
    for thread in guild.threads:
        perms = thread.permissions_for(member)
        if perms.view_channel and perms.read_message_history:
            allowed.append(thread.id)
    return allowed


class IndexerCog(commands.Cog):
    """Automatically indexes uploaded Discord files and exposes /sync and /stats commands."""

    def __init__(self, bot: Any) -> None:
        self.bot = bot

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot or message.guild is None:
            return
        if not message.attachments:
            return

        enqueued = 0
        for attachment in message.attachments:
            item = AttachmentInput.from_discord(message, attachment)
            if await self.bot.ingestion.enqueue(item):
                enqueued += 1

        if enqueued > 0:
            try:
                await self.bot.db.update_channel_sync(
                    message.channel.id,
                    message.guild.id,
                    message.id,
                )
            except Exception as exc:
                logger.debug("Failed to update channel_sync for message %s: %s", message.id, exc)

    @commands.Cog.listener()
    async def on_raw_message_delete(self, payload: discord.RawMessageDeleteEvent) -> None:
        if payload.guild_id is None:
            return
        removed = await self.bot.ingestion.delete_messages([payload.message_id])
        if removed:
            logger.info("Removed %d indexed attachment(s) for deleted message %s.", removed, payload.message_id)

    @commands.Cog.listener()
    async def on_raw_bulk_message_delete(
        self,
        payload: discord.RawBulkMessageDeleteEvent,
    ) -> None:
        if payload.guild_id is None or not payload.message_ids:
            return
        removed = await self.bot.ingestion.delete_messages(list(payload.message_ids))
        if removed:
            logger.info(
                "Removed %d indexed attachment(s) from bulk delete (%d messages).",
                removed,
                len(payload.message_ids),
            )

    @app_commands.command(
        name="sync",
        description="Index historical files from a channel or all readable channels in this server",
    )
    @app_commands.guild_only()
    @app_commands.checks.has_permissions(manage_messages=True)
    @app_commands.describe(
        channel="Specific text channel to scan (defaults to current channel)",
        limit="Maximum recent messages to scan per channel (10-2000)",
        all_channels="Scan every text channel the bot can read in this server",
        force_rescan="Ignore previous sync checkpoints and re-index existing files",
    )
    async def sync_history(
        self,
        interaction: discord.Interaction,
        channel: discord.TextChannel | None = None,
        limit: app_commands.Range[int, 10, 2000] = 300,
        all_channels: bool = False,
        force_rescan: bool = False,
    ) -> None:
        if interaction.guild is None:
            await interaction.response.send_message(
                "This command can only be used inside a server.",
                ephemeral=True,
            )
            return

        await interaction.response.defer(thinking=True)

        me = interaction.guild.me
        if all_channels:
            targets = [
                ch
                for ch in interaction.guild.text_channels
                if me is not None
                and ch.permissions_for(me).view_channel
                and ch.permissions_for(me).read_message_history
            ]
        else:
            target = channel or interaction.channel
            if not isinstance(target, (discord.TextChannel, discord.Thread)):
                await interaction.followup.send(
                    "Please run `/sync` inside a text channel or select a text channel.",
                    ephemeral=True,
                )
                return
            if me is not None:
                perms = target.permissions_for(me)
                if not (perms.view_channel and perms.read_message_history):
                    await interaction.followup.send(
                        f"I don't have permission to read message history in {target.mention}.",
                        ephemeral=True,
                    )
                    return
            targets = [target]

        counts = {
            "channels": 0,
            "messages": 0,
            "indexed": 0,
            "skipped": 0,
            "unsupported": 0,
            "failed": 0,
            "chunks": 0,
        }
        sample_error: str | None = None

        for ch in targets:
            counts["channels"] += 1
            after_obj: discord.Object | None = None
            if not force_rescan:
                last_id = await self.bot.db.get_channel_sync(ch.id)
                if last_id is not None:
                    after_obj = discord.Object(id=last_id)

            newest_id: int | None = None
            try:
                async for msg in ch.history(limit=limit, after=after_obj, oldest_first=False):
                    counts["messages"] += 1
                    if newest_id is None or msg.id > newest_id:
                        newest_id = msg.id
                    if msg.author.bot or not msg.attachments:
                        continue
                    for attachment in msg.attachments:
                        item = AttachmentInput.from_discord(msg, attachment)
                        res = await self.bot.ingestion.ingest_attachment(item, force=force_rescan)
                        if res.status in counts:
                            counts[res.status] += 1
                        counts["chunks"] += res.chunks_count
                        if res.status == "failed" and sample_error is None and res.error:
                            sample_error = f"`{res.filename}`: {res.error}"
            except discord.Forbidden:
                logger.warning("Skipping channel %s due to missing read permissions.", ch.id)
                continue
            except discord.HTTPException as exc:
                logger.warning("Discord HTTP error while scanning channel %s: %s", ch.id, exc)
                continue

            if newest_id is not None:
                await self.bot.db.update_channel_sync(ch.id, interaction.guild.id, newest_id)

        embed = discord.Embed(
            title="File Sync Complete",
            color=discord.Color.green() if counts["failed"] == 0 else discord.Color.orange(),
        )
        embed.add_field(name="Channels Scanned", value=str(counts["channels"]), inline=True)
        embed.add_field(name="Messages Checked", value=str(counts["messages"]), inline=True)
        embed.add_field(name="Indexed", value=f"{counts['indexed']} ({counts['chunks']} chunks)", inline=True)
        embed.add_field(name="Skipped", value=str(counts["skipped"]), inline=True)
        embed.add_field(name="Unsupported", value=str(counts["unsupported"]), inline=True)
        embed.add_field(name="Failed", value=str(counts["failed"]), inline=True)

        if sample_error:
            embed.add_field(name="Sample Error", value=sample_error[:500], inline=False)

        await interaction.followup.send(embed=embed)

    @sync_history.error
    async def sync_history_error(
        self,
        interaction: discord.Interaction,
        error: app_commands.AppCommandError,
    ) -> None:
        if isinstance(error, app_commands.MissingPermissions):
            msg = "You need the **Manage Messages** permission to run `/sync`."
        else:
            msg = f"Sync error: {error}"

        if interaction.response.is_done():
            await interaction.followup.send(msg, ephemeral=True)
        else:
            await interaction.response.send_message(msg, ephemeral=True)

    @app_commands.command(
        name="stats",
        description="Show indexed file statistics and embedding API health",
    )
    @app_commands.guild_only()
    async def show_stats(self, interaction: discord.Interaction) -> None:
        if interaction.guild is None or not isinstance(interaction.user, discord.Member):
            await interaction.response.send_message(
                "This command can only be used inside a server.",
                ephemeral=True,
            )
            return

        await interaction.response.defer(thinking=True)

        allowed = _readable_channel_ids(interaction.guild, interaction.user)
        stats = await self.bot.db.get_stats(interaction.guild.id, allowed_channel_ids=allowed)

        embed = discord.Embed(
            title=f"RAG Index Stats — {interaction.guild.name}",
            color=discord.Color.blurple(),
        )
        embed.add_field(name="Indexed Files", value=str(stats.indexed_files), inline=True)
        embed.add_field(name="Total Chunks", value=str(stats.total_chunks), inline=True)
        embed.add_field(
            name="Queue / In-Flight",
            value=f"{self.bot.ingestion.queue_size} / {self.bot.ingestion.in_flight_count}",
            inline=True,
        )
        embed.add_field(
            name="Unsupported / Failed",
            value=f"{stats.unsupported_files} / {stats.failed_files}",
            inline=True,
        )

        if stats.by_extension:
            ext_text = ", ".join(
                f"`.{ext}` ({cnt})" for ext, cnt in list(stats.by_extension.items())[:8]
            )
            embed.add_field(name="Formats", value=ext_text, inline=False)

        if stats.top_channels:
            ch_text = ", ".join(
                f"#{ch['channel_name']} ({ch['count']})" for ch in stats.top_channels[:5]
            )
            embed.add_field(name="Top Channels", value=ch_text, inline=False)

        try:
            health = await self.bot.embedder.health()
            device_info = health.gpu or health.device
            api_status = f"Online (`{health.model}` on `{device_info}`, {health.dimensions}d)"
        except EmbedAPIError as exc:
            api_status = f"Offline / unreachable ({str(exc)[:140]})"
        except Exception as exc:
            api_status = f"Unavailable ({type(exc).__name__})"

        embed.add_field(name="Embedding API", value=api_status, inline=False)
        await interaction.followup.send(embed=embed)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(IndexerCog(bot))
