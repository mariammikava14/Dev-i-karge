import discord
from discord.ext import commands

try:
    from .config import settings
except ImportError:
    from config import settings

COGS_PREFIX = f"{__package__}.cogs" if __package__ else "cogs"
INITIAL_EXTENSIONS = ("general",)


class Devikarge(commands.Bot):
    async def setup_hook(self) -> None:
        for ext in INITIAL_EXTENSIONS:
            await self.load_extension(f"{COGS_PREFIX}.{ext}")


def create_bot() -> Devikarge:
    intents = discord.Intents.default()
    intents.message_content = True
    bot = Devikarge(command_prefix=settings.command_prefix, intents=intents)

    @bot.command()
    @commands.is_owner()
    async def reload(ctx: commands.Context, ext: str = "general") -> None:
        await bot.reload_extension(f"{COGS_PREFIX}.{ext}")
        await ctx.send(f"Reloaded `{COGS_PREFIX}.{ext}`")

    return bot


def main() -> None:
    if not settings.discord_token:
        raise RuntimeError("DISCORD_TOKEN is not set in bot/.env or .env")
    bot = create_bot()
    bot.run(settings.discord_token)


if __name__ == "__main__":
    main()

