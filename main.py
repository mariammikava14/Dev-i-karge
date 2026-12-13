import os
from dotenv import load_dotenv
import discord
from discord.ext import commands

load_dotenv()

class Devikarge(commands.Bot):
    async def setup_hook(self):
        await self.load_extension("cogs.general")

intents = discord.Intents.default()
intents.message_content = True
bot = Devikarge(command_prefix="!", intents=intents)

@bot.command()
@commands.is_owner()
async def reload(ctx: commands.Context, ext: str = "general"):
    await bot.reload_extension(f"cogs.{ext}")
    await ctx.send(f"Reloaded `cogs.{ext}`")

  
bot.run(os.environ["DISCORD_TOKEN"])