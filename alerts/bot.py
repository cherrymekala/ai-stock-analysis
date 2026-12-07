"""DM-only Discord bot for on-demand checks, locked to DISCORD_USER_ID.

    python -m alerts.bot

Commands (in a DM to the bot): !alerts (what tonight's run would send),
!portfolio (one-line summary), !suggest (template explanation of the decision
packet). Messages in servers, and from anyone else, are ignored silently.
Rebuilt from legacy/us/discord_bot.py, minus the public channel posting.
"""
from __future__ import annotations

import os
from datetime import date


def is_owner_dm(message, owner_id: int) -> bool:
    return message.guild is None and message.author.id == owner_id


def handle(command: str, con, profile_path: str | None = None) -> str:
    from alerts import engine
    if command == "!alerts":
        prof = _profile(profile_path)
        fresh = engine.run(con, date.today(), prof, dry_run=True)["alerts"]
        return "\n\n".join(a.text() for a in fresh)[:1900] or "Nothing new today."
    if command == "!portfolio":
        from quant.portfolio import summary
        s = summary(con)
        if not s["holdings"]:
            return "No holdings imported."
        x = s["portfolio_xirr"]
        return (f"Rs {s['total_value']:,.0f} as of {s['as_of']}, XIRR "
                f"{'-' if x is None else f'{x:.1%}'}, {len(s['flags'])} flag(s).")
    if command == "!suggest":
        from policy.explain import template
        from policy.suggest import build_packet
        prof = _profile(profile_path)
        return template(build_packet(con, prof))[:1900] if prof else "No policy/user_profile.yaml yet."
    return "Commands: !alerts, !portfolio, !suggest"


def _profile(path):
    from policy import profile
    try:
        return profile.load(path)
    except FileNotFoundError:
        return None


def main():  # pragma: no cover - needs Discord
    import discord
    from dotenv import load_dotenv

    from store import db
    load_dotenv()
    owner = int(os.environ["DISCORD_USER_ID"])
    intents = discord.Intents.none()
    intents.dm_messages = True
    intents.message_content = True
    client = discord.Client(intents=intents)

    @client.event
    async def on_message(message):
        if message.author == client.user or not is_owner_dm(message, owner):
            return
        cmd = message.content.strip().split()[0].lower() if message.content.strip() else ""
        await message.channel.send(handle(cmd, db.connect()))

    client.run(os.environ["DISCORD_BOT_TOKEN"])


if __name__ == "__main__":  # pragma: no cover
    main()
