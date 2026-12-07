"""Private Discord delivery: direct messages to ONE user id, nothing else.

Uses the REST API with a bot token, so the nightly job needs no gateway
connection. The recipient is fixed by DISCORD_USER_ID; there is no channel
or server posting path at all.
"""
from __future__ import annotations

import os

API = "https://discord.com/api/v10"


class DiscordDM:  # pragma: no cover - network
    def __init__(self, token: str | None = None, user_id: str | None = None):
        self.token = token or os.getenv("DISCORD_BOT_TOKEN")
        self.user_id = user_id or os.getenv("DISCORD_USER_ID")
        if not (self.token and self.user_id):
            raise RuntimeError("set DISCORD_BOT_TOKEN and DISCORD_USER_ID in .env")
        self._channel = None

    def _post(self, path: str, body: dict) -> dict:
        import requests
        r = requests.post(f"{API}{path}", json=body, timeout=15,
                          headers={"Authorization": f"Bot {self.token}"})
        r.raise_for_status()
        return r.json()

    def __call__(self, text: str) -> None:
        if self._channel is None:
            self._channel = self._post("/users/@me/channels", {"recipient_id": self.user_id})["id"]
        self._post(f"/channels/{self._channel}/messages",
                   {"content": text[:2000], "allowed_mentions": {"parse": []}})


def from_env():
    """DiscordDM when configured, else None."""
    if os.getenv("DISCORD_BOT_TOKEN") and os.getenv("DISCORD_USER_ID"):
        return DiscordDM()
    return None
