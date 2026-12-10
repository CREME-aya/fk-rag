"""Bearer token -> client, with an optional source IP allowlist."""
import hashlib
import hmac
import re

from fastapi import HTTPException

from app.service import Actor


def clean_model(value: str | None) -> str:
    value = re.sub(r"[^\w.:/@+-]", "", value or "")[:64]
    return value or "unknown"


class Auth:
    def __init__(self, clients):
        self.clients = clients

    def actor(self, authorization: str | None, model: str | None, host: str) -> Actor:
        scheme, _, token = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise HTTPException(401, "トークンが必要です")
        digest = hashlib.sha256(token.encode()).hexdigest()
        client = next((c for key, c in self.clients.items() if hmac.compare_digest(key, digest)), None)
        if client is None:
            raise HTTPException(401, "トークンが正しくありません")
        if client.allowed_ips and host not in client.allowed_ips:
            raise HTTPException(403, "この接続元からは利用できません")
        return Actor(client, clean_model(model))
