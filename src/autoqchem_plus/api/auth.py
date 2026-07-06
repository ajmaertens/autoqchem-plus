"""Users + auth for Auto-QChem+ (stdlib only -- no passlib/pyjwt).

Passwords are PBKDF2-HMAC-SHA256 with a per-user salt; sessions are opaque bearer
tokens. Public reads stay open; project write/ownership is gated on a logged-in
user (see app.py). Swap ``UserStore`` for a DB-backed one without touching callers.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass, field
from typing import Dict, Optional

_PBKDF2_ROUNDS = 200_000


def hash_password(password: str, salt: Optional[str] = None) -> "tuple[str, str]":
    salt = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), _PBKDF2_ROUNDS)
    return salt, dk.hex()


def verify_password(password: str, salt: str, expected_hex: str) -> bool:
    _, got = hash_password(password, salt)
    return hmac.compare_digest(got, expected_hex)


@dataclass
class _User:
    username: str
    salt: str
    pw_hash: str
    is_admin: bool = False


@dataclass
class UserStore:
    _users: Dict[str, _User] = field(default_factory=dict)
    _tokens: Dict[str, str] = field(default_factory=dict)   # token -> username

    def register(self, username: str, password: str, is_admin: bool = False) -> str:
        username = username.strip()
        if not username or not password:
            raise ValueError("username and password are required")
        if username in self._users:
            raise ValueError(f"username {username!r} is taken")
        salt, pw_hash = hash_password(password)
        self._users[username] = _User(username, salt, pw_hash, is_admin=is_admin)
        return self.issue_token(username)

    def is_admin(self, username: Optional[str]) -> bool:
        user = self._users.get(username) if username else None
        return bool(user and user.is_admin)

    def set_admin(self, username: str, is_admin: bool = True) -> None:
        if username in self._users:
            self._users[username].is_admin = is_admin

    def authenticate(self, username: str, password: str) -> str:
        user = self._users.get(username)
        if user is None or not verify_password(password, user.salt, user.pw_hash):
            raise ValueError("invalid username or password")
        return self.issue_token(username)

    def issue_token(self, username: str) -> str:
        token = secrets.token_urlsafe(32)
        self._tokens[token] = username
        return token

    def user_for_token(self, token: Optional[str]) -> Optional[str]:
        return self._tokens.get(token) if token else None

    def exists(self, username: str) -> bool:
        return username in self._users

    def dump(self) -> dict:
        """Serialize users + sessions for durable persistence."""
        return {"users": {u: {"salt": v.salt, "pw_hash": v.pw_hash, "is_admin": v.is_admin}
                          for u, v in self._users.items()},
                "tokens": dict(self._tokens)}

    def load(self, data: dict) -> None:
        for u, d in (data.get("users") or {}).items():
            self._users[u] = _User(u, d["salt"], d["pw_hash"], is_admin=d.get("is_admin", False))
        self._tokens.update(data.get("tokens") or {})
