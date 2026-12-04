"""Independent local-demo bearer credentials and server-owned identity mapping."""

import hashlib
import hmac
import json
import os
from dataclasses import dataclass, field

from creditaudit.api.schemas import Principal


class ServiceError(Exception):
    def __init__(self, status: int, code: str):
        self.status, self.code = status, code
        super().__init__(code)


@dataclass(repr=False)
class Credentials:
    entries: list[tuple[bytes, Principal]] = field(repr=False)

    @classmethod
    def from_mapping(cls, mapping: dict) -> "Credentials":
        if not isinstance(mapping, dict) or not 2 <= len(mapping) <= 20:
            raise ValueError("Provision distinct viewer and reviewer credentials")
        entries = []
        subjects = set()
        for token, raw in mapping.items():
            if (
                not isinstance(token, str)
                or not 32 <= len(token) <= 256
                or not token.isascii()
                or not token.isprintable()
                or any(c.isspace() for c in token)
                or len(set(token)) < 16
            ):
                raise ValueError(
                    "Tokens must be independently generated ASCII secrets (32–256 chars)"
                )
            principal = Principal.model_validate(raw)
            if principal.subject in subjects:
                raise ValueError("Duplicate subject")
            subjects.add(principal.subject)
            entries.append((hashlib.sha256(token.encode()).digest(), principal))
        if sum(p.role == "reviewer" for _, p in entries) != 1:
            raise ValueError("This local demo requires exactly one designated reviewer")
        return cls(entries)

    @classmethod
    def from_env(cls) -> "Credentials":
        try:
            return cls.from_mapping(json.loads(os.environ["CREDITAUDIT_TOKENS"]))
        except Exception:
            raise ValueError("Invalid or missing local-demo credential configuration") from None

    @property
    def reviewer(self) -> str:
        return next(p.subject for _, p in self.entries if p.role == "reviewer")

    def authenticate(self, authorization: str | None) -> Principal:
        if not authorization or not authorization.startswith("Bearer "):
            raise ServiceError(401, "AUTH_REQUIRED")
        token = authorization[7:]
        if not 32 <= len(token) <= 256:
            raise ServiceError(401, "INVALID_CREDENTIALS")
        digest = hashlib.sha256(token.encode()).digest()
        match = None
        for stored, principal in self.entries:
            if hmac.compare_digest(stored, digest):
                match = principal
        if match is None:
            raise ServiceError(401, "INVALID_CREDENTIALS")
        return match
