"""Turns a gateway API key into a tenant name."""

import hashlib
import secrets

from cheapskate.config import Settings
from cheapskate.errors import GatewayError


def generate_key() -> str:
    return f"cheapskate-{secrets.token_urlsafe(32)}"


def hash_key(key: str) -> str:
    """Plain SHA-256 is enough because keys are long and random, so they can't be guessed.

    Passwords would need a slow hash instead.
    """
    return hashlib.sha256(key.encode()).hexdigest()


def tenants_by_key_hash(settings: Settings) -> dict[str, str]:
    return {
        key_hash: name
        for name, tenant in settings.tenants.items()
        for key_hash in tenant.key_hashes
    }


def authenticate(authorization: str | None, tenants: dict[str, str]) -> str:
    """Return the tenant for an Authorization header, or raise a 401."""
    scheme, _, key = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not key.strip():
        raise GatewayError(
            401,
            "Missing API key. Send it as 'Authorization: Bearer <key>'.",
            type="invalid_request_error",
            code="missing_api_key",
        )
    tenant = tenants.get(hash_key(key.strip()))
    if tenant is None:
        # Never repeat the key back: it could end up in someone's logs.
        raise GatewayError(
            401, "Incorrect API key.", type="invalid_request_error", code="invalid_api_key"
        )
    return tenant
