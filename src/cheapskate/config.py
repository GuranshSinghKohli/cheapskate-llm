"""Loads and checks config/gateway.yaml, and reads secrets from .env."""

from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    SecretStr,
    StringConstraints,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

# Tenant names become folder names for recordings, so allow only safe characters.
TenantName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]*$")]
KeyHash = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


def must_be_local(url: HttpUrl) -> HttpUrl:
    """The mock is free. Anything beyond this machine might not be."""
    if url.host not in ("127.0.0.1", "localhost"):
        raise ValueError("the mock provider must run on this machine")
    return url


LocalUrl = Annotated[HttpUrl, AfterValidator(must_be_local)]


class Secrets(BaseSettings):
    """Read from environment variables, or from .env."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    postgres_password: SecretStr = SecretStr("cheapskate")
    openrouter_api_key: SecretStr = SecretStr("")


class StrictModel(BaseModel):
    """Rejects misspelled settings.

    Hides values in error messages, in case someone pastes a real key where a hash belongs.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class Tenant(StrictModel):
    key_hashes: list[KeyHash] = Field(min_length=1)


class Timeouts(StrictModel):
    connect_seconds: float = Field(default=5, gt=0)
    # The longest silence allowed while waiting for data.
    idle_seconds: float = Field(default=60, gt=0)
    # The whole request, including retries and streaming.
    total_seconds: float = Field(default=300, gt=0)


class Retries(StrictModel):
    max_retries: int = Field(default=2, ge=0, le=5)
    base_delay_seconds: float = Field(default=0.5, ge=0)
    max_delay_seconds: float = Field(default=8, ge=0)


class CircuitBreakerSettings(StrictModel):
    failure_threshold: int = Field(default=5, ge=1)  # Failures in a row.
    open_seconds: float = Field(default=30, gt=0)


class Settings(StrictModel):
    # "openrouter" costs real money, so it has to be chosen on purpose.
    upstream: Literal["mock", "openrouter"] = "mock"
    mock_url: LocalUrl
    # Live calls stop once they have cost this much. Doesn't apply to the mock.
    run_spend_cap_usd: Decimal = Field(default=Decimal("1.50"), ge=0)
    # "record" saves each new answer and reuses saved ones. "replay" uses only saved ones.
    recordings: Literal["record", "replay"] | None = None
    timeouts: Timeouts = Timeouts()
    retries: Retries = Retries()
    circuit_breaker: CircuitBreakerSettings = CircuitBreakerSettings()
    # Off by default, because a different model could give worse answers.
    fallback_model: str | None = Field(default=None, min_length=1)
    tenants: dict[TenantName, Tenant] = Field(min_length=1)

    @model_validator(mode="after")
    def recordings_come_from_the_requested_model(self) -> Self:
        if self.recordings == "record" and self.fallback_model is not None:
            raise ValueError("turn off fallback_model while recording")
        return self

    @model_validator(mode="after")
    def each_key_belongs_to_one_tenant(self) -> Self:
        owners: dict[str, str] = {}
        for name, tenant in self.tenants.items():
            for key_hash in tenant.key_hashes:
                if key_hash in owners:
                    raise ValueError(f"tenants {owners[key_hash]!r} and {name!r} share a key")
                owners[key_hash] = name
        return self


def load_settings(path: Path) -> Settings:
    return Settings.model_validate(yaml.safe_load(path.read_text()))
