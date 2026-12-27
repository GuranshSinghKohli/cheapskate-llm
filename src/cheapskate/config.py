"""Loads and checks config/gateway.yaml."""

from pathlib import Path
from typing import Annotated, Self

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    StringConstraints,
    model_validator,
)

# Tenant names become folder names for recordings, so allow only safe characters.
TenantName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]*$")]
KeyHash = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


def must_be_local(url: HttpUrl) -> HttpUrl:
    """The mock is free. Anything beyond this machine might not be."""
    if url.host not in ("127.0.0.1", "localhost"):
        raise ValueError("the mock provider must run on this machine")
    return url


LocalUrl = Annotated[HttpUrl, AfterValidator(must_be_local)]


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
    mock_url: LocalUrl
    timeouts: Timeouts = Timeouts()
    retries: Retries = Retries()
    circuit_breaker: CircuitBreakerSettings = CircuitBreakerSettings()
    # Off by default, because a different model could give worse answers.
    fallback_model: str | None = Field(default=None, min_length=1)
    tenants: dict[TenantName, Tenant] = Field(min_length=1)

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
