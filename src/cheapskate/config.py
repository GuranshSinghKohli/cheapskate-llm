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


class Settings(StrictModel):
    mock_url: LocalUrl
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
