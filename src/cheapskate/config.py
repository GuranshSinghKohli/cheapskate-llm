"""Loads and checks config/gateway.yaml."""

from pathlib import Path
from typing import Annotated, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

# Tenant names become folder names for recordings, so allow only safe characters.
TenantName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]*$")]
KeyHash = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class StrictModel(BaseModel):
    """Rejects misspelled settings.

    Hides values in error messages, in case someone pastes a real key where a hash belongs.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class Tenant(StrictModel):
    key_hashes: list[KeyHash] = Field(min_length=1)


class Settings(StrictModel):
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
