from pathlib import Path

import pytest
from pydantic import ValidationError

from cheapskate.config import load_settings

HASH_A = "a" * 64
HASH_B = "b" * 64
REPO_ROOT = Path(__file__).parent.parent


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "gateway.yaml"
    path.write_text(text)
    return path


def test_loads_tenants(tmp_path: Path) -> None:
    text = f"tenants:\n  a: {{key_hashes: ['{HASH_A}']}}\n  b: {{key_hashes: ['{HASH_B}']}}\n"

    settings = load_settings(write(tmp_path, text))

    assert settings.tenants["a"].key_hashes == [HASH_A]
    assert settings.tenants["b"].key_hashes == [HASH_B]


def test_committed_config_is_valid() -> None:
    assert "demo" in load_settings(REPO_ROOT / "config" / "gateway.yaml").tenants


@pytest.mark.parametrize(
    "text",
    [
        "",
        "tenants: {}",
        "tenants: {demo: {key_hashes: []}}",
        f"tenants: {{demo: {{key_hashs: ['{HASH_A}']}}}}",
        f"tenants: {{../escape: {{key_hashes: ['{HASH_A}']}}}}",
    ],
    ids=["empty file", "no tenants", "no keys", "misspelled setting", "unsafe tenant name"],
)
def test_bad_config_is_rejected(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValidationError):
        load_settings(write(tmp_path, text))


def test_two_tenants_cannot_share_a_key(tmp_path: Path) -> None:
    text = f"tenants:\n  a: {{key_hashes: ['{HASH_A}']}}\n  b: {{key_hashes: ['{HASH_A}']}}\n"

    with pytest.raises(ValidationError, match="share a key"):
        load_settings(write(tmp_path, text))


def test_real_key_pasted_by_mistake_is_rejected_without_being_shown(tmp_path: Path) -> None:
    text = "tenants: {demo: {key_hashes: [cheapskate-my-real-key]}}"

    with pytest.raises(ValidationError) as caught:
        load_settings(write(tmp_path, text))

    assert "my-real-key" not in str(caught.value)
