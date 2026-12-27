from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from cheapskate.config import load_settings

HASH_A = "a" * 64
HASH_B = "b" * 64
REPO_ROOT = Path(__file__).parent.parent
MOCK_URL = "mock_url: http://127.0.0.1:9100/v1\n"


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "gateway.yaml"
    path.write_text(text and MOCK_URL + text)
    return path


def test_loads_tenants(tmp_path: Path) -> None:
    text = f"tenants:\n  a: {{key_hashes: ['{HASH_A}']}}\n  b: {{key_hashes: ['{HASH_B}']}}\n"

    settings = load_settings(write(tmp_path, text))

    assert settings.tenants["a"].key_hashes == [HASH_A]
    assert settings.tenants["b"].key_hashes == [HASH_B]


def test_committed_config_uses_the_free_mock_and_a_cap() -> None:
    settings = load_settings(REPO_ROOT / "config" / "gateway.yaml")

    assert "demo" in settings.tenants
    assert settings.upstream == "mock"
    assert settings.run_spend_cap_usd == Decimal("1.50")
    assert settings.recordings is None


def test_recording_a_fallback_answer_is_not_allowed(tmp_path: Path) -> None:
    text = f"""
recordings: record
fallback_model: other/model
tenants: {{a: {{key_hashes: ['{HASH_A}']}}}}
"""
    with pytest.raises(ValidationError, match="turn off fallback_model"):
        load_settings(write(tmp_path, text))


def test_mock_and_a_cap_are_the_defaults(tmp_path: Path) -> None:
    settings = load_settings(write(tmp_path, f"tenants: {{a: {{key_hashes: ['{HASH_A}']}}}}"))

    assert settings.upstream == "mock"
    assert settings.run_spend_cap_usd == Decimal("1.50")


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


@pytest.mark.parametrize(
    "url", ["https://openrouter.ai/api/v1", "http://127.0.0.1.example.com/v1", "not a url"]
)
def test_upstream_must_be_on_this_machine(tmp_path: Path, url: str) -> None:
    path = tmp_path / "gateway.yaml"
    path.write_text(f"mock_url: {url}\ntenants: {{demo: {{key_hashes: ['{HASH_A}']}}}}\n")

    with pytest.raises(ValidationError, match="mock_url"):
        load_settings(path)


def test_real_key_pasted_by_mistake_is_rejected_without_being_shown(tmp_path: Path) -> None:
    text = "tenants: {demo: {key_hashes: [cheapskate-my-real-key]}}"

    with pytest.raises(ValidationError) as caught:
        load_settings(write(tmp_path, text))

    assert "my-real-key" not in str(caught.value)
