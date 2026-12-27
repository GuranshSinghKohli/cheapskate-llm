import logging
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from cheapskate.pricing import ModelPrice, PriceList, cost_of, load_prices
from cheapskate.usage import Usage

PRICES = PriceList(
    version="test-1",
    models={
        "full": ModelPrice(
            input=Decimal("0.30"), cached_input=Decimal("0.04"), output=Decimal("1.20")
        ),
        "no-cache-price": ModelPrice(input=Decimal("0.30"), output=Decimal("1.20")),
    },
)
COMMITTED_PRICES = Path(__file__).parent.parent / "config" / "prices.yaml"


def test_cost_from_the_price_list() -> None:
    # 700 x $0.30 + 300 x $1.20 = 210 + 360 = 570, per million.
    assert cost_of(Usage("full", 700, 300), PRICES) == Decimal("0.00057")


def test_cached_tokens_use_their_own_price() -> None:
    # 600 x $0.30 + 400 x $0.04 + 100 x $1.20 = 180 + 16 + 120 = 316, per million.
    assert cost_of(Usage("full", 1000, 100, 400), PRICES) == Decimal("0.000316")


def test_provider_figure_wins_over_the_price_list() -> None:
    usage = Usage("full", 700, 300, reported_cost=Decimal("0.0099"))

    assert cost_of(usage, PRICES) == Decimal("0.0099")


def test_provider_figure_works_for_unlisted_models() -> None:
    usage = Usage("unlisted", reported_cost=Decimal("0.0099"))

    assert cost_of(usage, PRICES) == Decimal("0.0099")


def test_small_costs_add_up_exactly() -> None:
    cost = cost_of(Usage("full", 1, 0), PRICES)

    assert cost is not None
    assert sum([cost] * 1_000_000) == Decimal("0.30")


@pytest.mark.parametrize(
    ("usage", "warning"),
    [
        (Usage("unlisted", 10, 5), "no price for 'unlisted' in version test-1"),
        (Usage("full-v2", 10, 5), "no price for 'full-v2'"),
        (Usage("full"), "no token usage"),
        (Usage(None, 10, 5), "no price for None"),
        (Usage("no-cache-price", 10, 5, 3), "have no price"),
        (Usage("full", 10, 5, 11), "more cached tokens"),
    ],
    ids=["unlisted", "similar name", "no usage", "no model", "no cached price", "impossible count"],
)
def test_unknown_cost_is_null_with_a_warning(
    caplog: pytest.LogCaptureFixture, usage: Usage, warning: str
) -> None:
    with caplog.at_level(logging.WARNING):
        assert cost_of(usage, PRICES) is None

    assert warning in caplog.text


def test_committed_prices_match_the_plan() -> None:
    models = load_prices(COMMITTED_PRICES).models

    strong = models["meta/muse-glimmer-1.5"]
    cheap = models["deepseek/deepseek-v4.1-flash-1214"]
    assert (strong.input, strong.output) == (Decimal("0.30"), Decimal("1.20"))
    assert (cheap.input, cheap.output) == (Decimal("0.02"), Decimal("0.10"))


@pytest.mark.parametrize(
    "text",
    [
        "models: {}",
        "{version: '1', models: {a: {input: '1'}}}",
        "{version: '1', models: {a: {input: '-1', output: '1'}}}",
        "{version: '1', models: {a: {input: '1', output: '1', cache: '1'}}}",
    ],
    ids=["no version", "no output price", "negative", "misspelled"],
)
def test_bad_price_files_are_rejected(tmp_path: Path, text: str) -> None:
    path = tmp_path / "prices.yaml"
    path.write_text(text)

    with pytest.raises(ValidationError):
        load_prices(path)
