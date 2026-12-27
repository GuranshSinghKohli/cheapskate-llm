"""Works out what a request cost, in dollars."""

import logging
from decimal import Decimal
from pathlib import Path

import yaml
from pydantic import Field

from cheapskate.config import StrictModel
from cheapskate.usage import Usage

logger = logging.getLogger(__name__)

TOKENS_PER_PRICE = 1_000_000


class ModelPrice(StrictModel):
    """Dollars per million tokens."""

    input: Decimal = Field(ge=0)
    output: Decimal = Field(ge=0)
    cached_input: Decimal | None = Field(default=None, ge=0)


class PriceList(StrictModel):
    version: str = Field(min_length=1)
    models: dict[str, ModelPrice]


def load_prices(path: Path) -> PriceList:
    return PriceList.model_validate(yaml.safe_load(path.read_text()))


def cost_of(usage: Usage, model_sent: str, prices: PriceList) -> Decimal | None:
    """Prefer the provider's own figure, then the price list. Return None if unsure."""
    if usage.reported_cost is not None:
        return usage.reported_cost
    if usage.tokens_in is None or usage.tokens_out is None:
        logger.warning("Cost unknown: the provider reported no token usage for %r", model_sent)
        return None
    # The model that answered decides the price. If its name isn't listed, don't assume
    # that it costs the same as the model we asked for.
    model = usage.model or model_sent
    price = prices.models.get(model)
    if price is None:
        logger.warning("Cost unknown: no price for %r in version %s", model, prices.version)
        return None
    return cost_from_price(usage.tokens_in, usage.tokens_out, usage.cached_tokens or 0, price)


def cost_from_price(
    tokens_in: int, tokens_out: int, cached_tokens: int, price: ModelPrice
) -> Decimal | None:
    """Cached tokens are part of tokens_in, but are charged at their own price."""
    if cached_tokens > tokens_in:
        logger.warning("Cost unknown: more cached tokens (%d) than input tokens", cached_tokens)
        return None
    if cached_tokens > 0 and price.cached_input is None:
        logger.warning("Cost unknown: cached tokens were used but have no price")
        return None
    total = (
        (tokens_in - cached_tokens) * price.input
        + cached_tokens * (price.cached_input or 0)
        + tokens_out * price.output
    )
    return total / TOKENS_PER_PRICE
