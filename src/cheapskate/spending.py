"""Stops live calls once they have cost too much."""

from decimal import Decimal

from cheapskate.errors import GatewayError

# Counted for a call whose real cost we never learn. A guess, used only for the cap.
# The request log keeps the cost as unknown.
UNKNOWN_COST = Decimal("0.01")


class SpendingCap:
    """Adds up live calls for all tenants. Restarting the gateway starts again from zero.

    This needs no lock: the gateway is one process, and nothing here waits, so two requests
    can't change the total at the same time.
    """

    def __init__(self, limit: Decimal | None) -> None:
        self.limit = limit  # None means no limit, for the free mock.
        self.spent = Decimal(0)

    def check(self) -> None:
        if self.limit is not None and self.spent >= self.limit:
            raise GatewayError(
                402,
                f"The gateway has reached its spending cap of ${self.limit} for this run.",
                type="insufficient_quota",
                code="spending_cap_reached",
            )

    def start_charge(self) -> "Charge":
        return Charge(self)


class Charge:
    """One call's share of the total.

    Counts as UNKNOWN_COST from the moment the call starts. That limits how many calls can
    be running at once near the cap, and a call that is cancelled or times out stays counted.
    """

    def __init__(self, cap: SpendingCap) -> None:
        self.cap = cap
        self.cost: Decimal | None = None  # Unknown so far.
        cap.spent += UNKNOWN_COST

    def settle(self, cost: Decimal | None) -> None:
        """Replace the guess with the real cost, if we know it. Call this once."""
        if cost is not None:
            self.cap.spent += cost - UNKNOWN_COST
            self.cost = cost
