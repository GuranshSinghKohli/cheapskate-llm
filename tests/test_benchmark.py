"""The benchmark's arithmetic. Speed itself isn't tested, because CI machines vary too much."""

import pytest

from scripts.benchmark import Pair, Scenario, percentiles, report


def test_percentiles() -> None:
    assert percentiles([float(n) for n in range(101)]) == (50, 95, 99)


def test_overhead_is_the_difference_within_each_pair() -> None:
    pairs = [Pair(direct_ms=float(n), gateway_ms=n + 2.0) for n in range(100)]

    text = report(Scenario("Example", 100), pairs)

    assert "| **Overhead** | 2.00 | 2.00 | 2.00 |" in text


@pytest.mark.parametrize(("overhead", "verdict"), [(4.9, "met"), (5.0, "MISSED"), (9, "MISSED")])
def test_a_missed_target_is_reported(overhead: float, verdict: str) -> None:
    text = report(Scenario("Example", 100), [Pair(0, overhead)] * 100)

    assert f"under 5 ms: {verdict}" in text
