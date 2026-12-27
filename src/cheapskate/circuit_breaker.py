"""Stops calling a model that keeps failing, then checks whether it has recovered.

Closed:     calls go through. This is normal.
Open:       calls fail immediately, without contacting the provider.
Half-open:  after a pause, one trial call goes through. Success closes the circuit and
            failure opens it again.
"""

import math
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from cheapskate.config import CircuitBreakerSettings
from cheapskate.errors import GatewayError


class CircuitOpenError(GatewayError):
    def __init__(self, seconds_left: float) -> None:
        super().__init__(
            503,
            "This model has been failing, so the gateway has paused calls to it.",
            type="upstream_error",
            code="circuit_open",
            retry_after=max(1, math.ceil(seconds_left)),
        )


@dataclass
class Circuit:
    failures: int = 0  # In a row.
    open_until: float | None = None
    trial_running: bool = False


class CircuitBreaker:
    """Tracks each model separately, so one bad model doesn't block the others."""

    def __init__(
        self, settings: CircuitBreakerSettings, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.settings = settings
        self.clock = clock
        # Holds only models that are failing or being called right after a failure.
        self.circuits: dict[str, Circuit] = {}

    @contextmanager
    def watch(self, model: str) -> Iterator[None]:
        """Wrap one provider call. Raise CircuitOpenError if it shouldn't be made."""
        is_trial = self.start(model)
        try:
            yield
        except GatewayError as error:
            if error.status == 429:
                # Rate limited: the model isn't broken, but it isn't proven healthy either.
                self.end_trial(model, is_trial)
            elif error.retryable:
                self.record_failure(model)
            else:
                # An error like 400 still shows that the provider is up and answering.
                self.record_success(model)
            raise
        except BaseException:
            # The client left, so we learned nothing. Let another request try.
            self.end_trial(model, is_trial)
            raise
        self.record_success(model)

    def start(self, model: str) -> bool:
        """Return True if this call is the trial that decides whether to close the circuit."""
        circuit = self.circuits.get(model)
        if circuit is None or circuit.open_until is None:
            return False
        seconds_left = circuit.open_until - self.clock()
        if seconds_left > 0 or circuit.trial_running:
            raise CircuitOpenError(seconds_left)
        circuit.trial_running = True
        return True

    def end_trial(self, model: str, is_trial: bool) -> None:
        circuit = self.circuits.get(model)
        if is_trial and circuit is not None:
            circuit.trial_running = False

    def record_success(self, model: str) -> None:
        self.circuits.pop(model, None)

    def record_failure(self, model: str) -> None:
        circuit = self.circuits.setdefault(model, Circuit())
        circuit.failures += 1
        circuit.trial_running = False
        if circuit.failures >= self.settings.failure_threshold:
            circuit.open_until = self.clock() + self.settings.open_seconds
