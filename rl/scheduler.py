from dataclasses import dataclass


@dataclass(frozen=True)
class Scheduler:
    """Планировщик."""

    mode: str
    initial: float
    minimum: float = 0.0
    decay: float = 0.95
    period: int = 1_000
    scale: float = 10_000
    power: float = 0.6

    def __call__(
        self, *, episode: int | None = None, n_visits: int | None = None
    ) -> float:
        return self._MODES[self.mode](self, episode, n_visits)

    def _constant(self, episode: int | None, n_visits: int | None) -> float:
        return self.initial

    def _step(self, episode: int | None, n_visits: int | None) -> float:
        return max(self.minimum, self.initial * self.decay ** (episode // self.period))

    def _power(self, episode: int | None, n_visits: int | None) -> float:
        return max(
            self.minimum, self.initial / (1 + n_visits / self.scale) ** self.power
        )

    _MODES = {
        "constant": _constant,
        "step": _step,
        "power": _power,
    }
