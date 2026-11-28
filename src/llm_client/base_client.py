from abc import ABC, abstractmethod


class BaseClient(ABC):
    def reset(self) -> None:
        """Forget episode history; stateless providers need no action."""

    def discard_last_prediction(self) -> None:
        """Remove an unexecuted prediction from history, if the provider keeps it."""

    def configuration(self) -> dict:
        return {"client": type(self).__name__}

    @abstractmethod
    def predict(self, jpeg: bytes) -> str:
        """Return the raw action prediction for one observed frame."""