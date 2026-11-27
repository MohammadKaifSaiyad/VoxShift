"""Error taxonomy. `user_message` is always fixed, readable text (never raw tool output)."""


class DubberError(Exception):
    def __init__(self, user_message: str) -> None:
        super().__init__(user_message)
        self.user_message = user_message


class Retryable(DubberError):
    """Transient failure; the stage may be retried."""


class NeedsSmallerConfig(DubberError):
    """Failure that a smaller configuration (batch, chunk) may fix."""


class Fatal(DubberError):
    """Not retryable."""


class LicenseBlockedError(Fatal):
    """A model or package is blocked by the licence gate."""
