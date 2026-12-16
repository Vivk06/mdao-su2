"""Exception types shared across layers."""


class ConfigError(ValueError):
    """A configuration is malformed, contradictory, or physically invalid."""


class GateError(AssertionError):
    """A verification gate did not pass; ``result`` is the record to write first.

    The task has already printed its report, so ``reported`` tells the console
    and ``run/task.py`` to print no traceback. ``exit_code`` is 1 for a
    failed gate and 3 for an inconclusive one.
    """

    reported = True

    def __init__(self, message, result, exit_code=1):
        super().__init__(message)
        self.result = result
        self.exit_code = exit_code


class RunLayoutError(Exception):
    """Raised when a run directory cannot be navigated."""
