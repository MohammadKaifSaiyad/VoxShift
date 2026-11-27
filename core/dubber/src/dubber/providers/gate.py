"""Licence gate seam. D-104 defers enforcement; every model is allowed with a warning."""

from collections.abc import Sequence

DEFERRED_WARNING = "licence_gate_deferred_D-104"


def check_licence(model_ids: Sequence[str], warnings: list[str]) -> None:
    del model_ids  # not enforced under D-104
    if DEFERRED_WARNING not in warnings:
        warnings.append(DEFERRED_WARNING)
