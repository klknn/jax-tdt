"""Shared jaxtyping type aliases and runtime checking utilities (via typeguard)."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray, PyTree, Shaped, jaxtyped
from typeguard import typechecked as typeguard_typechecked

F = TypeVar("F", bound=Callable)


def typechecked(fn: F) -> F:
    """Apply runtime jaxtyping + typeguard shape and dtype checking."""
    return jaxtyped(typechecker=typeguard_typechecked)(fn)  # type: ignore[return-value]


__all__ = [
    "Array",
    "Bool",
    "Float",
    "Int",
    "PRNGKeyArray",
    "PyTree",
    "Shaped",
    "jaxtyped",
    "typechecked",
]
