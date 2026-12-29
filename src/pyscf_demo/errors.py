"""Focused exception hierarchy so the CLI can map failures to clear exit codes."""

from __future__ import annotations


class DemoError(Exception):
    """Base error carrying the process exit code to report to the caller."""

    exit_code: int = 1

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


class EnvironmentCheckError(DemoError):
    """Raised when required scientific packages or numerical backends fail."""

    exit_code = 3


class GeometryError(DemoError):
    """Raised for unknown molecule presets, malformed XYZ files, or bad electron counts."""

    exit_code = 2


class CalculationError(DemoError):
    """Raised when PySCF fails to initialize or complete a requested calculation."""

    exit_code = 1
