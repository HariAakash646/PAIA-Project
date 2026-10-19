"""
Fixed-width tables that are printed one row at a time, so a long benchmark shows its progress in
the job log.
"""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Column:
    header: str
    width: int
    format: Callable[[object], str] = str


def number(specification: str) -> Callable[[object], str]:
    """Returns a formatter that applies `specification` to numbers and prints None as "-"."""
    return lambda value: "-" if value is None else format(value, specification)


class Table:
    def __init__(self, *columns: Column, separator: str = "  "):
        self.columns = columns
        self.separator = separator

    def header(self) -> str:
        line = self.separator.join(f"{column.header:>{column.width}}" for column in self.columns)
        return f"{line}\n{'-' * len(line)}"

    def row(self, *values: object) -> str:
        if len(values) != len(self.columns):
            raise ValueError(f"expected {len(self.columns)} values, got {len(values)}")
        cells = (
            f"{column.format(value):>{column.width}}"
            for column, value in zip(self.columns, values, strict=True)
        )
        return self.separator.join(cells)
