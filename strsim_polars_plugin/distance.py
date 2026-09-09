from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import polars as pl
from polars.plugins import register_plugin_function

from strsim_polars_plugin._utils import LIB

if TYPE_CHECKING:
    from strsim_polars_plugin._typing import IntoExprColumn


def _validate_weighted_geometric_ratio(weighted_geometric_ratio: float) -> None:
    if not isinstance(weighted_geometric_ratio, (int, float)):
        raise TypeError("weighted_geometric_ratio must be a real number.")
    if not 0.0 < float(weighted_geometric_ratio) < float("inf"):
        raise ValueError(
            "weighted_geometric_ratio must be finite and greater than zero."
        )


def damerau_levenshtein(expr: IntoExprColumn, other: IntoExprColumn) -> pl.Expr:
    return register_plugin_function(
        plugin_path=LIB,
        args=[expr, other],
        function_name="damerau_levenshtein",
        is_elementwise=True,
    )


def normalized_damerau_levenshtein(
    expr: IntoExprColumn, other: IntoExprColumn
) -> pl.Expr:
    return register_plugin_function(
        plugin_path=LIB,
        args=[expr, other],
        function_name="normalized_damerau_levenshtein",
        is_elementwise=True,
    )


def partial_damerau_levenshtein(expr: IntoExprColumn, other: IntoExprColumn) -> pl.Expr:
    return register_plugin_function(
        plugin_path=LIB,
        args=[expr, other],
        function_name="partial_damerau_levenshtein",
        is_elementwise=True,
    )


def partial_normalized_damerau_levenshtein(
    expr: IntoExprColumn, other: IntoExprColumn
) -> pl.Expr:
    return register_plugin_function(
        plugin_path=LIB,
        args=[expr, other],
        function_name="partial_normalized_damerau_levenshtein",
        is_elementwise=True,
    )


def geometric_weighted_damerau_levenshtein(
    expr: IntoExprColumn,
    other: IntoExprColumn,
    weighted_geometric_ratio: float = 1.0,
    normalized: bool = False,
) -> pl.Expr:
    _validate_weighted_geometric_ratio(weighted_geometric_ratio)
    return register_plugin_function(
        plugin_path=LIB,
        args=[expr, other],
        function_name="geometric_weighted_damerau_levenshtein",
        is_elementwise=True,
        kwargs={
            "weighted_geometric_ratio": weighted_geometric_ratio,
            "normalized": normalized,
        },
    )


def geometric_weighted_damerau_levenshtein_bywords(
    expr: IntoExprColumn,
    other: IntoExprColumn,
    weighted_geometric_ratio: float = 1.0,
    normalized: bool = False,
    agg: Literal["max", "min", "mean"] = "mean",
) -> pl.Expr:
    _validate_weighted_geometric_ratio(weighted_geometric_ratio)
    if agg not in ("max", "min", "mean"):
        raise ValueError("agg must be one of 'max', 'min', 'mean'.")
    return register_plugin_function(
        plugin_path=LIB,
        args=[expr, other],
        function_name="geometric_weighted_damerau_levenshtein_bywords",
        is_elementwise=True,
        kwargs={
            "weighted_geometric_ratio": weighted_geometric_ratio,
            "normalized": normalized,
            "agg": agg,
        },
    )
