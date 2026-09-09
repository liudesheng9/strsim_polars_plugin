from __future__ import annotations

import math

import polars as pl
import pytest

from strsim_polars_plugin import distance


def _expressions() -> list[pl.Expr]:
    return [
        distance.damerau_levenshtein("left", "right").alias("distance"),
        distance.normalized_damerau_levenshtein("left", "right").alias("similarity"),
        distance.partial_damerau_levenshtein("left", "right").alias("partial_distance"),
        distance.partial_normalized_damerau_levenshtein("left", "right").alias(
            "partial_similarity"
        ),
    ]


@pytest.fixture
def sample_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "left": ["Martha", "ab", "Robert", "", "", None, "José"],
            "right": ["Martha", "ba", "Rob", "", "x", "value", "Jose"],
        }
    )


def test_eager_and_lazy_engines_agree(sample_frame: pl.DataFrame) -> None:
    eager = sample_frame.select(_expressions())
    lazy_in_memory = (
        sample_frame.lazy().select(_expressions()).collect(engine="in-memory")
    )
    lazy_streaming = (
        sample_frame.lazy().select(_expressions()).collect(engine="streaming")
    )

    assert eager.equals(lazy_in_memory)
    assert eager.equals(lazy_streaming)
    assert eager["distance"].to_list() == [0, 1, 3, 0, 1, None, 1]
    assert eager["similarity"].to_list() == pytest.approx(
        [1.0, 0.5, 0.5, 1.0, 0.0, None, 0.75]
    )
    assert eager["partial_distance"].to_list() == [0, 1, 0, 0, 0, None, 1]
    assert eager["partial_similarity"].to_list() == pytest.approx(
        [1.0, 0.5, 1.0, 1.0, 0.0, None, 0.75]
    )


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_scalar_broadcast_in_lazy_engines(engine: str) -> None:
    frame = pl.DataFrame({"name": ["Alice", "Alicf", None, "Bob"]})
    actual = (
        frame.lazy()
        .select(
            distance.damerau_levenshtein("name", pl.lit("Alice")).alias("right"),
            distance.damerau_levenshtein(pl.lit("Alice"), "name").alias("left"),
        )
        .collect(engine=engine)
    )

    assert actual["right"].to_list() == [0, 1, None, 5]
    assert actual["left"].to_list() == [0, 1, None, 5]


def test_scalar_broadcast_in_eager_frame() -> None:
    frame = pl.DataFrame({"name": ["Alice", "Alicf", None, "Bob"]})
    actual = frame.select(
        distance.damerau_levenshtein("name", pl.lit("Alice")).alias("distance")
    )
    assert actual["distance"].to_list() == [0, 1, None, 5]


def test_two_scalar_inputs_are_broadcast_by_frame() -> None:
    frame = pl.DataFrame({"row": [1, 2, 3]})
    actual = frame.select(
        "row",
        distance.damerau_levenshtein(pl.lit("ab"), pl.lit("ba")).alias("distance"),
    )
    assert actual["distance"].to_list() == [1, 1, 1]


def test_weighted_distance_validation_and_empty_strings() -> None:
    frame = pl.DataFrame({"left": ["", "ab"], "right": ["", "ba"]})
    actual = frame.select(
        distance.geometric_weighted_damerau_levenshtein(
            "left", "right", normalized=True
        ).alias("weighted"),
        distance.geometric_weighted_damerau_levenshtein_bywords(
            "left", "right", normalized=True
        ).alias("bywords"),
    )
    assert actual["weighted"][0] == 0.0
    assert actual["bywords"][0] == 0.0
    assert all(math.isfinite(value) for value in actual["weighted"])
    assert all(math.isfinite(value) for value in actual["bywords"])

    with pytest.raises(ValueError, match="finite and greater than zero"):
        distance.geometric_weighted_damerau_levenshtein(
            "left", "right", weighted_geometric_ratio=0
        )
    with pytest.raises(ValueError, match="finite and greater than zero"):
        distance.geometric_weighted_damerau_levenshtein(
            "left", "right", weighted_geometric_ratio=float("nan")
        )
    with pytest.raises(ValueError, match="agg"):
        distance.geometric_weighted_damerau_levenshtein_bywords(
            "left",
            "right",
            agg="median",  # type: ignore[arg-type]
        )
