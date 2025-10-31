import polars as pl
from strsim_polars_plugin import distance

df1 = pl.DataFrame({
    "a": ["hello", "world"],
})

df2 = pl.DataFrame({
    "b": ["world", "hello"],
})

df = df1.join(df2, how = "cross")

df = df.with_columns(
    distance.damerau_levenshtein(
        pl.col("a"),
        pl.col("b"),
    ).alias("distance"),
)

print(df)