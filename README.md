[Polars](https://github.com/pola-rs/polars) expression plugin for Damerau-Levenshtein string distances and similarities, backed by [strsim](https://docs.rs/strsim/latest/strsim/).

This release targets Python Polars 1.44.1 (Rust Polars 0.55.1 and `pyo3-polars` 0.28.0). The exact Python Polars version is pinned because expression plugins cross Polars' native FFI boundary.

## Build and test

Install a Rust toolchain and create a Python environment containing Polars 1.44.1, Maturin, and pytest. Then run:

```bash
maturin develop --release
pytest -q
```

The plugin supports eager `DataFrame` expressions and both lazy in-memory and streaming execution. Null values propagate, and a length-one expression is broadcast against the other input.

## Polars 1.44.1 compatibility notes

- Elementwise plugins are responsible for broadcasting scalar inputs; see Polars [issue #28918](https://github.com/pola-rs/polars/issues/28918). This plugin handles either input at length one and tests both directions.
- Polars [issue #27729](https://github.com/pola-rs/polars/issues/27729) reports that `CallerContext.parallel()` currently remains false. The fallback path here installs work on Polars' shared Rayon pool, so it still uses `POLARS_MAX_THREADS` instead of creating a competing pool.
- Polars [issue #29165](https://github.com/pola-rs/polars/issues/29165) tracks missing common-subexpression elimination for repeated plugin expressions. Do not assume duplicate plugin calls are deduplicated when designing matching projections or benchmarks.
- Polars [issue #28191](https://github.com/pola-rs/polars/issues/28191) covered concurrent plugin-cache safety and is closed. Concurrency should nevertheless remain part of qualification when changing the Polars pin.

## String similarity metrics:

| Metrics\Logic | Partial | Normal |
|:---|:---|:---|
|damerau_levenshtein | &#x2705; | &#x2705; |
|normalized_damerau_levenshtein | &#x2705; | &#x2705; |
| generic_weighted_damerau_levenshtein | - | &#x2705; |
