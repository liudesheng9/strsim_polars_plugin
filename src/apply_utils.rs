use polars::prelude::*;
use pyo3_polars::derive::CallerContext;
use pyo3_polars::export::polars_core::runtime::RAYON;
use rayon::prelude::*;

fn split_offsets(len: usize, n: usize) -> Vec<(usize, usize)> {
    let n = n.min(len.max(1));
    if n == 1 {
        vec![(0, len)]
    } else {
        let chunk_size = len / n;

        (0..n)
            .map(|partition| {
                let offset = partition * chunk_size;
                let len = if partition == (n - 1) {
                    len - offset
                } else {
                    chunk_size
                };
                (offset, len)
            })
            .collect()
    }
}

pub fn parallel_apply<F, Out>(
    inputs: &[Series],
    context: CallerContext,
    native_fn: F,
) -> PolarsResult<Series>
where
    F: Fn(&str, &str) -> Out::Native + Sync + Send,
    Out: PolarsNumericType,
{
    let a = inputs[0].str()?;
    let b = inputs[1].str()?;
    if a.len() != b.len() && a.len() != 1 && b.len() != 1 {
        return Err(PolarsError::ShapeMismatch(
            "Inputs must have the same length, or one input must have length one.".into(),
        ));
    }

    let output_len = a.len().max(b.len());
    if context.parallel() {
        let out: ChunkedArray<Out> =
            arity::broadcast_binary_elementwise_values(a, b, |s1, s2| native_fn(s1, s2));
        Ok(out.into_series())
    } else {
        RAYON.install(|| {
            let splits = split_offsets(output_len, RAYON.current_num_threads());

            let chunks: Vec<_> = splits
                .into_par_iter()
                .map(|(offset, len)| {
                    let out: ChunkedArray<Out> = {
                        let a = if a.len() == 1 {
                            a.clone()
                        } else {
                            a.slice(offset as i64, len)
                        };
                        let b = if b.len() == 1 {
                            b.clone()
                        } else {
                            b.slice(offset as i64, len)
                        };
                        arity::broadcast_binary_elementwise_values(&a, &b, |a, b| native_fn(a, b))
                    };
                    out.downcast_iter().cloned().collect::<Vec<_>>()
                })
                .collect();
            Ok(
                ChunkedArray::<Out>::from_chunk_iter(
                    a.name().clone(),
                    chunks.into_iter().flatten(),
                )
                .into_series(),
            )
        })
    }
}
