use pyo3_polars::PolarsAllocator;

pub mod apply_utils;
pub mod strsim_func_wrapper;
#[path = "weighted_DL.rs"]
pub mod weighted_dl;

#[global_allocator]
static ALLOC: PolarsAllocator = PolarsAllocator::new();
