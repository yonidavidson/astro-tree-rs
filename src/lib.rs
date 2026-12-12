use numpy::{PyArray1, PyReadonlyArray1, PyReadwriteArray1};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
mod indexed;
mod stats;
mod storage;
mod stripes;
use pyo3::{exceptions::PyValueError, prelude::*};

type GrowthResult<T> = PyResult<T>;
fn growth_error(reason: &'static str) -> PyErr {
    PyValueError::new_err(reason)
}
include!("tree.rs");

#[pyfunction]
fn grow(
    py: Python<'_>,
    data: PyReadonlyArray1<f64>,
    order: PyReadonlyArray1<i64>,
    shape: Vec<usize>,
    min_npix: usize,
    delta: f64,
    single: bool,
    periodic: Vec<bool>,
) -> PyResult<Vec<(usize, Py<PyArray1<usize>>, Vec<usize>)>> {
    let x = data.as_slice()?;
    let order = order.as_slice()?;
    let size = shape
        .iter()
        .try_fold(1usize, |s, n| s.checked_mul(*n))
        .ok_or_else(|| PyValueError::new_err("shape overflow"))?;
    if !(2..=3).contains(&shape.len())
        || shape.contains(&0)
        || periodic.len() != shape.len()
        || order.len() != x.len()
        || order.len() > size
    {
        return Err(PyValueError::new_err("invalid shape"));
    }
    // Store a compact owner ID per voxel, including the background.
    if order.len() >= u32::MAX as usize {
        return Err(PyValueError::new_err("too many active pixels"));
    }
    let mut owner = Vec::new();
    owner
        .try_reserve_exact(size)
        .map_err(|_| pyo3::exceptions::PyMemoryError::new_err("owner map too large"))?;
    owner.resize(size, u32::MAX);
    let nodes = process(
        &shape,
        &periodic,
        min_npix,
        delta,
        single,
        &mut owner,
        order.iter().zip(x).map(|(&p, &v)| (p as usize, v)),
        true,
        1,
    )?;
    Ok(nodes
        .into_iter()
        .enumerate()
        .filter_map(|(id, node)| {
            if node.pixels.is_empty() {
                None
            } else {
                Some((
                    id,
                    PyArray1::from_vec(py, node.pixels).unbind(),
                    node.children,
                ))
            }
        })
        .collect())
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(grow, m)?)?;
    m.add_function(wrap_pyfunction!(compact, m)?)?;
    m.add_function(wrap_pyfunction!(indexed::indexed, m)?)?;
    m.add_function(wrap_pyfunction!(indexed::mapped_sort, m)?)?;
    m.add_function(wrap_pyfunction!(stats::merge_rows, m)?)?;
    m.add_function(wrap_pyfunction!(stats::subtree_moments, m)?)?;
    m.add_function(wrap_pyfunction!(stats::moments, m)?)?;
    m.add_function(wrap_pyfunction!(storage::encode, m)?)?;
    m.add_class::<storage::FitsWriter>()?;
    Ok(())
}

// K-way merge sorted runs without concatenating the active pixels in memory.
#[derive(PartialEq)]
struct Entry(f64, usize, usize, usize);
impl Eq for Entry {}
impl Ord for Entry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .partial_cmp(&other.0)
            .unwrap_or(Ordering::Equal)
            .then(self.1.cmp(&other.1))
            .then(self.2.cmp(&other.2))
            .then(self.3.cmp(&other.3))
    }
}
impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

// Bound task overhead for small cubes. Growth itself follows the global sort order.
fn parallel_pixels(pixels: &mut [u32], workers: usize, operation: impl Fn(&mut [u32]) + Sync) {
    let step = pixels.len().div_ceil(workers).max(262144);
    std::thread::scope(|scope| {
        let mut chunks = pixels.chunks_mut(step);
        let first = chunks.next().unwrap();
        for chunk in chunks {
            scope.spawn(|| operation(chunk));
        }
        operation(first);
    });
}

#[pyfunction]
fn compact(
    values: Vec<PyReadonlyArray1<f64>>,
    orders: Vec<PyReadonlyArray1<i64>>,
    mut owner: PyReadwriteArray1<u32>,
    shape: Vec<usize>,
    periodic: Vec<bool>,
    min_npix: usize,
    delta: f64,
    single: bool,
    workers: usize,
    require_unique: bool,
) -> PyResult<Option<Vec<(usize, usize, f64, f64, Vec<usize>)>>> {
    let out = owner.as_slice_mut()?;
    if !(2..=3).contains(&shape.len())
        || shape.contains(&0)
        || shape.iter().try_fold(1usize, |a, b| a.checked_mul(*b)) != Some(out.len())
        || periodic.len() != shape.len()
        || orders.len() != values.len()
        || !(1..=64).contains(&workers)
    {
        return Err(PyValueError::new_err("invalid compact tree layout"));
    }
    let mut runs = Vec::new();
    let mut heap = BinaryHeap::new();
    for (i, (x, p)) in values.iter().zip(&orders).enumerate() {
        let (x, p) = (x.as_slice()?, p.as_slice()?);
        if x.len() != p.len() {
            return Err(PyValueError::new_err("invalid sample run"));
        }
        runs.push((x, p));
        if !x.is_empty() {
            heap.push(Entry(x[0], p[0] as usize, i, 0));
        }
    }
    parallel_pixels(out, workers, |part| part.fill(u32::MAX));
    let mut previous = None;
    let mut tied = false;
    let samples = std::iter::from_fn(|| {
        let Entry(level, p, i, j) = heap.pop()?;
        if require_unique && previous == Some(level) {
            tied = true;
            return None;
        }
        previous = Some(level);
        let (x, indices) = runs[i];
        if j + 1 < x.len() {
            heap.push(Entry(x[j + 1], indices[j + 1] as usize, i, j + 1));
        }
        Some((p, level))
    });
    let nodes = process(
        &shape, &periodic, min_npix, delta, single, out, samples, false, workers,
    )?;
    if tied {
        return Ok(None);
    }
    Ok(Some(
        nodes
            .into_iter()
            .filter(|n| n.count > 0)
            .map(|n| (n.smallest, n.first, n.low, n.peak, n.children))
            .collect(),
    ))
}
