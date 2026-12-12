use numpy::{PyArray1, PyReadonlyArray1, PyReadwriteArray1};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
mod indexed;
mod stats;
mod storage;
mod stripes;
use pyo3::{exceptions::PyValueError, prelude::*};

struct Node {
    pixels: Vec<usize>,
    first: usize,
    smallest: usize,
    count: usize,
    children: Vec<usize>,
    peak: f64,
    low: f64,
}

// Path compression changes connectivity only. The scientific tree is
// recorded separately in children and must never be compressed.
fn root(mut i: usize, links: &mut [usize]) -> usize {
    while links[i] != i {
        links[i] = links[links[i]];
        i = links[i];
    }
    i
}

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

// The compatibility path keeps original pixel order for upstream mutation.
// The standalone path uses a disk-backed owner map and stores only node metadata.
fn process(
    shape: &[usize],
    periodic: &[bool],
    min_npix: usize,
    delta: f64,
    single: bool,
    owner: &mut [u32],
    samples: impl Iterator<Item = (usize, f64)>,
    retain: bool,
    workers: usize,
) -> PyResult<Vec<Node>> {
    Ok(advance(
        shape,
        periodic,
        min_npix,
        delta,
        single,
        owner,
        samples,
        retain,
        workers,
        Forest::default(),
        true,
    )?
    .nodes)
}

#[derive(Default)]
struct Forest {
    nodes: Vec<Node>,
    links: Vec<usize>,
    redirect: Vec<usize>,
}

// Partial forests must preserve provisional branches and redirects. Only
// apply minimum-size pruning to the roots after all boundaries are joined.
fn advance(
    shape: &[usize],
    periodic: &[bool],
    min_npix: usize,
    delta: f64,
    single: bool,
    owner: &mut [u32],
    samples: impl Iterator<Item = (usize, f64)>,
    retain: bool,
    workers: usize,
    forest: Forest,
    finalize: bool,
) -> PyResult<Forest> {
    let Forest {
        mut nodes,
        mut links,
        mut redirect,
    } = forest;
    let size = owner.len();

    let significant = |node: &Node, level: f64| {
        let diff = node.peak - level;
        node.count >= min_npix
            && if single {
                diff as f32 >= delta as f32
            } else {
                diff >= delta
            }
    };

    let mut adjacent = Vec::with_capacity(6);
    let mut absorb = Vec::with_capacity(6);
    for (p, level) in samples {
        if p >= size || owner[p] != u32::MAX {
            return Err(PyValueError::new_err("invalid pixel order"));
        }

        adjacent.clear();
        let mut visit = |j: usize| {
            if owner[j] != u32::MAX {
                let id = root(owner[j] as usize, &mut links);
                if adjacent.last() != Some(&id) {
                    adjacent.push(id);
                }
            }
        };
        let w = shape[shape.len() - 1];
        let h = shape[shape.len() - 2];
        let plane = w * h;
        let row = p / w;
        let x = p % w;
        let y = if shape.len() == 2 { row } else { row % h };
        if x > 0
            && x + 1 < w
            && y > 0
            && y + 1 < h
            && (shape.len() == 2 || (p >= plane && p < size - plane))
        {
            visit(p - 1);
            visit(p + 1);
            visit(p - w);
            visit(p + w);
            if shape.len() == 3 {
                visit(p - plane);
                visit(p + plane);
            }
        } else {
            let mut axis = |coord: usize, size: usize, stride: usize, wrap: bool| {
                if coord > 0 {
                    visit(p - stride);
                } else if wrap {
                    visit(p + (size - 1) * stride);
                }
                if coord + 1 < size {
                    visit(p + stride);
                } else if wrap {
                    visit(p - (size - 1) * stride);
                }
            };
            axis(x, w, 1, periodic[shape.len() - 1]);
            axis(y, h, w, periodic[shape.len() - 2]);
            if shape.len() == 3 {
                axis(row / h, shape[0], h * w, periodic[0]);
            }
        }
        // Upstream provisional IDs follow flat pixel order.
        if adjacent.len() > 1 {
            adjacent.sort_unstable_by_key(|&i| nodes[i].first);
            adjacent.dedup();
        }
        absorb.clear();
        if adjacent.len() > 1 {
            adjacent.retain(|&i| {
                let node = &nodes[i];
                if node.children.is_empty() && (node.peak == level || !significant(node, level)) {
                    absorb.push(i);
                    false
                } else {
                    true
                }
            });
        }
        let target = match adjacent.len() {
            0 if !absorb.is_empty() => absorb.pop().unwrap(),
            1 => adjacent[0],
            _ => {
                let id = nodes.len();
                if id >= i32::MAX as usize {
                    return Err(PyValueError::new_err("too many structures"));
                }
                links.push(id);
                if !retain {
                    redirect.push(id);
                }
                for &child in &adjacent {
                    links[child] = id;
                }
                nodes.push(Node {
                    pixels: vec![],
                    first: p,
                    smallest: p,
                    count: 0,
                    children: adjacent.clone(),
                    peak: level,
                    low: level,
                });
                id
            }
        };
        owner[p] = target as u32;
        if retain {
            nodes[target].pixels.push(p);
        }
        nodes[target].smallest = nodes[target].smallest.min(p);
        nodes[target].count += 1;
        // Python min(new, old) and max(new, old) keep the new sign on ±0 ties.
        nodes[target].low = level;
        if level >= nodes[target].peak {
            nodes[target].peak = level;
        }
        for &i in &absorb {
            links[i] = target;
            if !retain {
                redirect[i] = target;
            }
            nodes[target].smallest = nodes[target].smallest.min(nodes[i].smallest);
            nodes[target].count += nodes[i].count;
            nodes[i].count = 0;
            if retain {
                let pixels = std::mem::take(&mut nodes[i].pixels);
                nodes[target].pixels.extend(pixels);
            }
            if nodes[i].peak >= nodes[target].peak {
                nodes[target].peak = nodes[i].peak;
            }
            if nodes[i].low <= nodes[target].low {
                nodes[target].low = nodes[i].low;
            }
        }
    }

    if !finalize {
        return Ok(Forest {
            nodes,
            links,
            redirect,
        });
    }
    for (id, n) in nodes.iter_mut().enumerate() {
        if links[id] == id && n.children.is_empty() && !significant(n, n.low) {
            n.count = 0;
            n.pixels.clear();
        }
    }
    if !retain {
        for i in 0..redirect.len() {
            redirect[i] = root(i, &mut redirect);
        }
        let mut ids: Vec<_> = (0..nodes.len()).filter(|&i| nodes[i].count != 0).collect();
        ids.sort_unstable_by_key(|&i| nodes[i].smallest);
        let mut labels = vec![u32::MAX; nodes.len()];
        for (label, &i) in ids.iter().enumerate() {
            labels[i] = label as u32;
        }
        parallel_pixels(owner, workers, |chunk| {
            for pixel in chunk {
                if *pixel != u32::MAX {
                    *pixel = labels[redirect[*pixel as usize]];
                }
            }
        });
        for i in ids {
            nodes[i].smallest = labels[i] as usize;
            for c in &mut nodes[i].children {
                *c = labels[*c] as usize;
            }
        }
    }
    Ok(Forest {
        nodes,
        links,
        redirect,
    })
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
