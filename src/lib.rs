use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

struct Node {
    pixels: Vec<usize>,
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
    let significant = |node: &Node, level: f64| {
        let diff = node.peak - level;
        node.pixels.len() >= min_npix
            && if single {
                diff as f32 >= delta as f32
            } else {
                diff >= delta
            }
    };
    // Store a compact owner ID per voxel, including the background.
    if order.len() >= u32::MAX as usize {
        return Err(PyValueError::new_err("too many active pixels"));
    }
    let mut owner = Vec::new();
    owner
        .try_reserve_exact(size)
        .map_err(|_| pyo3::exceptions::PyMemoryError::new_err("owner map too large"))?;
    owner.resize(size, u32::MAX);
    let mut links = Vec::new();
    let mut nodes: Vec<Node> = Vec::new();
    let mut adjacent = Vec::with_capacity(6);
    let mut absorb = Vec::with_capacity(6);
    for (&raw, &level) in order.iter().zip(x) {
        let p = raw as usize;
        if p >= size || owner[p] != u32::MAX {
            return Err(PyValueError::new_err("invalid pixel order"));
        }

        adjacent.clear();
        let mut visit = |j: usize| {
            if owner[j] != u32::MAX {
                adjacent.push(root(owner[j] as usize, &mut links));
            }
        };
        let mut stride = 1;
        for (&size, &wrap) in shape.iter().zip(&periodic).rev() {
            let coord = (p / stride) % size;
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
            stride *= size;
        }
        // Upstream provisional IDs follow flat pixel order.
        adjacent.sort_unstable_by_key(|&i| nodes[i].pixels[0]);
        adjacent.dedup();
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
                links.push(id);
                for &child in &adjacent {
                    links[child] = id;
                }
                nodes.push(Node {
                    pixels: vec![],
                    children: adjacent.clone(),
                    peak: level,
                    low: level,
                });
                id
            }
        };
        owner[p] = target as u32;
        nodes[target].pixels.push(p);
        nodes[target].low = level;
        for &i in &absorb {
            links[i] = target;
            let pixels = std::mem::take(&mut nodes[i].pixels);
            nodes[target].pixels.extend(pixels);
            nodes[target].peak = nodes[target].peak.max(nodes[i].peak);
        }
    }
    Ok(nodes
        .into_iter()
        .enumerate()
        .filter_map(|(id, node)| {
            if node.pixels.is_empty()
                || (links[id] == id && node.children.is_empty() && !significant(&node, node.low))
            {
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
    Ok(())
}
