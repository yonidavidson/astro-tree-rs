use numpy::PyReadonlyArray1;
use pyo3::{exceptions::PyValueError, prelude::*};

const EMPTY: usize = usize::MAX;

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
    data: PyReadonlyArray1<f64>,
    order: PyReadonlyArray1<i64>,
    shape: Vec<usize>,
    min_npix: usize,
    delta: f64,
    single: bool,
) -> PyResult<Vec<(usize, Vec<usize>, Vec<usize>)>> {
    let x = data.as_slice()?;
    let order = order.as_slice()?;
    if !(2..=3).contains(&shape.len()) || shape.contains(&0)
        || shape.iter().try_fold(1usize, |s, n| s.checked_mul(*n)) != Some(x.len()) {
        return Err(PyValueError::new_err("invalid shape"));
    }
    let significant = |node: &Node, level: f64| {
        let diff = node.peak - level;
        node.pixels.len() >= min_npix && if single {
            diff as f32 >= delta as f32
        } else { diff >= delta }
    };
    let mut owner = vec![EMPTY; x.len()];
    let mut links = Vec::new();
    let mut nodes: Vec<Node> = Vec::new();
    let mut adjacent = Vec::with_capacity(6);
    let mut absorb = Vec::with_capacity(6);
    for &raw in order {
        let p = raw as usize;
        if p >= x.len() || owner[p] != EMPTY {
            return Err(PyValueError::new_err("invalid pixel order"));
        }
        let level = x[p];
        adjacent.clear();
        let mut visit = |j: usize| {
            if owner[j] != EMPTY {
                adjacent.push(root(owner[j], &mut links));
            }
        };
        let mut stride = 1;
        for &size in shape.iter().rev() {
            let coord = (p / stride) % size;
            if coord > 0 { visit(p - stride); }
            if coord + 1 < size { visit(p + stride); }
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
                } else { true }
            });
        }
        let target = match adjacent.len() {
            0 if !absorb.is_empty() => absorb.pop().unwrap(),
            1 => adjacent[0],
            _ => {
                let id = nodes.len();
                links.push(id);
                for &child in &adjacent { links[child] = id; }
                nodes.push(Node { pixels: vec![], children: adjacent.clone(), peak: level, low: level });
                id
            }
        };
        owner[p] = target;
        nodes[target].pixels.push(p);
        nodes[target].low = level;
        for &i in &absorb {
            links[i] = target;
            let pixels = std::mem::take(&mut nodes[i].pixels);
            nodes[target].pixels.extend(pixels);
            nodes[target].peak = nodes[target].peak.max(nodes[i].peak);
        }
    }
    Ok(nodes.into_iter().enumerate().filter_map(|(id, node)| {
        if node.pixels.is_empty() || (links[id] == id && node.children.is_empty()
            && !significant(&node, node.low)) {
            None
        } else {
            Some((id, node.pixels, node.children))
        }
    }).collect())
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(grow, m)?)?;
    Ok(())
}
