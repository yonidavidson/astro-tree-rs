// Each axis has ordinary and half-shifted moments. Choosing the shorter
// bounding span after subtree reduction matches astrodendro's wrap rule.
use numpy::{PyArray2, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

const WIDTH: usize = 30;
type Row = [f64; WIDTH];

fn initial() -> Row {
    let mut r = [0.; WIDTH];
    for i in (2..26).step_by(4) {
        r[i] = f64::INFINITY;
        r[i + 1] = f64::NEG_INFINITY;
    }
    r
}

fn combine(a: &mut Row, b: &Row) {
    for k in 26..30 {
        a[k] += b[k];
    }
    a[0] += b[0];
    a[1] += b[1];
    for i in (2..26).step_by(4) {
        a[i] = a[i].min(b[i]);
        a[i + 1] = a[i + 1].max(b[i + 1]);
        a[i + 2] += b[i + 2];
        a[i + 3] += b[i + 3];
    }
}

fn scan(
    data: &[f64],
    labels: &[i32],
    offset: usize,
    shape: &[usize],
    size: usize,
) -> Result<Vec<Row>, &'static str> {
    let mut result = vec![initial(); size];
    for (i, (&value, &label)) in data.iter().zip(labels).enumerate() {
        if label == -1 {
            continue;
        }
        let r = result.get_mut(label as usize).ok_or("invalid label")?;
        r[0] += 1.;
        r[1] += value;
        let mut horizontal = [0.; 2];
        let mut pos = i + offset;
        for (axis, &width) in shape.iter().rev().enumerate() {
            let x = pos % width;
            pos /= width;
            let wrapped = if x < width.div_ceil(2) { x + width } else { x };
            for (j, t) in [x, wrapped].iter().enumerate() {
                let base = 2 + 8 * axis + 4 * j;
                let t = *t as f64;
                if axis == 0 {
                    horizontal[j] = value * t;
                } else if axis == 1 {
                    for (k, x) in horizontal.iter().enumerate() {
                        r[26 + j * 2 + k] += x * t;
                    }
                }
                r[base] = r[base].min(t);
                r[base + 1] = r[base + 1].max(t);
                r[base + 2] += value * t;
                r[base + 3] += value * t * t;
            }
        }
    }
    Ok(result)
}

#[pyfunction]
pub fn moments<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<f64>,
    labels: PyReadonlyArray1<i32>,
    offset: usize,
    shape: Vec<usize>,
    size: usize,
    workers: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (x, y) = (data.as_slice()?, labels.as_slice()?);
    let total = shape
        .iter()
        .try_fold(1usize, |a, b| a.checked_mul(*b))
        .unwrap_or(0);
    if !(2..=3).contains(&shape.len())
        || x.len() != y.len()
        || x.is_empty()
        || offset > total
        || x.len() > total - offset
        || size > total
        || !(1..=64).contains(&workers)
    {
        return Err(PyValueError::new_err("invalid moment layout"));
    }
    // Limit additional per-thread moment tables to 128 MiB.
    let budget = (128 << 20) / std::mem::size_of::<Row>();
    let n = workers
        .min(x.len().div_ceil(65536))
        .min(1 + budget / size.max(1));
    let step = x.len().div_ceil(n);
    let rows =
        std::thread::scope(|scope| -> Result<_, &'static str> {
            let mut handles = Vec::new();
            let dims = &shape;
            for start in (step..x.len()).step_by(step) {
                let end = (start + step).min(x.len());
                handles.push(scope.spawn(move || {
                    scan(&x[start..end], &y[start..end], offset + start, dims, size)
                }));
            }
            let mut out = scan(&x[..step], &y[..step], offset, dims, size)?;
            for handle in handles {
                let part = handle.join().map_err(|_| "catalog worker failed")??;
                for (a, b) in out.iter_mut().zip(&part) {
                    combine(a, b);
                }
            }
            Ok(out)
        })
        .map_err(PyValueError::new_err)?;
    let a = numpy::ndarray::Array2::from_shape_vec((size, WIDTH), rows.into_flattened())
        .map_err(|_| PyValueError::new_err("invalid moment result"))?;
    Ok(PyArray2::from_owned_array(py, a))
}
