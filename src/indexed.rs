// Directly gather from the selected samples in NumPy permutation order.
// Position indices are strictly increasing before sorting. A cut is safe
// iff no face-neighbour pair straddles it, including periodic boundaries.
use super::{parallel_pixels, process};
use numpy::{PyReadonlyArray1, PyReadwriteArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

pub(super) type Row = (usize, usize, f64, f64, Vec<usize>);

fn disconnected(p: &[i64], split: usize, stride: usize) -> bool {
    let mut a = p.partition_point(|&v| (v as usize) < split - stride);
    let mut b = p.partition_point(|&v| (v as usize) < split);
    let end = b;
    while a < end && b < p.len() {
        match (p[a] as usize + stride).cmp(&(p[b] as usize)) {
            std::cmp::Ordering::Less => a += 1,
            std::cmp::Ordering::Greater => b += 1,
            std::cmp::Ordering::Equal => return false,
        }
    }
    true
}

fn boundaries(p: &[i64], stride: usize, length: usize, workers: usize) -> Vec<usize> {
    let mut cuts = vec![0];
    // Balance selected samples. Bound repeat scans of the shared permutation.
    let count = workers.min(8).min(p.len() / 32768);
    for k in 1..count {
        let target = p[p.len() * k / count] as usize / stride;
        for distance in 0..8 {
            let row = if distance % 2 == 0 {
                target.saturating_sub(distance / 2)
            } else {
                target + distance.div_ceil(2)
            };
            if row >= length / stride {
                continue;
            }
            let cut = row * stride;
            if cut > *cuts.last().unwrap()
                && cut > p[0] as usize
                && cut <= p[p.len() - 1] as usize
                && disconnected(p, cut, stride)
            {
                cuts.push(cut);
                break;
            }
        }
    }
    cuts.push(length);
    cuts
}

#[pyfunction]
pub fn indexed(
    values: &Bound<'_, PyAny>,
    positions: PyReadonlyArray1<i64>,
    permutation: PyReadonlyArray1<i64>,
    mut owner: PyReadwriteArray1<u32>,
    shape: Vec<usize>,
    periodic: Vec<bool>,
    min_npix: usize,
    delta: f64,
    workers: usize,
    disk: bool,
) -> PyResult<(Vec<Row>, usize)> {
    let p = positions.as_slice()?;
    let order = permutation.as_slice()?;
    let out = owner.as_slice_mut()?;
    if !(2..=3).contains(&shape.len())
        || shape.contains(&0)
        || shape.iter().try_fold(1usize, |a, b| a.checked_mul(*b)) != Some(out.len())
        || periodic.len() != shape.len()
        || !(1..=64).contains(&workers)
        || order.len() != p.len()
        || p.windows(2).any(|v| v[0] >= v[1])
        || p.first().is_some_and(|&v| v < 0)
        || p.last().is_some_and(|&v| v as usize >= out.len())
        || order.iter().any(|&i| i as usize >= p.len())
    {
        return Err(PyValueError::new_err("invalid indexed tree layout"));
    }
    let stride = out.len() / shape[0];
    let cuts = boundaries(p, stride, out.len(), if periodic[0] { 1 } else { workers });
    let n = cuts.len() - 1;
    let mut run =
        |len: usize, value: &(dyn Fn(usize) -> f64 + Sync), single: bool| -> PyResult<_> {
            if len != p.len() {
                return Err(PyValueError::new_err("sample count mismatch"));
            }
            if n == 1 {
                if (workers > 1 || disk)
                    && shape.len() == 2
                    && !periodic.iter().any(|&x| x)
                    && p.len() >= 65536
                    && p.len() <= out.len() / 4
                {
                    if let Some(result) = super::stripes::grow(
                        p, order, out, stride, min_npix, delta, workers, value, single,
                    )? {
                        return Ok(result);
                    }
                }
                if let Some(result) = connected(
                    p, order, out, &shape, &periodic, min_npix, delta, workers, value, single,
                )? {
                    return Ok(result);
                }
            }
            let inner = if n == 1 { workers } else { 1 };
            let grow = |labels: &mut [u32], start: usize| -> PyResult<Vec<Row>> {
                let mut dims = shape.clone();
                dims[0] = labels.len() / stride;
                let lo = p.partition_point(|&v| (v as usize) < start);
                let hi = p.partition_point(|&v| (v as usize) < start + labels.len());
                // Gather a cache-sized batch before neighbour traversal. Independent
                // reads can overlap without materializing two full sorted buffers.
                let mut chunks = order.chunks(4096).rev();
                let mut batch = Vec::with_capacity(4096);
                let iter = std::iter::from_fn(|| loop {
                    if let Some(sample) = batch.pop() {
                        return Some(sample);
                    }
                    for &idx in chunks.next()? {
                        let i = idx as usize;
                        if (lo..hi).contains(&i) {
                            batch.push((p[i] as usize - start, value(i)));
                        }
                    }
                });
                parallel_pixels(labels, inner, |part| part.fill(u32::MAX));
                let nodes = process(
                    &dims, &periodic, min_npix, delta, single, labels, iter, false, inner,
                )?;
                Ok(nodes
                    .into_iter()
                    .filter(|node| node.count > 0)
                    .map(|node| {
                        (
                            node.smallest,
                            node.first + start,
                            node.low,
                            node.peak,
                            node.children,
                        )
                    })
                    .collect())
            };
            let groups = if n == 1 {
                vec![grow(out, 0)?]
            } else {
                std::thread::scope(|scope| -> PyResult<Vec<_>> {
                    let mut jobs = Vec::new();
                    let mut rest = &mut out[..];
                    for pair in cuts.windows(2) {
                        let (slice, tail) = rest.split_at_mut(pair[1] - pair[0]);
                        rest = tail;
                        let f = &grow;
                        jobs.push(scope.spawn(move || f(slice, pair[0])));
                    }
                    jobs.into_iter()
                        .map(|job| {
                            job.join()
                                .map_err(|_| PyValueError::new_err("growth worker failed"))?
                        })
                        .collect()
                })?
            };
            // IDs rank the smallest flat index in each structure. Disjoint
            // contiguous slabs therefore need just a prefix offset.
            if n == 1 {
                return Ok((groups.into_iter().next().unwrap(), 1));
            }
            let mut rows = Vec::new();
            for (k, mut group) in groups.into_iter().enumerate() {
                let base = rows.len();
                if base + group.len() > i32::MAX as usize {
                    return Err(PyValueError::new_err("too many structures"));
                }
                if base != 0 {
                    for label in &mut out[cuts[k]..cuts[k + 1]] {
                        if *label != u32::MAX {
                            *label += base as u32;
                        }
                    }
                    for (id, _, _, _, kids) in &mut group {
                        *id += base;
                        for child in kids {
                            *child += base;
                        }
                    }
                }
                rows.append(&mut group);
            }
            Ok((rows, n))
        };

    if let Ok(x) = values.extract::<PyReadonlyArray1<u8>>() {
        let x = x.as_slice()?;
        run(x.len(), &|i| x[i] as f64, false)
    } else if let Ok(x) = values.extract::<PyReadonlyArray1<i8>>() {
        let x = x.as_slice()?;
        run(x.len(), &|i| x[i] as f64, false)
    } else if let Ok(x) = values.extract::<PyReadonlyArray1<u16>>() {
        let x = x.as_slice()?;
        run(x.len(), &|i| x[i] as f64, false)
    } else if let Ok(x) = values.extract::<PyReadonlyArray1<i16>>() {
        let x = x.as_slice()?;
        run(x.len(), &|i| x[i] as f64, false)
    } else if let Ok(x) = values.extract::<PyReadonlyArray1<u32>>() {
        let x = x.as_slice()?;
        run(x.len(), &|i| x[i] as f64, false)
    } else if let Ok(x) = values.extract::<PyReadonlyArray1<i32>>() {
        let x = x.as_slice()?;
        run(x.len(), &|i| x[i] as f64, false)
    } else if let Ok(x) = values.extract::<PyReadonlyArray1<f32>>() {
        let x = x.as_slice()?;
        run(x.len(), &|i| x[i] as f64, true)
    } else {
        let x = values.extract::<PyReadonlyArray1<f64>>()?;
        let x = x.as_slice()?;
        run(x.len(), &|i| x[i], false)
    }
}
// At a cut, a crossing edge can first appear at the lower of its
// endpoint intensities. Postpone that whole level, including all ties.
fn crossing(p: &[i64], cut: usize, stride: usize, v: &dyn Fn(usize) -> f64) -> f64 {
    let mut a = p.partition_point(|&x| (x as usize) < cut - stride);
    let mut b = p.partition_point(|&x| (x as usize) < cut);
    let end = b;
    let mut threshold = f64::NEG_INFINITY;
    while a < end && b < p.len() {
        match (p[a] as usize + stride).cmp(&(p[b] as usize)) {
            std::cmp::Ordering::Less => a += 1,
            std::cmp::Ordering::Greater => b += 1,
            std::cmp::Ordering::Equal => {
                threshold = threshold.max(v(a).min(v(b)));
                a += 1;
                b += 1;
            }
        }
    }
    threshold
}

fn connected(
    p: &[i64],
    order: &[i64],
    out: &mut [u32],
    shape: &[usize],
    periodic: &[bool],
    min_npix: usize,
    delta: f64,
    workers: usize,
    v: &(dyn Fn(usize) -> f64 + Sync),
    single: bool,
) -> PyResult<Option<(Vec<Row>, usize)>> {
    let stride = out.len() / shape[0];
    let count = workers.min(8).min(p.len() / 32768).min(shape[0]);
    if count < 2 || periodic[0] {
        return Ok(None);
    }
    let mut cuts = vec![0];
    let mut level = f64::NEG_INFINITY;
    for k in 1..count {
        let target = p[p.len() * k / count] as usize / stride;
        let mut best = (f64::INFINITY, 0);
        for row in target.saturating_sub(4)..=(target + 4).min(shape[0] - 1) {
            let cut = row * stride;
            if cut <= *cuts.last().unwrap() || cut <= p[0] as usize || cut > p[p.len() - 1] as usize
            {
                continue;
            }
            let threshold = crossing(p, cut, stride, v);
            if threshold < best.0 {
                best = (threshold, cut);
            }
        }
        if best.1 > 0 && best.0 < v(order[order.len() / 2] as usize) {
            cuts.push(best.1);
            level = level.max(best.0);
        }
    }
    if cuts.len() == 1 {
        return Ok(None);
    }
    cuts.push(out.len());
    let late = order.partition_point(|&i| v(i as usize) <= level);
    let groups = std::thread::scope(|scope| -> PyResult<Vec<_>> {
        let mut jobs = Vec::new();
        let mut rest = &mut out[..];
        for range in cuts.windows(2) {
            let start = range[0];
            let (slice, tail) = rest.split_at_mut(range[1] - start);
            rest = tail;
            let mut dims = shape.to_vec();
            dims[0] = slice.len() / stride;
            jobs.push(scope.spawn(move || {
                slice.fill(u32::MAX);
                let lo = p.partition_point(|&x| (x as usize) < start);
                let hi = p.partition_point(|&x| (x as usize) < range[1]);
                let samples = order[late..].iter().rev().filter_map(|&idx| {
                    let i = idx as usize;
                    (lo..hi).contains(&i).then(|| (p[i] as usize - start, v(i)))
                });
                super::advance(
                    &dims,
                    periodic,
                    min_npix,
                    delta,
                    single,
                    slice,
                    samples,
                    false,
                    1,
                    super::Forest::default(),
                    false,
                )
            }));
        }
        jobs.into_iter()
            .map(|j| {
                j.join()
                    .map_err(|_| PyValueError::new_err("prefix growth failed"))?
            })
            .collect()
    })?;
    let mut state = super::Forest::default();
    for (k, mut group) in groups.into_iter().enumerate() {
        let base = state.nodes.len();
        if base + group.nodes.len() > i32::MAX as usize {
            return Err(PyValueError::new_err("too many structures"));
        }
        for node in &mut group.nodes {
            node.first += cuts[k];
            node.smallest += cuts[k];
            for c in &mut node.children {
                *c += base;
            }
        }
        for id in &mut out[cuts[k]..cuts[k + 1]] {
            if *id != u32::MAX {
                *id += base as u32;
            }
        }
        state.nodes.append(&mut group.nodes);
        state
            .links
            .extend(group.links.into_iter().map(|i| i + base));
        state
            .redirect
            .extend(group.redirect.into_iter().map(|i| i + base));
    }
    let tail = order[..late]
        .iter()
        .rev()
        .map(|&idx| (p[idx as usize] as usize, v(idx as usize)));
    let finished = super::advance(
        shape, periodic, min_npix, delta, single, out, tail, false, workers, state, true,
    )?;
    Ok(Some((
        finished
            .nodes
            .into_iter()
            .filter(|n| n.count > 0)
            .map(|n| (n.smallest, n.first, n.low, n.peak, n.children))
            .collect(),
        cuts.len() - 1,
    )))
}

// NumPy's own numeric argsort normally allocates an intp array. Supply
// a writable memory map for that buffer, using the same dtype quicksort.
#[pyfunction]
pub fn mapped_sort(
    values: &Bound<'_, PyAny>,
    mut permutation: PyReadwriteArray1<isize>,
) -> PyResult<()> {
    use numpy::{PyArrayDescrMethods, PyUntypedArrayMethods};
    let dst = permutation.as_slice_mut()?;
    fn sort<T: numpy::Element>(x: PyReadonlyArray1<T>, dst: &mut [isize]) -> PyResult<()> {
        let data = x.as_slice()?;
        if data.len() != dst.len() || !data.as_ptr().is_aligned() || !dst.as_ptr().is_aligned() {
            return Err(PyValueError::new_err("invalid argsort buffer"));
        }
        if dst.is_empty() {
            return Ok(());
        }
        for (i, d) in dst.iter_mut().enumerate() {
            *d = i as isize;
        }
        // SAFETY: only native, contiguous numeric buffers are accepted.
        // NumPy borrows both arrays for this call, with exclusive access
        // to the aligned, equal-length intp output. Numeric argsort reads
        // the values and reorders only the indices. The GIL stays held.
        unsafe {
            let funcs = numpy::npyffi::PY_ARRAY_API
                ._PyDataType_GetArrFuncs(x.py(), x.dtype().as_dtype_ptr());
            let f = funcs
                .as_ref()
                .and_then(|a| a.argsort[0])
                .ok_or_else(|| PyValueError::new_err("NumPy quicksort unavailable"))?;
            if f(
                data.as_ptr().cast_mut().cast(),
                dst.as_mut_ptr(),
                dst.len() as isize,
                x.as_ptr().cast(),
            ) != 0
            {
                return Err(PyValueError::new_err("NumPy indirect sort failed"));
            }
        }
        Ok(())
    }
    if let Ok(x) = values.extract::<PyReadonlyArray1<u8>>() {
        sort(x, dst)
    } else if let Ok(x) = values.extract::<PyReadonlyArray1<i8>>() {
        sort(x, dst)
    } else if let Ok(x) = values.extract::<PyReadonlyArray1<u16>>() {
        sort(x, dst)
    } else if let Ok(x) = values.extract::<PyReadonlyArray1<i16>>() {
        sort(x, dst)
    } else if let Ok(x) = values.extract::<PyReadonlyArray1<u32>>() {
        sort(x, dst)
    } else if let Ok(x) = values.extract::<PyReadonlyArray1<i32>>() {
        sort(x, dst)
    } else if let Ok(x) = values.extract::<PyReadonlyArray1<f32>>() {
        sort(x, dst)
    } else {
        sort(values.extract::<PyReadonlyArray1<f64>>()?, dst)
    }
}
