// Sparse 2-D mosaics often have sources crossing every horizontal cut.
// At each seam, flood only foreground reachable from the row above.
// Assign the whole reachable part to the upper stripe. If a component
// touches the far edge of the halo, retry elsewhere or abandon this path.
use super::process;
use crate::indexed::Row;
use pyo3::{exceptions::PyValueError, prelude::*};

struct Stripe {
    start: usize,
    end: usize,
    order: Vec<u32>,
}

fn seam(p: &[i64], cut: usize, width: usize, depth: usize) -> Option<(usize, Vec<bool>)> {
    let lo = p.partition_point(|&x| (x as usize) < cut);
    let hi = p.partition_point(|&x| (x as usize) < cut + depth * width);
    let mut mask = vec![0u8; depth * width];
    for &x in &p[lo..hi] {
        mask[x as usize - cut] = 1;
    }
    let mut stack = Vec::new();
    for &x in p[..lo]
        .iter()
        .rev()
        .take_while(|&&x| x as usize >= cut - width)
    {
        let i = x as usize - (cut - width);
        if mask[i] == 1 {
            stack.push(i);
            mask[i] = 2;
        }
    }
    while let Some(i) = stack.pop() {
        if i >= mask.len() - width {
            return None;
        }
        let mut visit = |j| {
            if mask[j] == 1 {
                mask[j] = 2;
                stack.push(j)
            }
        };
        if i >= width {
            visit(i - width);
        }
        visit(i + width);
        if i % width != 0 {
            visit(i - 1);
        }
        if i % width + 1 < width {
            visit(i + 1);
        }
    }
    Some((
        lo,
        p[lo..hi]
            .iter()
            .map(|&x| mask[x as usize - cut] == 2)
            .collect(),
    ))
}

pub(super) fn grow(
    p: &[i64],
    order: &[i64],
    out: &mut [u32],
    width: usize,
    min_npix: usize,
    delta: f64,
    workers: usize,
    v: &(dyn Fn(usize) -> f64 + Sync),
    single: bool,
) -> PyResult<Option<(Vec<Row>, usize)>> {
    let height = out.len() / width;
    // Limit scratch space per concurrent stripe, including the halo.
    let rows = (height / workers).min((10_485_760 / width).min(1024));
    if rows < 64 || p.len() > u32::MAX as usize || height.div_ceil(rows) > 254 {
        return Ok(None);
    }
    let depth = (rows / 3).min(160);
    let mut stripes = vec![];
    let mut dest = vec![0u8; p.len()];
    let mut start = 0;
    let mut cursor = 0;
    for target in (rows..height).step_by(rows) {
        if target + depth >= height {
            break;
        }
        let Some((cut, (lo, upper))) = [
            target,
            target - rows / 4,
            target + rows / 4,
            target - rows / 8,
            target + rows / 8,
        ]
        .into_iter()
        .filter(|&r| r + depth < height)
        .map(|r| r * width)
        .find_map(|c| seam(p, c, width, depth).map(|s| (c, s))) else {
            // A broad source may span the entire search band. Allow
            // one wider stripe before reverting to global growth.
            if target * width - start > rows * width * 2 {
                return Ok(None);
            }
            continue;
        };
        stripes.push(Stripe {
            start,
            end: cut + depth * width,
            order: Vec::new(),
        });
        let next = stripes.len() as u8;
        dest[cursor..lo].fill(next - 1);
        cursor = lo + upper.len();
        for (id, yes) in dest[lo..cursor].iter_mut().zip(upper) {
            *id = if yes { next - 1 } else { next };
        }
        start = cut;
    }
    if stripes.is_empty() {
        return Ok(None);
    }
    stripes.push(Stripe {
        start,
        end: out.len(),
        order: Vec::new(),
    });
    dest[cursor..].fill((stripes.len() - 1) as u8);
    for &i in order {
        stripes[dest[i as usize] as usize].order.push(i as u32);
    }
    drop(dest);
    let n = stripes.iter().filter(|s| !s.order.is_empty()).count();
    if n < 2 {
        return Ok(None);
    }
    let mut rows_out = Vec::new();
    // Accumulate only foreground IDs. Never dirty the entire mapped
    // output for initialization or revisit it for global renumbering.
    let mut selected = vec![u32::MAX; p.len()];
    for batch in stripes.chunks(workers.min(8)) {
        let results = std::thread::scope(|scope| -> PyResult<Vec<_>> {
            let mut jobs = vec![];
            for s in batch {
                jobs.push(scope.spawn(move || {
                    let mut owner = vec![u32::MAX; s.end - s.start];
                    let samples = s
                        .order
                        .iter()
                        .rev()
                        .map(|&i| (p[i as usize] as usize - s.start, v(i as usize)));
                    let nodes = process(
                        &[owner.len() / width, width],
                        &[false, false],
                        min_npix,
                        delta,
                        single,
                        &mut owner,
                        samples,
                        false,
                        1,
                    )?;
                    Ok::<_, PyErr>((owner, nodes))
                }));
            }
            jobs.into_iter()
                .map(|j| {
                    j.join()
                        .map_err(|_| PyValueError::new_err("stripe worker failed"))?
                })
                .collect()
        })?;
        for (s, (owner, nodes)) in batch.iter().zip(results) {
            let base = rows_out.len();
            for node in nodes.into_iter().filter(|n| n.count > 0) {
                rows_out.push((
                    node.smallest + base,
                    node.first + s.start,
                    node.low,
                    node.peak,
                    node.children
                        .into_iter()
                        .map(|c| c + base)
                        .collect::<Vec<_>>(),
                ));
            }
            if rows_out.len() > i32::MAX as usize {
                return Err(PyValueError::new_err("too many structures"));
            }
            // Read in spatial order to keep the output file sequential.
            let lo = p.partition_point(|&x| (x as usize) < s.start);
            for (i, &x) in p[lo..]
                .iter()
                .take_while(|&&x| (x as usize) < s.end)
                .enumerate()
            {
                let label = owner[x as usize - s.start];
                if label != u32::MAX {
                    selected[lo + i] = label + base as u32;
                }
            }
        }
    }
    // Overlapping windows interleave structure IDs. Restore global
    // first-pixel rank, retaining child-first row order for catalog reduction.
    let mut rank = vec![usize::MAX; rows_out.len()];
    let mut next = 0;
    for id in &mut selected {
        if *id != u32::MAX {
            let r = &mut rank[*id as usize];
            if *r == usize::MAX {
                *r = next;
                next += 1;
            }
            *id = *r as u32;
        }
    }
    let mut start = 0;
    for (&x, label) in p.iter().zip(selected) {
        let x = x as usize;
        out[start..x].fill(u32::MAX);
        out[x] = label;
        start = x + 1;
    }
    out[start..].fill(u32::MAX);
    for (i, _, _, _, children) in &mut rows_out {
        *i = rank[*i];
        for child in children {
            *child = rank[*child];
        }
    }
    Ok(Some((rows_out, n)))
}
