// Single threaded, no host imports. Include the same growth and pruning
// implementation as the wheel. Data are prepared by tools/browser_data.py.
use std::cell::RefCell;
type GrowthResult<T> = Result<T, &'static str>;
fn growth_error(s: &'static str) -> &'static str {
    s
}
fn parallel_pixels(p: &mut [u32], _: usize, apply: impl Fn(&mut [u32])) {
    apply(p)
}
include!("../src/tree.rs");

const SIZE: usize = 105 * 105 * 53;
struct View {
    input: Vec<(usize, f64)>,
    owner: Vec<u32>,
    // For each ID: peak position, peak, size, parent, leaf flag, v centroid.
    table: Vec<f64>,
}
impl View {
    fn new() -> Self {
        let input = include_bytes!(env!("L1448_SAMPLES"))
            .chunks_exact(8)
            .map(|a| {
                (
                    u32::from_le_bytes(a[..4].try_into().unwrap()) as usize,
                    f32::from_le_bytes(a[4..].try_into().unwrap()) as f64,
                )
            })
            .collect();
        Self {
            input,
            owner: vec![u32::MAX; SIZE],
            table: vec![],
        }
    }
    fn run(&mut self, cut: f32, min_size: usize) -> GrowthResult<usize> {
        self.owner.fill(u32::MAX);
        let end = self.input.partition_point(|&(_, v)| v > cut as f64);
        let selected = &self.input[..end];
        let nodes = process(
            &[53, 105, 105],
            &[false; 3],
            min_size,
            0.3,
            true,
            &mut self.owner,
            selected.iter().copied(),
            false,
            1,
        )?;
        let n = nodes.iter().filter(|a| a.count > 0).count();
        self.table = vec![0.; n * 6];
        for row in self.table.chunks_mut(6) {
            row[3] = -1.;
        }
        for a in nodes.iter().filter(|a| a.count > 0) {
            let i = 6 * a.smallest;
            self.table[i + 4] = a.children.is_empty() as u8 as f64;
            for &kid in &a.children {
                self.table[kid * 6 + 3] = a.smallest as f64;
            }
        }
        for &(pos, v) in selected {
            let id = self.owner[pos];
            if id == u32::MAX {
                continue;
            }
            let i = id as usize * 6;
            if v > self.table[i + 1] {
                self.table[i] = pos as f64;
                self.table[i + 1] = v;
            }
            self.table[i + 2] += v;
            self.table[i + 5] += v * ((pos / 11025) as f64);
        }
        for row in self.table.chunks_mut(6) {
            let z = row[5] / row[2];
            row[5] = (-9959.44378305 + (z + 188.) * 66.42361) / 1000.;
        }
        Ok(n)
    }
}
thread_local! {static VIEW: RefCell<View> = RefCell::new(View::new());}
#[no_mangle]
pub extern "C" fn run(cut: f32, size: usize) -> usize {
    VIEW.with(|v| v.borrow_mut().run(cut, size).unwrap())
}
#[no_mangle]
pub extern "C" fn table() -> *const f64 {
    VIEW.with(|v| v.borrow().table.as_ptr())
}
#[no_mangle]
pub extern "C" fn labels() -> *const u32 {
    VIEW.with(|v| v.borrow().owner.as_ptr())
}
