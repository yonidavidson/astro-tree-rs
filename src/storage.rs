use flate2::{write::ZlibEncoder, Compression};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use std::io::Write;

// The HDF5 shuffle filter groups bytes of equal significance before zlib.
// File access stays on the caller thread. Workers only touch owned buffers.
#[pyfunction]
pub fn encode(py: Python<'_>, input: Vec<Py<PyBytes>>, width: usize) -> PyResult<Vec<Py<PyBytes>>> {
    if !matches!(width, 1 | 2 | 4 | 8) || input.len() > 64 {
        return Err(PyValueError::new_err("invalid HDF5 chunk batch"));
    }
    let data: Vec<_> = input.iter().map(|p| p.as_bytes(py)).collect();
    if data.iter().any(|bytes| bytes.len() % width != 0) {
        return Err(PyValueError::new_err("incomplete pixel"));
    }
    let chunks = py.detach(|| {
        std::thread::scope(|scope| {
            let handles: Vec<_> = data
                .into_iter()
                .map(|bytes| {
                    scope.spawn(move || {
                        let mut buf = vec![0; bytes.len()];
                        let n = bytes.len() / width;
                        for i in 0..width {
                            for (out, x) in buf[i * n..(i + 1) * n]
                                .iter_mut()
                                .zip(bytes.chunks_exact(width))
                            {
                                *out = x[i];
                            }
                        }
                        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
                        encoder.write_all(&buf)?;
                        encoder.finish()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| std::io::Error::other("compression thread failed"))?
                })
                .collect::<std::io::Result<Vec<_>>>()
        })
    })?;
    Ok(chunks
        .iter()
        .map(|chunk| PyBytes::new(py, chunk).unbind())
        .collect())
}

// FITS image HDUs are big endian and padded to blocks of 2880 bytes.
#[pyclass]
pub struct FitsWriter {
    out: std::io::BufWriter<std::fs::File>,
    remaining: usize,
    padding: usize,
}
#[pymethods]
impl FitsWriter {
    #[new]
    fn new(path: std::path::PathBuf) -> PyResult<Self> {
        let file = std::fs::File::create_new(path)?;
        Ok(Self {
            out: std::io::BufWriter::new(file),
            remaining: 0,
            padding: 0,
        })
    }
    fn header(&mut self, header: &[u8], length: usize) -> PyResult<()> {
        if self.remaining != 0 || header.len() % 2880 != 0 {
            return Err(PyValueError::new_err("incomplete FITS HDU"));
        }
        self.out.write_all(header)?;
        self.remaining = length;
        self.padding = (2880 - length % 2880) % 2880;
        Ok(())
    }
    fn write(&mut self, data: &[u8], swap: usize) -> PyResult<()> {
        if !matches!(swap, 1 | 2 | 4 | 8) || data.len() % swap != 0 || data.len() > self.remaining {
            return Err(PyValueError::new_err("invalid FITS payload"));
        }
        if swap == 1 {
            self.out.write_all(data)?;
        } else {
            let mut buffer = data.to_vec();
            for pixel in buffer.chunks_exact_mut(swap) {
                pixel.reverse();
            }
            self.out.write_all(&buffer)?;
        }
        self.remaining -= data.len();
        if self.remaining == 0 {
            self.out.write_all(&[0; 2880][..self.padding])?;
            self.padding = 0;
        }
        Ok(())
    }
    fn finish(&mut self) -> PyResult<()> {
        if self.remaining != 0 {
            return Err(PyValueError::new_err("truncated FITS payload"));
        }
        self.out.flush()?;
        Ok(())
    }
}
