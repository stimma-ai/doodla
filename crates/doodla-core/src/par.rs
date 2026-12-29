//! The only place doodla uses threads.
//!
//! Every helper splits work into pieces whose boundaries depend only on the data size,
//! never on the thread count, and each piece writes disjoint memory. Results are
//! therefore identical for any number of threads. Swap this module's internals for a
//! sequential version to build without threads.

use rayon::prelude::*;

/// Calls `f(y, row)` for every row of an interleaved buffer, in parallel.
/// `row_len` is the number of elements in one row.
pub fn rows_mut<T: Send>(data: &mut [T], row_len: usize, f: impl Fn(usize, &mut [T]) + Sync + Send) {
    if row_len == 0 {
        return;
    }
    data.par_chunks_mut(row_len).enumerate().for_each(|(y, row)| f(y, row));
}

/// Like [`rows_mut`], with per-worker scratch state made by `init` and reused across rows.
/// The scratch must not carry results from one row to the next.
pub fn rows_mut_init<T: Send, S>(
    data: &mut [T],
    row_len: usize,
    init: impl Fn() -> S + Sync + Send,
    f: impl Fn(&mut S, usize, &mut [T]) + Sync + Send,
) {
    if row_len == 0 {
        return;
    }
    data.par_chunks_mut(row_len).enumerate().for_each_init(&init, |s, (y, row)| f(s, y, row));
}

/// Calls `f(y0, band)` on horizontal bands of `band_rows` rows each, in parallel.
/// `band` holds `band_rows * row_len` elements (fewer for the last band).
pub fn bands_mut<T: Send>(data: &mut [T], row_len: usize, band_rows: usize, f: impl Fn(usize, &mut [T]) + Sync + Send) {
    if row_len == 0 {
        return;
    }
    let band_rows = band_rows.max(1);
    data.par_chunks_mut(row_len * band_rows).enumerate().for_each(|(i, band)| f(i * band_rows, band));
}

/// Two buffers walked row by row together: `f(y, a_row, b_row)`.
pub fn rows_zip_mut<A: Send, B: Sync>(
    a: &mut [A],
    a_row: usize,
    b: &[B],
    b_row: usize,
    f: impl Fn(usize, &mut [A], &[B]) + Sync + Send,
) {
    if a_row == 0 || b_row == 0 {
        return;
    }
    a.par_chunks_mut(a_row).zip(b.par_chunks(b_row)).enumerate().for_each(|(y, (ra, rb))| f(y, ra, rb));
}

/// Two mutable buffers walked row by row together: `f(y, a_row, b_row)`.
pub fn rows_zip_mut_both<A: Send, B: Send>(
    a: &mut [A],
    a_row: usize,
    b: &mut [B],
    b_row: usize,
    f: impl Fn(usize, &mut [A], &mut [B]) + Sync + Send,
) {
    if a_row == 0 || b_row == 0 {
        return;
    }
    a.par_chunks_mut(a_row).zip(b.par_chunks_mut(b_row)).enumerate().for_each(|(y, (ra, rb))| f(y, ra, rb));
}

/// Maps `0..n` to a vector in parallel, preserving order.
pub fn map<R: Send>(n: usize, f: impl Fn(usize) -> R + Sync + Send) -> Vec<R> {
    (0..n).into_par_iter().map(f).collect()
}

/// Splits a flat buffer into fixed chunks and processes them in parallel.
pub fn chunks_mut<T: Send>(data: &mut [T], chunk: usize, f: impl Fn(usize, &mut [T]) + Sync + Send) {
    data.par_chunks_mut(chunk.max(1)).enumerate().for_each(|(i, c)| f(i, c));
}

/// Deterministic parallel sum: fixed-size chunks summed in parallel, then the chunk
/// sums added in order.
pub fn sum_f64(n: usize, f: impl Fn(usize) -> f64 + Sync + Send) -> f64 {
    const CHUNK: usize = 4096;
    let chunks = n.div_ceil(CHUNK);
    map(chunks, |c| {
        let end = ((c + 1) * CHUNK).min(n);
        (c * CHUNK..end).map(&f).sum::<f64>()
    })
    .into_iter()
    .sum()
}

/// Runs two closures, possibly in parallel.
pub fn join<A: Send, B: Send>(a: impl FnOnce() -> A + Send, b: impl FnOnce() -> B + Send) -> (A, B) {
    rayon::join(a, b)
}

/// Runs `f` on a dedicated pool of `threads` workers. Used by determinism tests.
pub fn with_threads<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new().num_threads(threads.max(1)).build().expect("thread pool").install(f)
}

/// Exclusive mutable view of a vertical strip of columns `[x0 .. x0 + width)` across all
/// `height` rows of a row-major buffer.
pub struct StripMut<'a, T> {
    ptr: *mut T,
    row_stride: usize,
    width: usize,
    height: usize,
    _marker: std::marker::PhantomData<&'a mut [T]>,
}

// SAFETY: `strips_mut` creates strictly disjoint column ranges for each strip, so
// concurrent access to distinct `StripMut`s never aliases.
unsafe impl<T: Send> Send for StripMut<'_, T> {}

impl<T> StripMut<'_, T> {
    /// Number of elements per row in this strip.
    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Number of rows.
    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Immutable slice for row `y` of this strip.
    #[inline]
    pub fn row(&self, y: usize) -> &[T] {
        debug_assert!(y < self.height);
        // SAFETY: `y < self.height` and `[0..self.width)` lies within this strip's
        // exclusive column range inside the backing buffer.
        unsafe { std::slice::from_raw_parts(self.ptr.add(y * self.row_stride), self.width) }
    }

    /// Mutable slice for row `y` of this strip.
    #[inline]
    pub fn row_mut(&mut self, y: usize) -> &mut [T] {
        debug_assert!(y < self.height);
        // SAFETY: `y < self.height` and `[0..self.width)` lies within this strip's
        // exclusive column range inside the backing buffer.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(y * self.row_stride), self.width) }
    }
}

/// Splits a row-major buffer of `height` rows (each `row_stride` elements wide) into
/// disjoint vertical strips of `strip_width` elements and processes them in parallel
/// with per-worker scratch state.
pub fn strips_mut_init<T: Send, S>(
    data: &mut [T],
    row_stride: usize,
    height: usize,
    strip_width: usize,
    init: impl Fn() -> S + Sync + Send,
    f: impl Fn(&mut S, usize, &mut StripMut<'_, T>) + Sync + Send,
) {
    if row_stride == 0 || height == 0 {
        return;
    }
    assert_eq!(data.len(), row_stride * height, "strips_mut_init buffer length");
    let sw = strip_width.max(1);
    let n_strips = row_stride.div_ceil(sw);
    let base = data.as_mut_ptr() as usize;
    (0..n_strips).into_par_iter().for_each_init(&init, |s, idx| {
        let x0 = idx * sw;
        let width = (row_stride - x0).min(sw);
        let mut strip = StripMut {
            // SAFETY: `x0 < row_stride`, disjoint across `idx`, lifetime bounded by this closure.
            ptr: unsafe { (base as *mut T).add(x0) },
            row_stride,
            width,
            height,
            _marker: std::marker::PhantomData,
        };
        f(s, x0, &mut strip);
    });
}
