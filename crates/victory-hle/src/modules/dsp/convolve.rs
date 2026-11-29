//! The DSP's convolution, computed on the CPU.
//!
//! The title hands over each impulse response already in the coprocessor's
//! layout. Read from the responses the retail title passes to `XDspActivate`
//! (every block below checked against its neighbours): blocks of 2048 floats, each
//! the unscaled 2048-point FFT of a 2048-sample window of the response that
//! starts one block (1024 samples) before that block's own 1024 samples
//! (window k covers samples (k-1)*1024 .. (k+1)*1024, zeros before 0). The
//! bins are interleaved re/im, 0 to 1023 in natural order; bin 0's imaginary
//! slot is 0 (the Nyquist bin is not kept). A last block that starts with
//! the word 0xFFFFACE1 holds the hardware's schedule and is not response data.
//!
//! With windows like that, an input block zero-padded to 2048 samples and
//! multiplied with window k gives, in the second half of the inverse FFT,
//! that block's part of the output k blocks later: each output block is the
//! second half of IFFT(sum over k of X[t-k] * H[k]) / 2048. How the hardware
//! scales its result is not known; `dsp::GAIN` makes up for it.

const N: usize = 2048;
const B: usize = 1024;
const TRAILER: u32 = 0xFFFF_ACE1;

/// A complex radix-2 FFT of 2048 points.
struct Fft {
    /// The bit-reversal permutation as the pairs it swaps, each pair once.
    swaps: Vec<(u16, u16)>,
    /// The twiddles stage by stage, each stage's in the order it uses them:
    /// the stage whose groups hold `half` butterflies reads `half..2 * half`.
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
}

fn fft() -> &'static Fft {
    static FFT: std::sync::OnceLock<Fft> = std::sync::OnceLock::new();
    FFT.get_or_init(|| {
        let bits = N.trailing_zeros();
        let swaps = (0..N)
            .map(|i| (i, i.reverse_bits() >> (usize::BITS - bits)))
            .filter(|&(i, j)| i < j)
            .map(|(i, j)| (i as u16, j as u16))
            .collect();
        let (cos, sin): (Vec<f32>, Vec<f32>) = (0..N / 2)
            .map(|k| {
                let a = -2.0 * std::f64::consts::PI * k as f64 / N as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .unzip();
        // the same values as one table read at a stride, laid out in a row
        let (mut tw_re, mut tw_im) = (vec![0f32; N], vec![0f32; N]);
        let mut half = 1;
        while half < N {
            let step = N / (2 * half);
            for k in 0..half {
                tw_re[half + k] = cos[k * step];
                tw_im[half + k] = sin[k * step];
            }
            half *= 2;
        }
        Fft { swaps, tw_re, tw_im }
    })
}

impl Fft {
    /// In place; `inverse` flips the sign of the exponent and does not scale.
    fn run(&self, re: &mut [f32; N], im: &mut [f32; N], inverse: bool) {
        for &(i, j) in &self.swaps {
            let (i, j) = (usize::from(i), usize::from(j));
            re.swap(i, j);
            im.swap(i, j);
        }
        let sign = if inverse { -1.0 } else { 1.0 };
        let mut half = 1;
        while half < N {
            let (wr, wi) = (&self.tw_re[half..2 * half], &self.tw_im[half..2 * half]);
            for (gr, gi) in re.chunks_exact_mut(2 * half).zip(im.chunks_exact_mut(2 * half)) {
                let (ar, br) = gr.split_at_mut(half);
                let (ai, bi) = gi.split_at_mut(half);
                butterflies(ar, ai, br, bi, wr, wi, sign);
            }
            half *= 2;
        }
    }
}

/// One group's butterflies: `a` is its first half, `b` its second, `w` the
/// stage's twiddles (the imaginary parts times `sign`). The arithmetic of one
/// butterfly at a time, on slices of one length with no bounds checks in the
/// loop, so the compiler does several butterflies per instruction.
fn butterflies(
    ar: &mut [f32],
    ai: &mut [f32],
    br: &mut [f32],
    bi: &mut [f32],
    wr: &[f32],
    wi: &[f32],
    sign: f32,
) {
    let n = ar.len();
    let (ai, br, bi, wr, wi) = (&mut ai[..n], &mut br[..n], &mut bi[..n], &wr[..n], &wi[..n]);
    for k in 0..n {
        let (cr, ci) = (wr[k], sign * wi[k]);
        let (tr, ti) = (br[k] * cr - bi[k] * ci, br[k] * ci + bi[k] * cr);
        br[k] = ar[k] - tr;
        bi[k] = ai[k] - ti;
        ar[k] += tr;
        ai[k] += ti;
    }
}

/// `y += x * h`, complex, bin by bin.
fn mac(yr: &mut [f32], yi: &mut [f32], xr: &[f32], xi: &[f32], hr: &[f32], hi: &[f32]) {
    let n = yr.len();
    let (yi, xr, xi, hr, hi) = (&mut yi[..n], &xr[..n], &xi[..n], &hr[..n], &hi[..n]);
    for bin in 0..n {
        yr[bin] += xr[bin] * hr[bin] - xi[bin] * hi[bin];
        yi[bin] += xr[bin] * hi[bin] + xi[bin] * hr[bin];
    }
}

/// [`mac`] eight bins at a time: the same multiplications, subtraction and
/// additions in the same order (no fused multiply-add), so the sums are the
/// same to the bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
fn mac_avx(yr: &mut [f32], yi: &mut [f32], xr: &[f32], xi: &[f32], hr: &[f32], hi: &[f32]) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_storeu_ps, _mm256_sub_ps,
    };
    let n = yr.len();
    let (yi, xr, xi, hr, hi) = (&mut yi[..n], &xr[..n], &xi[..n], &hr[..n], &hi[..n]);
    let wide = n / 8 * 8;
    for bin in (0..wide).step_by(8) {
        // SAFETY: the eight floats from `bin` are inside each slice; all
        // six are `n` long.
        unsafe {
            let xr8 = _mm256_loadu_ps(xr.as_ptr().add(bin));
            let xi8 = _mm256_loadu_ps(xi.as_ptr().add(bin));
            let hr8 = _mm256_loadu_ps(hr.as_ptr().add(bin));
            let hi8 = _mm256_loadu_ps(hi.as_ptr().add(bin));
            let re = _mm256_sub_ps(_mm256_mul_ps(xr8, hr8), _mm256_mul_ps(xi8, hi8));
            let im = _mm256_add_ps(_mm256_mul_ps(xr8, hi8), _mm256_mul_ps(xi8, hr8));
            let (r, i) = (yr.as_mut_ptr().add(bin), yi.as_mut_ptr().add(bin));
            _mm256_storeu_ps(r, _mm256_add_ps(_mm256_loadu_ps(r), re));
            _mm256_storeu_ps(i, _mm256_add_ps(_mm256_loadu_ps(i), im));
        }
    }
    mac(&mut yr[wide..], &mut yi[wide..], &xr[wide..], &xi[wide..], &hr[wide..], &hi[wide..]);
}

/// One mono convolution stream's state.
pub(super) struct Convolver {
    /// The response's windows: `parts` blocks of 1024 bins, split re/im.
    h_re: Vec<f32>,
    h_im: Vec<f32>,
    parts: usize,
    /// The last `parts` input spectra, a ring; `head` is the newest.
    x_re: Vec<f32>,
    x_im: Vec<f32>,
    head: usize,
    /// Which of the ring's spectra are those of silent blocks (zeros): the
    /// sum leaves them out, as they add nothing to it.
    silent: Vec<bool>,
    /// Input blocks in a row that were silent: once the ring holds only
    /// silence, the output is silence without any arithmetic.
    quiet: usize,
    /// Whether the processor has AVX, so the sum takes eight bins at a time.
    #[cfg(target_arch = "x86_64")]
    avx: bool,
}

impl Convolver {
    /// `None` when the response is not in the layout described above.
    pub(super) fn new(ir: &[f32]) -> Option<Self> {
        if ir.is_empty() || ir.len() % N != 0 {
            return None;
        }
        let mut blocks = ir.len() / N;
        if ir[(blocks - 1) * N].to_bits() == TRAILER {
            blocks -= 1;
        }
        // trailing windows of zeros add nothing
        while blocks > 0 && ir[(blocks - 1) * N..blocks * N].iter().all(|&v| v == 0.0) {
            blocks -= 1;
        }
        let parts = blocks.max(1);
        let mut h_re = vec![0f32; parts * B];
        let mut h_im = vec![0f32; parts * B];
        for k in 0..blocks {
            let block = &ir[k * N..(k + 1) * N];
            for bin in 0..B {
                let (r, i) = (block[2 * bin], block[2 * bin + 1]);
                // a non-finite value is not response data; leave it out
                h_re[k * B + bin] = if r.is_finite() { r } else { 0.0 };
                h_im[k * B + bin] = if i.is_finite() { i } else { 0.0 };
            }
        }
        Some(Self {
            h_re,
            h_im,
            parts,
            x_re: vec![0f32; parts * B],
            x_im: vec![0f32; parts * B],
            head: 0,
            silent: vec![true; parts],
            quiet: usize::MAX,
            #[cfg(target_arch = "x86_64")]
            avx: std::is_x86_feature_detected!("avx"),
        })
    }

    /// One block: 1024 input samples in, 1024 output samples out, times `gain`.
    /// Gives how many of the response's partitions were multiplied, and how
    /// many were left out because their input block was silent.
    pub(super) fn process(&mut self, input: &[f32], output: &mut [f32], gain: f32) -> [usize; 2] {
        let silent = input.iter().all(|&v| v == 0.0 || !v.is_finite());
        self.quiet = if silent { self.quiet.saturating_add(1) } else { 0 };
        self.head = (self.head + 1) % self.parts;
        self.silent[self.head] = silent;
        let slot = self.head * B;
        if silent {
            self.x_re[slot..slot + B].fill(0.0);
            self.x_im[slot..slot + B].fill(0.0);
            if self.quiet >= self.parts {
                output.fill(0.0);
                return [0, self.parts];
            }
        } else {
            let mut re = [0f32; N];
            let mut im = [0f32; N];
            for (r, &v) in re.iter_mut().zip(input) {
                *r = if v.is_finite() { v } else { 0.0 };
            }
            fft().run(&mut re, &mut im, false);
            self.x_re[slot..slot + B].copy_from_slice(&re[..B]);
            self.x_im[slot..slot + B].copy_from_slice(&im[..B]);
        }
        // sum over k of X[t-k] * H[k], but for the silent blocks' zeros
        let mut yr = [0f32; N];
        let mut yi = [0f32; N];
        let mut summed = 0;
        for k in 0..self.parts {
            let s = (self.head + self.parts - k) % self.parts;
            if self.silent[s] {
                continue;
            }
            summed += 1;
            let (x, h) = (s * B, k * B);
            let (xr, xi) = (&self.x_re[x..x + B], &self.x_im[x..x + B]);
            let (hr, hi) = (&self.h_re[h..h + B], &self.h_im[h..h + B]);
            #[cfg(target_arch = "x86_64")]
            if self.avx {
                // SAFETY: `avx` is set only where the processor has AVX.
                unsafe { mac_avx(&mut yr[..B], &mut yi[..B], xr, xi, hr, hi) };
                continue;
            }
            mac(&mut yr[..B], &mut yi[..B], xr, xi, hr, hi);
        }
        // the spectrum of a real signal: the upper half mirrors the lower (Nyquist bin stays 0)
        for bin in 1..B {
            yr[N - bin] = yr[bin];
            yi[N - bin] = -yi[bin];
        }
        yi[0] = 0.0;
        fft().run(&mut yr, &mut yi, true);
        let scale = gain / N as f32;
        for (o, &v) in output.iter_mut().zip(&yr[B..]) {
            *o = v * scale;
        }
        [summed, self.parts - summed]
    }
}

/// Builds a response in the hardware layout from time-domain samples, as
/// the title's responses were found to be laid out.
#[cfg(test)]
pub(super) fn layout(ir: &[f32]) -> Vec<f32> {
    // one window more than the response has blocks: its first half holds the last block
    let blocks = ir.len().div_ceil(B) + 1;
    let mut out = vec![0f32; (blocks + 1) * N];
    for k in 0..blocks {
        let mut re = [0f32; N];
        let mut im = [0f32; N];
        for (i, r) in re.iter_mut().enumerate() {
            let t = (k * B + i) as isize - B as isize;
            if t >= 0 && (t as usize) < ir.len() {
                *r = ir[t as usize];
            }
        }
        fft().run(&mut re, &mut im, false);
        for bin in 0..B {
            out[k * N + 2 * bin] = re[bin];
            out[k * N + 2 * bin + 1] = if bin == 0 { 0.0 } else { im[bin] };
        }
    }
    out[blocks * N] = f32::from_bits(TRAILER);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_a_direct_convolution_across_blocks() {
        let ir: Vec<f32> = (0..2500).map(|i| ((i * 37 % 101) as f32 - 50.0) / 400.0 * (-(i as f32) / 900.0).exp()).collect();
        let mut c = Convolver::new(&layout(&ir)).unwrap();
        let input: Vec<f32> = (0..B * 5).map(|i| ((i * 13 % 29) as f32 - 14.0) / 20.0).collect();
        let mut got = vec![0f32; B * 5];
        for (i, o) in input.chunks(B).zip(got.chunks_mut(B)) {
            c.process(i, o, 1.0);
        }
        for n in 0..B * 5 {
            let want: f32 = (0..=n).filter(|&m| n - m < ir.len()).map(|m| input[m] * ir[n - m]).sum();
            assert!((got[n] - want).abs() < 2e-3, "sample {n}: {} vs {want}", got[n]);
        }
    }

    #[test]
    fn a_silent_ring_gives_silence() {
        let mut c = Convolver::new(&layout(&[1.0, 0.5])).unwrap();
        let mut out = vec![1f32; B];
        for _ in 0..4 {
            c.process(&[0.0; B], &mut out, 1.0);
        }
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn silent_blocks_are_left_out_of_the_sum() {
        let ir: Vec<f32> = (0..9000).map(|i| (-(i as f32) / 2000.0).exp()).collect();
        let mut c = Convolver::new(&layout(&ir)).unwrap();
        let parts = c.parts;
        let (sound, silence, mut out) = ([0.25f32; B], [0f32; B], [0f32; B]);
        assert_eq!(c.process(&silence, &mut out, 1.0), [0, parts]);
        assert_eq!(c.process(&sound, &mut out, 1.0), [1, parts - 1]);
        assert_eq!(c.process(&silence, &mut out, 1.0), [1, parts - 1]);
        assert_eq!(c.process(&sound, &mut out, 1.0), [2, parts - 2]);
        for _ in 0..parts {
            c.process(&silence, &mut out, 1.0);
        }
        assert_eq!(c.process(&silence, &mut out, 1.0), [0, parts]);
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_wide_sum_is_the_plain_one() {
        if !std::is_x86_feature_detected!("avx") {
            return;
        }
        fn noise(seed: usize, n: usize) -> Vec<f32> {
            (0..n).map(|i| ((i * 7919 + seed * 104_729) % 2001) as f32 / 1000.0 - 1.0).collect()
        }
        fn bits(v: &[f32]) -> Vec<u32> {
            v.iter().map(|x| x.to_bits()).collect()
        }
        for n in [0, 5, 8, 13, 1024] {
            let (xr, xi, hr, hi) = (noise(1, n), noise(2, n), noise(3, n), noise(4, n));
            let (mut pr, mut pi) = (noise(5, n), noise(6, n));
            let (mut wr, mut wi) = (pr.clone(), pi.clone());
            mac(&mut pr, &mut pi, &xr, &xi, &hr, &hi);
            // SAFETY: the processor has AVX.
            unsafe { mac_avx(&mut wr, &mut wi, &xr, &xi, &hr, &hi) };
            assert_eq!((bits(&pr), bits(&pi)), (bits(&wr), bits(&wi)), "{n} bins");
        }
    }

    /// The convolution as first written, for comparison: the FFT one
    /// butterfly at a time with its twiddles read at a stride, and every
    /// partition summed, silent or not.
    fn first_version(ir: &[f32], input: &[f32]) -> Vec<f32> {
        let bits = N.trailing_zeros();
        let rev: Vec<usize> = (0..N).map(|i| i.reverse_bits() >> (usize::BITS - bits)).collect();
        let (cos, sin): (Vec<f32>, Vec<f32>) = (0..N / 2)
            .map(|k| {
                let a = -2.0 * std::f64::consts::PI * k as f64 / N as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .unzip();
        let run = |re: &mut [f32; N], im: &mut [f32; N], inverse: bool| {
            for i in 0..N {
                if i < rev[i] {
                    re.swap(i, rev[i]);
                    im.swap(i, rev[i]);
                }
            }
            let sign = if inverse { -1.0 } else { 1.0 };
            let mut len = 2;
            while len <= N {
                let (half, step) = (len / 2, N / len);
                for start in (0..N).step_by(len) {
                    for k in 0..half {
                        let (wr, wi) = (cos[k * step], sign * sin[k * step]);
                        let (a, b) = (start + k, start + k + half);
                        let (br, bi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                        re[b] = re[a] - br;
                        im[b] = im[a] - bi;
                        re[a] += br;
                        im[a] += bi;
                    }
                }
                len *= 2;
            }
        };
        let c = Convolver::new(ir).unwrap();
        let parts = c.parts;
        let (mut x_re, mut x_im) = (vec![0f32; parts * B], vec![0f32; parts * B]);
        let mut out = Vec::new();
        for (t, block) in input.chunks(B).enumerate() {
            let head = (t + 1) % parts;
            let (mut re, mut im) = ([0f32; N], [0f32; N]);
            re[..B].copy_from_slice(block);
            run(&mut re, &mut im, false);
            x_re[head * B..(head + 1) * B].copy_from_slice(&re[..B]);
            x_im[head * B..(head + 1) * B].copy_from_slice(&im[..B]);
            let (mut yr, mut yi) = ([0f32; N], [0f32; N]);
            for k in 0..parts {
                let (x, h) = ((head + parts - k) % parts * B, k * B);
                for bin in 0..B {
                    yr[bin] += x_re[x + bin] * c.h_re[h + bin] - x_im[x + bin] * c.h_im[h + bin];
                    yi[bin] += x_re[x + bin] * c.h_im[h + bin] + x_im[x + bin] * c.h_re[h + bin];
                }
            }
            for bin in 1..B {
                yr[N - bin] = yr[bin];
                yi[N - bin] = -yi[bin];
            }
            yi[0] = 0.0;
            run(&mut yr, &mut yi, true);
            let scale = 1.0 / N as f32;
            out.extend(yr[B..].iter().map(|&v| v * scale));
        }
        out
    }

    /// The FFT's stages over contiguous twiddles, the eight-bin sum and the
    /// silent blocks left out give the first version's samples exactly (a
    /// zero may differ in sign, which `!=` does not see).
    #[test]
    fn gives_the_samples_of_the_first_version() {
        // silent stretches shorter and longer than the responses
        let input: Vec<f32> = (0..B * 16)
            .map(|i| match i / B {
                0 | 2 | 3 | 7 | 10..=13 => 0.0,
                _ => ((i * 13 % 29) as f32 - 14.0) / 20.0,
            })
            .collect();
        for len in [3, 1500, 2500, 9000] {
            let ir: Vec<f32> = (0..len)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 400.0 * (-(i as f32) / 3000.0).exp())
                .collect();
            let want = first_version(&layout(&ir), &input);
            for wide in [false, true] {
                let mut c = Convolver::new(&layout(&ir)).unwrap();
                #[cfg(target_arch = "x86_64")]
                if !wide {
                    c.avx = false;
                }
                let mut got = vec![0f32; input.len()];
                for (i, o) in input.chunks(B).zip(got.chunks_mut(B)) {
                    c.process(i, o, 1.0);
                }
                if let Some(n) = (0..got.len()).find(|&n| got[n] != want[n]) {
                    panic!("{len} samples, wide {wide}: sample {n}: {} vs {}", got[n], want[n]);
                }
            }
        }
    }
}
