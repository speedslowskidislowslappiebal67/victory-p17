//! The run's numbers on the picture, in every build (`VICTORY_PANEL=1`; off
//! by default; F3 or the settings menu shows and hides it while our window
//! has the focus; the time spent recording is counted in diagnostics builds
//! only): white
//! text on a black box in the upper left corner of what is shown, so that a
//! screenshot carries them, with what it costs itself on the submitting
//! thread. Made again twice a second from the counters of
//! the frame-rate line, memory and textures; a frame itself only copies the
//! box out of a buffer in the card's memory. Copied onto the swap chain's
//! buffer, behind the title's picture: saved frames and the frame recorder
//! see the title's own.
//!
//! It also tells what the whole PC uses, for a PC with little memory to
//! spare: its memory (used of all, and free), the commit charge against its
//! limit, and the processors' busy share, the PC's and ours, with the 1% low
//! of the last half minute's frames. Hidden, all it costs is a look at F3 a
//! frame; shown, a few system queries twice a second.

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_F3};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use super::font::{colours, glyph};
use super::{Host, HostList, transition};

/// How often the numbers change.
const EVERY: Duration = Duration::from_millis(500);

/// A character's dots, and with the space beside and below it.
const GLYPH: (u32, u32) = (5, 7);
const CELL: (u32, u32) = (6, 9);
/// Characters in a line, lines, and the box's rim in dots.
const COLUMNS: u32 = 40;
const LINES: u32 = 12;
const RIM: u32 = 3;

/// The frames the 1% low is taken over: those of the last half minute, and
/// no more than this many.
const LOW_OVER: Duration = Duration::from_secs(30);
const LOW_FRAMES: usize = 4096;

/// The texts are put into one of these in turn: the card reads the others,
/// at most half a second old.
const UPLOADS: usize = 4;

fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PANEL"))
}

/// Whether it is shown now.
pub(super) fn shown() -> &'static AtomicBool {
    static SHOWN: OnceLock<AtomicBool> = OnceLock::new();
    SHOWN.get_or_init(|| AtomicBool::new(asked()))
}

/// F3 was pressed since the last call, with one of our windows in front.
fn pressed() -> bool {
    static DOWN: AtomicBool = AtomicBool::new(false);
    // SAFETY: a plain query.
    let down = unsafe { GetAsyncKeyState(i32::from(VK_F3)) } < 0;
    if DOWN.swap(down, Ordering::Relaxed) || !down {
        return false;
    }
    let mut process = 0;
    // SAFETY: plain queries; room for the answer.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    process == std::process::id()
}

/// The box's size in pixels, a dot being `scale` of them each way.
const fn size(scale: u32) -> (u32, u32) {
    ((COLUMNS * CELL.0 + 2 * RIM) * scale, (LINES * CELL.1 + 2 * RIM) * scale)
}

/// Pixels to a dot for a picture that high: a 720-line screenshot of it
/// shows one and a third.
fn scale(height: u32) -> u32 {
    (height / 540).max(1)
}

/// Whether a dot of the picture of `lines` is white.
fn lit(lines: &[String], x: u32, y: u32) -> bool {
    let (Some(x), Some(y)) = (x.checked_sub(RIM), y.checked_sub(RIM)) else {
        return false;
    };
    if x % CELL.0 >= GLYPH.0 || y % CELL.1 >= GLYPH.1 || x / CELL.0 >= COLUMNS {
        return false;
    }
    let Some(&c) = lines.get((y / CELL.1) as usize).and_then(|l| l.as_bytes().get((x / CELL.0) as usize)) else {
        return false;
    };
    (glyph(c.to_ascii_uppercase())[(y % CELL.1) as usize] >> (GLYPH.0 - 1 - x % CELL.0)) & 1 != 0
}

/// The box as rows of `pitch` bytes.
fn painted(lines: &[String], scale: u32, colours: [&[u8]; 2], pitch: usize) -> Vec<u8> {
    let (width, height) = size(scale);
    let bytes = colours[0].len();
    let mut out = vec![0; pitch * height as usize];
    for y in 0..height / scale {
        let top = pitch * (y * scale) as usize;
        for x in 0..width / scale {
            let colour = colours[usize::from(lit(lines, x, y))];
            for i in 0..scale {
                let at = top + (x * scale + i) as usize * bytes;
                out[at..at + bytes].copy_from_slice(colour);
            }
        }
        for i in 1..scale as usize {
            out.copy_within(top..top + pitch, top + i * pitch);
        }
    }
    out
}

/// The counters read for it. They grow, and go back to 0 with the frame-rate
/// line (right behind a look of ours).
#[derive(Clone, Copy, Default)]
struct Counters([u64; COUNTERS]);

const COUNTERS: usize = 11;

impl Counters {
    fn now() -> Counters {
        use super::{CARD_CLOCK_US, COPY_BACK, PREPARING};
        #[cfg(feature = "diagnostics")]
        let recording = crate::copystat::peek(crate::copystat::C::RecordNs);
        #[cfg(not(feature = "diagnostics"))]
        let recording = 0;
        let get = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
        Counters([
            super::worked(),
            get(&CARD_CLOCK_US[0]),
            get(&CARD_CLOCK_US[1]),
            get(&CARD_CLOCK_US[2]),
            get(&PREPARING[3]),
            get(&COPY_BACK[0]),
            get(&COPY_BACK[1]),
            get(&crate::shadow::CARD_STATS[0]),
            crate::draw::dropped_now(),
            recording,
            crate::draw::drawn(),
        ])
    }

    /// What came since `before`, per frame.
    fn since(self, before: Counters, frames: f64) -> [f64; COUNTERS] {
        let mut out = [0.0; COUNTERS];
        for (i, out) in out.iter_mut().enumerate() {
            let (was, is) = (before.0[i], self.0[i]);
            *out = if is >= was { is - was } else { is } as f64 / frames;
        }
        out
    }
}

/// The process's memory in bytes: in physical memory, and committed
/// (private bytes).
fn process_memory() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.WorkingSetSize as u64, c.PagefileUsage as u64)
}

/// The whole PC's memory in bytes: physical, all of it and what is
/// available, and the commit charge and its limit (the page file included).
fn pc_memory() -> Option<[u64; 4]> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: a sized structure.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return None;
    }
    Some([m.ullTotalPhys, m.ullAvailPhys, m.ullTotalPageFile.saturating_sub(m.ullAvailPageFile), m.ullTotalPageFile])
}

/// The processors this process may run on.
fn processors() -> f64 {
    static COUNT: OnceLock<usize> = OnceLock::new();
    *COUNT.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get())) as f64
}

/// The processors' times so far, in 100 ns: the whole PC's idle, kernel
/// (idle included) and user time, ours (kernel and user), and when they
/// were read.
#[derive(Clone, Copy)]
struct Times {
    idle: u64,
    kernel: u64,
    user: u64,
    ours: u64,
    at: Instant,
}

impl Times {
    fn now() -> Option<Times> {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes, GetSystemTimes};
        let ticks = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
        let [mut idle, mut kernel, mut user] = [FILETIME::default(); 3];
        let [mut created, mut ended, mut our_kernel, mut our_user] = [FILETIME::default(); 4];
        // SAFETY: room for each answer; our own process.
        let read = unsafe {
            GetSystemTimes(&mut idle, &mut kernel, &mut user) != 0
                && GetProcessTimes(GetCurrentProcess(), &mut created, &mut ended, &mut our_kernel, &mut our_user) != 0
        };
        read.then(|| Times {
            idle: ticks(idle),
            kernel: ticks(kernel),
            user: ticks(user),
            ours: ticks(our_kernel) + ticks(our_user),
            at: Instant::now(),
        })
    }

    /// The share of the processors that was busy since `before`, in
    /// percent: the whole PC's, and ours of all `processors`.
    fn busy_since(&self, before: &Times, processors: f64) -> (f64, f64) {
        let idle = self.idle.saturating_sub(before.idle) as f64;
        let all = (self.kernel.saturating_sub(before.kernel) + self.user.saturating_sub(before.user)) as f64;
        let pc = if all > 0.0 { (1.0 - idle / all).clamp(0.0, 1.0) * 100.0 } else { 0.0 };
        let wall = self.at.saturating_duration_since(before.at).as_secs_f64() * 1e7 * processors;
        let ours = if wall > 0.0 {
            (self.ours.saturating_sub(before.ours) as f64 / wall * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        };
        (pc, ours)
    }
}

/// The 1% low: the frame rate of the 99th percentile of these frame times
/// (ms). None for fewer than 10 frames.
pub(super) fn one_percent_low(times: impl Iterator<Item = f32>) -> Option<f64> {
    let mut times: Vec<f32> = times.collect();
    if times.len() < 10 {
        return None;
    }
    let at = (times.len() * 99 / 100).min(times.len() - 1);
    let (_, slow, _) = times.select_nth_unstable_by(at, f32::total_cmp);
    Some(1e3 / f64::from(*slow).max(1e-3))
}

/// Gigabytes, with a tenth below a hundred.
fn gb(bytes: u64) -> String {
    let gb = bytes as f64 / (1u64 << 30) as f64;
    if gb < 100.0 { format!("{gb:.1}") } else { format!("{gb:.0}") }
}

/// What the whole PC uses ([`pc_memory`]), and its processors' and our busy
/// share in percent ([`Times::busy_since`]).
#[derive(Clone, Copy, Default)]
struct Pc {
    memory: Option<[u64; 4]>,
    busy: Option<(f64, f64)>,
}

/// The frame generation line: `per` frames shown for each one rendered.
fn generated(fps: f64, per: u32) -> String {
    match per {
        0 | 1 => "FRAME GEN OFF".to_owned(),
        per => format!("FRAME GEN {per}X  SHOWN {:.1} FPS", fps * f64::from(per)),
    }
}

/// The text. `c`: [`Counters`] per frame, `ms` a frame's time, `worst` the
/// longest frame's, `low` the [`one_percent_low`], `cost` what this takes of
/// a frame, in microseconds; `video` the card's memory
/// ([`Host::video_memory`]), `game` ours ([`process_memory`]).
#[allow(clippy::too_many_arguments)]
fn text(
    c: &[f64; COUNTERS],
    ms: f64,
    worst: f64,
    low: Option<f64>,
    cost: f64,
    video: [u64; 4],
    game: (u64, u64),
    pc: &Pc,
) -> Vec<String> {
    let (working, private) = game;
    let [budget, used, _, shared] = video;
    let idle = (c[1] / 1e3).min(ms);
    let fps = 1e3 / ms.max(0.001);
    let low = low.map_or_else(|| "-".to_owned(), |low| format!("{low:.1}"));
    let mut lines = vec![
        format!("FPS {fps:.1}  1% LOW {low}  FRAME {ms:.1} MS"),
        generated(fps, crate::streamline::shown_per_frame()),
        format!("DRAWS {:.0}  DROPPED {:.0}  WORST {worst:.0} MS", c[10], c[8]),
        format!("SUBMIT BUSY {:.1}  WAITS FOR GPU {:.1}", c[0] / 1e3, c[3] / 1e3),
        format!("GPU BUSY {:.1}  IDLE BEHIND US {:.1}", ms - idle, c[2] / 1e3),
        if cfg!(feature = "diagnostics") {
            format!("RECORDING {:.0} MS  COPY BACK {:.1}", c[9] / 1e6, c[5] / 1e3)
        } else {
            format!("COPY BACK {:.1} MS", c[5] / 1e3)
        },
        format!("MB UP {:.0}  TEXTURES {:.0}  BACK {:.0}", c[7] / 1e6, c[4] / 1e6, c[6] / 1e6),
        format!("GAME RAM {} GB  IN MEMORY {}", gb(private), gb(working)),
        format!("VRAM {}/{} GB  SHARED {}", gb(used), gb(budget), gb(shared)),
    ];
    if let Some([total, free, commit, limit]) = pc.memory {
        lines.push(format!("PC RAM {}/{} GB  FREE {}", gb(total.saturating_sub(free)), gb(total), gb(free)));
        let busy = pc.busy.map_or_else(String::new, |(all, ours)| format!("  CPU {all:.0}%  GAME {ours:.0}%"));
        lines.push(format!("COMMIT {}/{} GB{busy}", gb(commit), gb(limit)));
    }
    lines.push(format!("THIS PANEL {cost:.0} US A FRAME  F3 HIDES"));
    lines
}

/// The buffers of a box that size and format.
struct Buffers {
    format: DXGI_FORMAT,
    scale: u32,
    pitch: u32,
    uploads: Vec<(ID3D12Resource, *mut u8)>,
    card: ID3D12Resource,
    /// The upload written last.
    turn: usize,
    /// It is not in the card's buffer yet.
    fresh: bool,
}

// SAFETY: free-threaded resources, and memory only written under the presenter's lock.
unsafe impl Send for Buffers {}

impl Buffers {
    fn new(host: &Host, format: DXGI_FORMAT, scale: u32) -> Option<Buffers> {
        let (width, height) = size(scale);
        let pitch = (width * colours(format)?[0].len() as u32).next_multiple_of(256);
        let bytes = u64::from(pitch) * u64::from(height);
        let uploads = (0..UPLOADS).map(|_| host.upload_buffer(bytes)).collect::<Option<Vec<_>>>()?;
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut card: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a buffer.
        unsafe {
            host.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut card)
                .ok()?;
        }
        Some(Buffers { format, scale, pitch, uploads, card: card?, turn: 0, fresh: false })
    }

    fn write(&mut self, lines: &[String]) {
        let Some(colours) = colours(self.format) else { return };
        let picture = painted(lines, self.scale, colours, self.pitch as usize);
        self.turn = (self.turn + 1) % UPLOADS;
        // SAFETY: a mapped upload buffer of the picture's size, which the card read a second or more ago.
        unsafe { std::ptr::copy_nonoverlapping(picture.as_ptr(), self.uploads[self.turn].1, picture.len()) };
        self.fresh = true;
    }
}

/// The panel of a presenter.
pub(super) struct Panel {
    since: Instant,
    frames: u32,
    last: Instant,
    worst: f64,
    /// What this took since the last text.
    cost: Duration,
    before: Counters,
    /// The frames shown since, with their time (ms): the last [`LOW_OVER`].
    times: VecDeque<(Instant, f32)>,
    /// The processors' times at the last text, and their busy share since the one before.
    cpu: Option<Times>,
    busy: Option<(f64, f64)>,
    lines: Vec<String>,
    changed: bool,
    buffers: Option<Buffers>,
    failed: bool,
}

impl Panel {
    pub(super) fn new() -> Panel {
        let now = Instant::now();
        Panel {
            since: now,
            frames: 0,
            last: now,
            worst: 0.0,
            cost: Duration::ZERO,
            before: Counters::default(),
            times: VecDeque::new(),
            cpu: None,
            busy: None,
            lines: Vec::new(),
            changed: false,
            buffers: None,
            failed: false,
        }
    }

    /// A frame was presented; `line`: the counters go back to 0 right behind
    /// this call. (Not shown it asks for the key's state and no more.)
    pub(super) fn frame(&mut self, line: bool) {
        if pressed() {
            shown().fetch_xor(true, Ordering::Relaxed);
        }
        if !shown().load(Ordering::Relaxed) {
            self.frames = 0;
            return;
        }
        let now = Instant::now();
        if self.frames == 0 && now - self.last > 2 * EVERY {
            // (Shown from here on.)
            (self.since, self.last, self.worst, self.before) = (now, now, 0.0, Counters::now());
            self.frames = 0;
            self.times.clear();
            (self.cpu, self.busy) = (Times::now(), None);
        }
        self.frames += 1;
        let took = (now - self.last).as_secs_f64() * 1e3;
        self.worst = self.worst.max(took);
        self.last = now;
        if took > 0.0 {
            self.times.push_back((now, took as f32));
        }
        while self.times.len() > LOW_FRAMES || self.times.front().is_some_and(|&(at, _)| now - at > LOW_OVER) {
            self.times.pop_front();
        }
        let elapsed = now - self.since;
        if elapsed < EVERY && !(line && elapsed * 2 >= EVERY) {
            return;
        }
        let Some(host) = super::host() else { return };
        let frames = f64::from(self.frames);
        let counters = Counters::now();
        let c = counters.since(self.before, frames);
        self.before = counters;
        let cost = self.cost.as_secs_f64() * 1e6 / frames;
        let times = Times::now();
        if let (Some(was), Some(is)) = (&self.cpu, &times) {
            self.busy = Some(is.busy_since(was, processors()));
        }
        self.cpu = times.or(self.cpu);
        let low = one_percent_low(self.times.iter().map(|&(_, ms)| ms));
        let pc = Pc { memory: pc_memory(), busy: self.busy };
        let video = host.video_memory().unwrap_or_default();
        let ms = elapsed.as_secs_f64() * 1e3 / frames;
        self.lines = text(&c, ms, self.worst, low, cost, video, process_memory(), &pc);
        self.changed = true;
        (self.since, self.frames, self.worst) = (now, 0, 0.0);
        self.cost = now.elapsed();
    }

    /// Records the copy of the box onto `back`, a buffer of the swap chain of
    /// that size and format in the state to be copied into.
    pub(super) fn draw(
        &mut self,
        host: &Host,
        list: &HostList,
        back: &ID3D12Resource,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
    ) {
        if !shown().load(Ordering::Relaxed) || self.lines.is_empty() || self.failed {
            return;
        }
        let began = Instant::now();
        // Not the title's: the frame recorder leaves it out.
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();
        let scale = scale(height);
        if self.buffers.as_ref().is_none_or(|b| (b.format, b.scale) != (format, scale)) {
            // (What the card may still read stays: a picture's size changes once or twice in a run.)
            std::mem::forget(self.buffers.take());
            self.buffers = Buffers::new(host, format, scale);
            self.failed = self.buffers.is_none();
            self.changed = true;
        }
        let Some(buffers) = &mut self.buffers else { return };
        if std::mem::take(&mut self.changed) {
            buffers.write(&self.lines);
        }
        let (w, h) = size(scale);
        let list = &list.list;
        // SAFETY: an open list and live resources; the box lies within both.
        unsafe {
            if std::mem::take(&mut buffers.fresh) {
                list.CopyResource(&buffers.card, &buffers.uploads[buffers.turn].0);
                list.ResourceBarrier(&[transition(
                    &buffers.card,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
            }
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffers.card),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: format,
                            Width: w,
                            Height: h,
                            Depth: 1,
                            RowPitch: buffers.pitch,
                        },
                    },
                },
            };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(back),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let part = D3D12_BOX {
                left: 0,
                top: 0,
                front: 0,
                right: w.min(width),
                bottom: h.min(height),
                back: 1,
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&part));
        }
        self.cost += began.elapsed();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every character the lines use has its own picture, and no two look
    /// alike.
    #[test]
    fn characters_differ() {
        let used: Vec<u8> = (b'0'..=b'9').chain(b'A'..=b'Z').chain(*b"./-% ").collect();
        for (i, a) in used.iter().enumerate() {
            assert_ne!(glyph(*a), glyph(b'#'), "{} has a picture", *a as char);
            assert!(glyph(*a).iter().all(|row| row >> GLYPH.0 == 0));
            for b in &used[i + 1..] {
                assert_ne!(glyph(*a), glyph(*b), "{} {}", *a as char, *b as char);
            }
        }
    }

    /// The frame generation line fits the box and says what is shown.
    #[test]
    fn generated_frames_are_told() {
        assert_eq!(generated(27.5, 1), "FRAME GEN OFF");
        assert_eq!(generated(27.5, 6), "FRAME GEN 6X  SHOWN 165.0 FPS");
        assert!(generated(999.9, 6).len() <= COLUMNS as usize);
    }

    #[test]
    fn a_box_is_painted() {
        let lines = vec!["I".to_owned(), " i".to_owned()];
        for scale in [1, 2, 4] {
            let (width, height) = size(scale);
            let pitch = (width * 4).next_multiple_of(256) as usize;
            let colours = colours(DXGI_FORMAT_R10G10B10A2_UNORM).unwrap();
            let picture = painted(&lines, scale, colours, pitch);
            assert_eq!(picture.len(), pitch * height as usize);
            let at = |x: u32, y: u32| &picture[y as usize * pitch + x as usize * 4..][..4];
            // The rim is black, the first letter's top row lit in its middle.
            assert_eq!(at(0, 0), colours[0]);
            assert_eq!(at((RIM + 2) * scale, RIM * scale), colours[1]);
            assert_eq!(at((RIM + 2) * scale + scale - 1, RIM * scale + scale - 1), colours[1]);
            assert_eq!(at(RIM * scale, RIM * scale), colours[0]);
            // Small letters are shown as capitals, a line and a cell on.
            assert_eq!(at((RIM + CELL.0 + 2) * scale, (RIM + CELL.1) * scale), colours[1]);
            // Nothing past a line's end.
            assert_eq!(at((RIM + CELL.0 * 2 + 2) * scale, (RIM + CELL.1) * scale), colours[0]);
        }
    }

    /// A heavy frame's numbers on a PC near its memory's end fit the box,
    /// the PC's lines among them.
    #[test]
    fn the_text_fits_the_box() {
        let mut c = [0.0; COUNTERS];
        (c[0], c[1], c[2], c[3]) = (290_000.0, 2_000.0, 40_000.0, 12_000.0);
        (c[4], c[5], c[6], c[7], c[8], c[10]) = (14e6, 3_500.0, 2e6, 120e6, 2_300.0, 12_345.0);
        let gib = 1u64 << 30;
        let pc = Pc { memory: Some([16 * gib, gib / 2, 37 * gib, 41 * gib]), busy: Some((100.0, 100.0)) };
        let lines = text(&c, 2_963.2, 9_999.0, Some(0.3), 999.0, [7 * gib, 7 * gib, 0, 6 * gib], (8 * gib, 22 * gib), &pc);
        assert_eq!(lines.len(), LINES as usize);
        for line in &lines {
            assert!(line.len() <= COLUMNS as usize, "{line:?}");
            assert!(line.bytes().all(|b| glyph(b) != glyph(b'#') || b == b'#'), "{line:?}");
        }
        assert_eq!(lines[0], "FPS 0.3  1% LOW 0.3  FRAME 2963.2 MS");
        assert_eq!(lines[9], "PC RAM 15.5/16.0 GB  FREE 0.5");
        assert_eq!(lines[10], "COMMIT 37.0/41.0 GB  CPU 100%  GAME 100%");
        // Without the PC's numbers (a failed query) the box only lacks them.
        let lines = text(&c, 50.0, 80.0, None, 9.0, [0; 4], (0, 0), &Pc::default());
        assert_eq!(lines.len(), LINES as usize - 2);
        assert!(lines[0].starts_with("FPS 20.0  1% LOW -  FRAME 50.0 MS"));
    }

    /// The PC's busy share counts its kernel and user time against its idle
    /// time; ours, against all processors' wall time.
    #[test]
    fn busy_share_of_the_processors() {
        let at = Instant::now();
        let before = Times { idle: 1_000, kernel: 5_000, user: 3_000, ours: 2_000, at };
        // One second later on 12 processors: 12e7 ticks, 3e7 of them idle; ours 6e7.
        let after = Times {
            idle: 1_000 + 30_000_000,
            kernel: 5_000 + 70_000_000,
            user: 3_000 + 50_000_000,
            ours: 2_000 + 60_000_000,
            at: at + Duration::from_secs(1),
        };
        let (pc, ours) = after.busy_since(&before, 12.0);
        assert!((pc - 75.0).abs() < 1e-9, "{pc}");
        assert!((ours - 50.0).abs() < 1e-9, "{ours}");
        // Nothing elapsed: nothing busy, and no division by nothing.
        assert_eq!(before.busy_since(&before, 12.0), (0.0, 0.0));
    }

    /// The 1% low is the 99th percentile's frame time, as a frame rate.
    #[test]
    fn one_percent_low_is_the_slow_end() {
        let frames = |fast: usize, slow: usize| std::iter::repeat_n(10.0_f32, fast).chain(std::iter::repeat_n(100.0_f32, slow));
        assert_eq!(one_percent_low(frames(990, 10)), Some(10.0));
        assert_eq!(one_percent_low(frames(995, 5)), Some(100.0));
        assert_eq!(one_percent_low(frames(99, 1)), Some(10.0));
        assert_eq!(one_percent_low(frames(9, 0)), None);
    }

    #[test]
    fn counters_that_went_back_to_nothing_count_from_there() {
        let (mut a, mut b) = (Counters::default(), Counters::default());
        (a.0[0], b.0[0]) = (10, 30);
        (a.0[1], b.0[1]) = (50, 20);
        let c = b.since(a, 10.0);
        assert_eq!((c[0], c[1]), (2.0, 2.0));
    }
}
