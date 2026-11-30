//! The title's buffer copies, done on the card at their place in the list
//! (`VICTORY_COPIES_IN_PLACE`, on by default; `0`: all at submission, on the
//! CPU, as before).
//!
//! A buffer copy was done in title memory when its list was submitted, before
//! any draw of the submission ran, and the host copies refreshed after it.
//! That is another order than the list's: draws ahead of the copy read what
//! it put; of two copies to the same bytes with a draw behind each, both
//! draws read the second; a source that a dispatch of the same submission
//! writes first was read as it was before it; and a destination the
//! submissions in the air still read changed under them (where its host copy
//! has one side only, `crate::shadow::card_all`).
//!
//! Now the list copies, in the destination's host copy: out of the source's
//! host copy where shaders write that one, else out of upload memory of the
//! list that takes the source's bytes when the list is submitted (a source
//! shaders never wrote is the title's CPU's, or a copy's put there earlier in
//! the submission). What is written there is a shader's write from then on:
//! the bytes are declared, and what the card made of them is put into title
//! memory before the title is told of the submission.
//!
//! Title memory takes the copy at submission as well, as it did: fills of
//! upload memory, textures and host copies that lie over the same bytes read
//! it there. The reference of the destination's host copy takes the same
//! bytes ([`Shadow::placed_copy`]), so what the landing finds is what the card
//! made of them afterwards (a counter copied to zero and counted up; a source
//! that a shader wrote in between), and nothing is sent up over it. Where
//! flights in the air may write the source or the destination this is left to
//! the landing: what they wrote is not in title memory yet, and what they
//! will put there must not stand over this copy's bytes. If a step of the
//! submission reads the destination on the CPU, it waits for them instead
//! ([`Placed::waits`]).
//!
//! Copies to memory that has no host copy yet are done as before: nothing on
//! the card has read or written it. So are those of more than 8 MiB out of
//! memory shaders do not write (streaming).

use super::*;
use crate::shadow::Shadow;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COPIES_IN_PLACE").is_none_or(|v| v != "0"))
}

/// The most bytes copied out of memory shaders do not write.
const MOST: usize = 8 << 20;

/// Since the last frame-rate line: copies at their place, their bytes, those
/// out of a host copy, and texture copies out of one.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the CPU does at submission for a copy at its place in a list.
pub(super) struct Placed {
    pub(super) dst: usize,
    pub(super) src: usize,
    pub(super) len: usize,
    /// The destination's host copy.
    pub(super) shadow: std::sync::Arc<Shadow>,
    /// Upload memory the list copies from, to be given the source's bytes.
    from: Option<usize>,
}

impl Placed {
    /// Whether flights that write `written` are waited for.
    pub(super) fn waits(&self, written: &[(usize, usize)]) -> Waits {
        let source = touches(written, self.src, self.src + self.len);
        if source && self.from.is_some() {
            return Waits::Yes;
        }
        match source || touches(written, self.dst, self.dst + self.len) {
            true => Waits::ForReaders,
            false => Waits::No,
        }
    }

    /// At submission, in the order of the steps: the list's upload memory
    /// takes the source's bytes and, if `free` (no flight in the air may write
    /// source or destination), title memory at the destination does. Gives
    /// the bytes if it took them.
    pub(super) fn prepare(&self, free: bool) -> Option<Vec<u8>> {
        if !free && self.from.is_none() {
            return None;
        }
        let mut bytes = vec![0u8; self.len];
        // (What is not there reads as zeros, as any copy's source.)
        copy_mapped(bytes.as_mut_ptr(), self.src as *const u8, self.len, false);
        if let Some(to) = self.from {
            // SAFETY: the list's own upload memory of that many bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to as *mut u8, self.len) };
        }
        if !free {
            return None;
        }
        copy_mapped(self.dst as *mut u8, bytes.as_ptr(), self.len, true);
        crate::watch::wrote(self.dst, self.len);
        // Title memory that is not all there was left alone.
        let mut there = vec![0u8; self.len];
        (read_into(self.dst as *const u8, &mut there) && there == bytes).then_some(bytes)
    }
}

/// Whether a copy waits for flights before its submission is prepared: not;
/// yes, as it takes a source on the CPU that they may write; or only if
/// another step of the submission reads its destination on the CPU.
pub(super) enum Waits {
    No,
    ForReaders,
    Yes,
}

/// Whether a step of `runs` reads one of `ranges` on the CPU.
pub(super) fn read_by(runs: &[&HostList], mut ranges: Vec<(usize, usize)>) -> bool {
    join_ranges(&mut ranges, []);
    runs.iter().any(|list| {
        list.deferred().copies.iter().any(|step| match step {
            &Step::Copy(_, src, len) | &Step::Fill(_, src, len, _) => touches(&ranges, src, src + len),
            Step::Texture(staging) => {
                let (at, len) = staging.memory();
                touches(&ranges, at, at + len)
            }
            &Step::Plane((at, len), _) => touches(&ranges, at, at.saturating_add(len)),
            Step::Host(_, (from, to)) => touches(&ranges, *from, *to),
            Step::Placed(p) => p.from.is_some() && touches(&ranges, p.src, p.src + p.len),
            _ => false,
        })
    })
}

/// Whether fills that read only bytes a copy at its place wrote earlier in
/// their list read the same bytes in the copy's source instead
/// (`VICTORY_FILL_FROM_SOURCE=1`; off by default). See [`fills_to_sources`].
///
/// Why: at the bar at night 0.2-0.4 submissions a frame (runs v1, n26 of
/// 30/11) were refused by `card_steps` ("a copy at its place in a list
/// writes what it reads, …") and waited some 60 ms each for every flight
/// in the air, 15-19 ms a frame, the submitting thread standing: a constant
/// buffer of the list read bytes of a copy's destination (+0xd60 of a
/// destination of 0x11a0 bytes) that flights in the air had written.
pub(super) fn fills_from_source() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FILL_FROM_SOURCE").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line: fills made to read a copy's source, and
/// their bytes ([`fills_to_sources`]).
pub(super) static MOVED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What [`sources`] sees of a step of a list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Seen {
    /// A copy at its place: destination, source, bytes.
    Placed(usize, usize, usize),
    /// A fill: the title memory it reads, bytes.
    Fill(usize, usize),
    /// A write of title memory or of its host copy (a copy at submission,
    /// shaders' writes): address, bytes.
    Writes(usize, usize),
    /// Work that may write anything.
    Any,
    /// The rest (refreshes, textures, planes, host work).
    Other,
}

/// The fills of a list's `steps` that read only bytes a copy at its place
/// wrote earlier in the list, each with the address of the same bytes in
/// that copy's source: (place of the fill, address to read instead).
///
/// Taken only where the fill finds the same bytes either way: all its bytes
/// lie in the copy's destination; nothing of the list between the two writes
/// a byte of the copy's destination or of its source; nothing of the list
/// ahead of the copy writes its source; no work that may write anything
/// comes before the fill; source and destination do not overlap. Of two
/// copies that hold its bytes, the later.
///
/// The same bytes: on the CPU (no flight in the air writes source or
/// destination) [`Placed::prepare`] puts the source's bytes as they are at
/// the copy's turn into the destination, and the fill read them there at its
/// turn; nothing wrote either in between. With flights in the air the fill
/// is a step `card_steps` takes, and reads the source's host copy on the
/// card behind them, as it read the destination's (the reasons it gives,
/// "Why that is the value the CPU would have read after the wait", hold for
/// any bytes it reads).
pub(super) fn sources(steps: &[Seen]) -> Vec<(usize, usize)> {
    let meet = |a: (usize, usize), b: (usize, usize)| a.0 < b.1 && b.0 < a.1;
    // What the list wrote so far, and the copies whose bytes still stand
    // (destination, source, bytes).
    let mut wrote: Vec<(usize, usize)> = Vec::new();
    let mut standing: Vec<(usize, usize, usize)> = Vec::new();
    let mut out = Vec::new();
    for (i, step) in steps.iter().enumerate() {
        let written = match *step {
            Seen::Fill(src, len) => {
                if let Some(&(dst, from, _)) =
                    standing.iter().rev().find(|&&(dst, _, n)| len > 0 && dst <= src && src + len <= dst + n)
                {
                    out.push((i, from + (src - dst)));
                }
                continue;
            }
            Seen::Placed(dst, _, len) | Seen::Writes(dst, len) => (dst, dst + len),
            // (It may have written any source: nothing behind it is taken.)
            Seen::Any => return out,
            Seen::Other => continue,
        };
        standing.retain(|&(dst, src, n)| !meet((dst, dst + n), written) && !meet((src, src + n), written));
        if let Seen::Placed(dst, src, len) = *step {
            let (to, from) = ((dst, dst + len), (src, src + len));
            if len > 0 && !meet(to, from) && !wrote.iter().any(|&w| meet(w, from)) {
                standing.push((dst, src, len));
            }
        }
        wrote.push(written);
    }
    out
}

/// [`sources`] over the steps of a list as it is closed: the fills found
/// read the copy's source. A submission with flights in the air that write
/// the copy's destination then neither waits for them for the fill
/// ([`read_by`]) nor is refused on the card (the copy at its place no
/// longer stands in the way of what `card_steps` takes). How many fills,
/// and their bytes.
pub(super) fn fills_to_sources(steps: &mut [Step]) -> (u64, u64) {
    if !steps.iter().any(|s| matches!(s, Step::Placed(_))) {
        return (0, 0);
    }
    let seen: Vec<Seen> = steps
        .iter()
        .map(|step| match step {
            Step::Placed(p) => Seen::Placed(p.dst, p.src, p.len),
            &Step::Fill(_, src, len, _) => Seen::Fill(src, len),
            &Step::Copy(dst, _, len) => Seen::Writes(dst, len),
            &Step::GpuWrite(_, at, len) => Seen::Writes(at, len),
            Step::Run(_) => Seen::Any,
            _ => Seen::Other,
        })
        .collect();
    let (mut fills, mut bytes) = (0, 0);
    for (i, from) in sources(&seen) {
        if let Step::Fill(_, src, len, _) = &mut steps[i] {
            *src = from;
            fills += 1;
            bytes += *len as u64;
        }
    }
    (fills, bytes)
}

/// Everything recorded so far is done, and seen, before what follows.
///
/// # Safety
/// An open list.
unsafe fn wait_for_all(host: &Host, list: &ID3D12GraphicsCommandList) {
    static ENHANCED: OnceLock<bool> = OnceLock::new();
    let enhanced = *ENHANCED.get_or_init(|| {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: a feature structure of its size.
        let known = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            )
        };
        known.is_ok() && o.EnhancedBarriersSupported.as_bool()
    });
    // SAFETY: the caller's.
    unsafe {
        if enhanced && let Ok(list) = list.cast::<ID3D12GraphicsCommandList7>() {
            let all = [D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
            }];
            list.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: all.as_ptr(),
                },
            }]);
            return;
        }
        let alias = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    pResourceAfter: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        let uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        list.ResourceBarrier(&[alias, uav]);
    }
}

/// The host copy of `[src, src + len)` if shaders write it: what it holds at
/// a place in a list is not what title memory holds at submission.
fn shaders_own(src: usize, len: usize) -> Option<std::sync::Arc<Shadow>> {
    crate::shadow::peek(src as u64, len as u64).filter(|s| s.written() && !s.in_place())
}

impl HostList {
    /// Copies `len` bytes of title memory at `src` to `dst`, at this place of
    /// the list (see the file). `false` if it is to be done at submission.
    pub(crate) fn place_copy(&self, dst: usize, src: usize, len: usize) -> bool {
        if !on() {
            return false;
        }
        let Some(host) = host() else {
            return false;
        };
        let Some(to) = crate::shadow::peek(dst as u64, len as u64).filter(|s| !s.in_place()) else {
            return false;
        };
        let own = shaders_own(src, len);
        let scratch = match &own {
            Some(_) => None,
            None if len <= MOST => match self.scratch_at(len as u64) {
                Some(scratch) => Some(scratch),
                None => return false,
            },
            None => return false,
        };
        let at = to.offset(dst as u64);
        // What the title's CPU wrote around and under it so far goes first.
        to.refresh(self, dst as u64, len as u64);
        // SAFETY (both): an open list; live buffers (the list holds the
        // copies and its scratch memory), ranges inside them.
        unsafe { wait_for_all(host, &self.list) };
        match (&own, &scratch) {
            (Some(from), _) => {
                from.refresh(self, src as u64, len as u64);
                let offset = from.offset(src as u64);
                if from.buffer.as_raw() == to.buffer.as_raw() {
                    let Some(between) = self.between(host, len as u64) else {
                        return false;
                    };
                    unsafe {
                        self.list.CopyBufferRegion(&between, 0, &from.buffer, offset, len as u64);
                        self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                        wait_for_all(host, &self.list);
                        self.list.CopyBufferRegion(&to.buffer, at, &between, 0, len as u64);
                    }
                } else {
                    unsafe { self.list.CopyBufferRegion(&to.buffer, at, &from.buffer, offset, len as u64) };
                }
                STATS[2].fetch_add(1, Ordering::Relaxed);
            }
            (None, Some((from, offset, _))) => unsafe {
                self.list.CopyBufferRegion(&to.buffer, at, from, *offset, len as u64);
            },
            (None, None) => return false,
        }
        unsafe { wait_for_all(host, &self.list) };
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(len as u64, Ordering::Relaxed);
        to.gpu_writes(self, dst as u64, len as u64);
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Placed(Placed {
            dst,
            src,
            len,
            shadow: to,
            from: scratch.map(|s| s.2 as usize),
        }));
        deferred.title_written();
        self.changed_something();
        true
    }

    /// For a copy of `[src, src + len)` into a texture: a buffer (readable by
    /// copies) that holds what shaders wrote there, at this place of the list.
    /// `None` where shaders do not write it.
    pub(crate) fn place_source(&self, src: usize, len: usize) -> Option<ID3D12Resource> {
        if !on() {
            return None;
        }
        let host = host()?;
        let from = shaders_own(src, len)?;
        let between = self.between(host, len as u64)?;
        from.refresh(self, src as u64, len as u64);
        STATS[3].fetch_add(1, Ordering::Relaxed);
        // SAFETY: an open list; live buffers, ranges inside them.
        unsafe {
            wait_for_all(host, &self.list);
            self.list.CopyBufferRegion(&between, 0, &from.buffer, from.offset(src as u64), len as u64);
            self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            wait_for_all(host, &self.list);
        }
        Some(between)
    }

    /// A buffer on the card for this recording alone.
    fn between(&self, host: &Host, len: u64) -> Option<ID3D12Resource> {
        let buffer = host.uav_buffer(len.next_multiple_of(1 << 16))?;
        name(&buffer, || "bytes between copies".into());
        self.keep(&buffer);
        Some(buffer)
    }
}

#[cfg(test)]
mod tests {
    use super::{Seen, sources};

    /// A copy of 0x100 bytes from 0x5000 to 0x1000.
    const COPY: Seen = Seen::Placed(0x1000, 0x5000, 0x100);

    #[test]
    fn a_fill_of_what_a_copy_wrote_reads_the_copys_source() {
        let steps = [COPY, Seen::Other, Seen::Fill(0x1020, 0x40), Seen::Fill(0x1000, 0x100)];
        assert_eq!(sources(&steps), [(2, 0x5020), (3, 0x5000)]);
    }

    #[test]
    fn only_a_fill_that_lies_all_in_the_destination_and_behind_the_copy() {
        let steps = [Seen::Fill(0x1020, 0x40), COPY, Seen::Fill(0x10f0, 0x20), Seen::Fill(0xff0, 0x20), Seen::Fill(0x1040, 0)];
        assert!(sources(&steps).is_empty());
    }

    #[test]
    fn a_write_in_between_of_the_destination_or_the_source_leaves_the_fill() {
        for write in [Seen::Writes(0x10f8, 4), Seen::Writes(0x50f8, 4), Seen::Placed(0x50f0, 0x9000, 0x20), Seen::Any] {
            let steps = [COPY, write, Seen::Fill(0x1020, 0x40)];
            assert!(sources(&steps).is_empty(), "{write:?}");
        }
        // Elsewhere it does not matter.
        let steps = [COPY, Seen::Writes(0x2000, 0x100), Seen::Placed(0x3000, 0x4000, 0x10), Seen::Fill(0x1020, 0x40)];
        assert_eq!(sources(&steps), [(3, 0x5020)]);
    }

    #[test]
    fn a_source_written_ahead_of_the_copy_or_work_that_writes_anything_leaves_it() {
        let steps = [Seen::Writes(0x5080, 8), COPY, Seen::Fill(0x1020, 0x40)];
        assert!(sources(&steps).is_empty());
        let steps = [Seen::Any, COPY, Seen::Fill(0x1020, 0x40)];
        assert!(sources(&steps).is_empty());
        // A write of the destination ahead of the copy does not matter.
        let steps = [Seen::Writes(0x1000, 0x100), COPY, Seen::Fill(0x1020, 0x40)];
        assert_eq!(sources(&steps), [(2, 0x5020)]);
    }

    #[test]
    fn the_later_of_two_copies_and_never_a_copy_onto_its_own_source() {
        // The second copy writes over part of the first: the first no longer
        // stands at all, and a fill beyond the second's bytes is left.
        let steps = [COPY, Seen::Placed(0x1000, 0x7000, 0x80), Seen::Fill(0x1010, 0x10), Seen::Fill(0x1090, 0x10)];
        assert_eq!(sources(&steps), [(2, 0x7010)]);
        let steps = [Seen::Placed(0x1000, 0x1040, 0x100), Seen::Fill(0x1000, 0x10)];
        assert!(sources(&steps).is_empty());
    }

    /// What copies with two sides cost to make (ignored: a measurement for
    /// `VICTORY_CARD_ALL`): buffers of 64 KiB on the card and in the PC's
    /// memory.
    #[test]
    #[ignore]
    fn small_buffers_cost() {
        let Some(host) = super::host() else {
            return;
        };
        const N: usize = 1000;
        let used = || host.video_memory().map_or(0, |m| m[1] >> 20);
        let before = used();
        let t = std::time::Instant::now();
        let card: Vec<_> = (0..N).map(|_| host.uav_buffer(1 << 16)).collect();
        let card_us = t.elapsed().as_micros() as f64 / N as f64;
        let after = used();
        let t = std::time::Instant::now();
        let pc: Vec<_> = (0..N).map(|_| host.shared_buffer(1 << 16)).collect();
        let pc_us = t.elapsed().as_micros() as f64 / N as f64;
        println!(
            "{N} buffers of 64 KiB: on the card {card_us:.0} us each, {} MB of its memory; in the PC's memory {pc_us:.0} us each",
            after.saturating_sub(before)
        );
        drop((card, pc));
    }
}
