//! Host-memory admission for speculative texture work and reusable upload storage.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
static PRESSURED: AtomicBool = AtomicBool::new(false);
static HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);

fn memory_status() -> Option<MEMORYSTATUSEX> {
    // SAFETY: the API initializes the fields of a correctly sized structure.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

// The texture sweep may run for seconds inside a single submitted frame.
static NEXT_COMMIT_SAMPLE: AtomicU64 = AtomicU64::new(0);
static AVAILABLE_COMMIT: AtomicU64 = AtomicU64::new(u64::MAX);
static RETRY_UPLOAD_AT: AtomicU64 = AtomicU64::new(0);
/// When an allocation of the PC's memory the card uses last failed (ms; 0:
/// never).
static STARVED_AT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn allocation_error(error: &windows::core::Error) {
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        let now = crate::host::coarse_ms();
        RETRY_UPLOAD_AT.fetch_max(now.saturating_add(500), Ordering::Relaxed);
        STARVED_AT.store(now.max(1), Ordering::Relaxed);
    }
}

/// An allocation of the PC's memory the card uses (upload, shared,
/// read-back) failed in the last 3 s: the spare list chunks are what lists
/// can still use, and idle copies go sooner.
pub(crate) fn starved() -> bool {
    starved_at(STARVED_AT.load(Ordering::Relaxed), crate::host::coarse_ms())
}

fn starved_at(at: u64, now: u64) -> bool {
    at != 0 && now < at.saturating_add(3_000)
}

thread_local! {
    static STAGING_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn note_staging_deferred() {
    STAGING_DEFERRED.set(true);
}

pub(crate) fn take_staging_deferred() -> bool {
    STAGING_DEFERRED.replace(false)
}

pub(crate) fn upload_refused() -> bool {
    crate::host::coarse_ms() < RETRY_UPLOAD_AT.load(Ordering::Relaxed)
}

fn sample_commit(now: u64) -> u64 {
    let next = NEXT_COMMIT_SAMPLE.load(Ordering::Relaxed);
    if now >= next
        && NEXT_COMMIT_SAMPLE
            .compare_exchange(next, now.saturating_add(32), Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        && let Some(status) = memory_status()
    {
        AVAILABLE_COMMIT.store(status.ullAvailPageFile, Ordering::Relaxed);
    }
    AVAILABLE_COMMIT.load(Ordering::Relaxed)
}

fn has_upload_reserve(commit: u64, bake: bool) -> bool {
    // Keep a protective floor against Rust/game OOM aborts without starving
    // bindless world textures or one-shot ped decoration bakes when steady-state
    // commit headroom sits in the 1-4 GiB range on 32 GiB hosts.
    commit >= if bake { 256 * MIB } else { 512 * MIB }
}

fn has_growth_reserve(commit: u64, bake: bool) -> bool {
    // Growing a fresh 64 MiB upload block for speculative bindless prefetch
    // requires more headroom than reusing slices already committed inside the
    // staging pool.
    commit >= if bake { 256 * MIB } else { 1024 * MIB }
}

/// Leave commit for game allocations and submissions already in flight while
/// still letting bindless textures and one-shot material bakes upload.
pub(crate) fn admit_texture_pass(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_upload_reserve(sample_commit(now), bake)
}

/// Whether the staging allocator may commit a brand-new OS upload buffer
/// (reusing existing free ranges in already-committed pool blocks stays open
/// whenever `admit_texture_pass` is true).
pub(crate) fn allow_staging_growth(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_growth_reserve(sample_commit(now), bake)
}

pub(crate) fn limited_host_ram() -> bool {
    static LIMITED: OnceLock<bool> = OnceLock::new();
    *LIMITED.get_or_init(|| memory_status().is_some_and(|s| s.ullTotalPhys <= 32 * GIB))
}

fn next_pressure(was: bool, physical: u64, commit: u64) -> bool {
    if was {
        physical < 5 * GIB || commit < 6 * GIB
    } else {
        physical <= 3 * GIB || commit <= 4 * GIB
    }
}

/// Called by the once-per-second submission sweep. A failed sample keeps the last good state.
pub(crate) fn refresh() {
    let Some(status) = memory_status() else { return };
    let (physical, commit) = (status.ullAvailPhys, status.ullAvailPageFile);
    HEADROOM.store(physical.min(commit), Ordering::Relaxed);
    let was = pressured();
    let pressure = next_pressure(was, physical, commit);
    if pressure != was {
        PRESSURED.store(pressure, Ordering::Relaxed);
        if pressure {
            tracing::warn!(
                pid = std::process::id(),
                frame = crate::frame::current(),
                physical_free_mib = physical >> 20,
                available_commit_mib = commit >> 20,
                buffer_mirror_span_mib = crate::shadow::live_span_bytes() >> 20,
                texture_staging_mib = crate::texture::live_staging_bytes() >> 20,
                spare_scratch_mib = crate::host::ALIVE[4].load(Ordering::Relaxed) >> 20,
                game_filled_gpu_texture_mib = crate::resource::KINDS[1].load(Ordering::Relaxed) >> 20,
                "host memory pressure: limiting texture prefetch and idle upload storage"
            );
        } else {
            tracing::info!(physical_free_mib = physical >> 20, available_commit_mib = commit >> 20, "host memory pressure cleared");
        }
    }
    refresh_shared();
}

/// Near the ceiling of the PC's memory shared with the card ([`shared_tight`]).
static SHARED_TIGHT: AtomicBool = AtomicBool::new(false);

/// Half the margin left ([`shared_full`]).
static SHARED_FULL: AtomicBool = AtomicBool::new(false);

/// Less than twice the margin left ([`shared_short`]).
static SHARED_SHORT: AtomicBool = AtomicBool::new(false);

/// Three margins or more left ([`shared_roomy`]).
static SHARED_ROOMY: AtomicBool = AtomicBool::new(false);

/// The margin kept under the budget the system gives this process of the PC's
/// memory shared with the card: a twelfth of the budget, 512 MiB to 1,536 MiB
/// (`VICTORY_SHARED_MARGIN_MB=<n>` sets it; 0: no guard). On a PC of 16 GB the
/// budget is about 7.3 GiB and the system refuses what goes past it: the
/// out-of-memory spells of 27/11 began there, the commit and the card's own
/// memory far from their ends.
fn shared_margin(budget: u64) -> Option<u64> {
    static SET: OnceLock<Option<u64>> = OnceLock::new();
    let set = *SET.get_or_init(|| {
        std::env::var("VICTORY_SHARED_MARGIN_MB").ok().and_then(|v| v.trim().parse::<u64>().ok())
    });
    margin_for(set, budget)
}

fn margin_for(set: Option<u64>, budget: u64) -> Option<u64> {
    match set {
        Some(0) => None,
        Some(mb) => Some(mb * MIB),
        None => Some((budget / 12).clamp(512 * MIB, 1536 * MIB)),
    }
}

/// Near the ceiling: entered with less than the margin left, left 256 MiB
/// further down.
fn next_shared_tight(was: bool, budget: u64, used: u64, margin: u64) -> bool {
    budget != 0 && used.saturating_add(margin + if was { 256 * MIB } else { 0 }) > budget
}

/// The shared memory's state, with the sweep: logged when it changes.
fn refresh_shared() {
    let Some([_, _, budget, used]) = crate::host::host().and_then(|h| h.video_memory()) else { return };
    let Some(margin) = shared_margin(budget) else { return };
    let was = SHARED_TIGHT.load(Ordering::Relaxed);
    let tight = next_shared_tight(was, budget, used, margin);
    SHARED_FULL.store(budget != 0 && used.saturating_add(margin / 2) > budget, Ordering::Relaxed);
    SHARED_SHORT.store(budget != 0 && used.saturating_add(margin * 2) > budget, Ordering::Relaxed);
    SHARED_ROOMY.store(budget != 0 && used.saturating_add(margin * 3) <= budget, Ordering::Relaxed);
    if tight != was {
        SHARED_TIGHT.store(tight, Ordering::Relaxed);
        tracing::warn!(
            shared_budget_mib = budget >> 20,
            shared_used_mib = used >> 20,
            margin_mib = margin >> 20,
            tight,
            "the PC's memory shared with the card: {}",
            if tight {
                "near its ceiling, new texture copies and staging wait (VICTORY_SHARED_MARGIN_MB=0: no guard)"
            } else {
                "room again"
            }
        );
    }
}

/// Near the ceiling of the PC's memory shared with the card, or an
/// allocation there just failed ([`starved`]): new texture copies and
/// staging wait.
pub(crate) fn shared_tight() -> bool {
    SHARED_TIGHT.load(Ordering::Relaxed) || starved()
}

/// Half the margin under the ceiling of the PC's memory shared with the
/// card is left, or an allocation there just failed: no new window of title
/// memory is made at all (`crate::shadow::loose`), so that what is left goes
/// to what a list cannot run without (its scratch, the fetch of what
/// shaders wrote, read-backs). Past the ceiling the system refuses those,
/// and the runs of 27/11 ended on one of them each time (c2 to c6).
pub(crate) fn shared_full() -> bool {
    SHARED_FULL.load(Ordering::Relaxed) || starved()
}

/// Less than twice the margin under the ceiling of the PC's memory shared
/// with the card is left (on a PC of 16 GB about 6.2 GB used of 7.3): the
/// pass over the heap starts letting go of the windows of a scene left
/// behind (`draw::evict_windows`); with more room it makes again the slots
/// it let go of nearer the ceiling.
pub(crate) fn shared_short() -> bool {
    SHARED_SHORT.load(Ordering::Relaxed) || starved()
}

/// Three times the margin or more under the ceiling of the PC's memory
/// shared with the card is left (on a PC of 16 GB about 5.6 GB used of 7.3
/// or less), and no allocation there just failed: one margin below where
/// the pass over the heap starts letting go of windows ([`shared_short`]),
/// it makes again the slots of windows a draw read that it let go of
/// (`draw::heap_buffer_pass`, E29b), so that what it makes again does not
/// take the memory back to where it lets go.
pub(crate) fn shared_roomy() -> bool {
    SHARED_ROOMY.load(Ordering::Relaxed) && !starved()
}

pub(crate) fn headroom() -> Option<u64> {
    let bytes = HEADROOM.load(Ordering::Relaxed);
    (bytes != u64::MAX).then_some(bytes)
}

pub(crate) fn pressured() -> bool {
    PRESSURED.load(Ordering::Relaxed)
}

/// True when OS commit headroom is critically low (< 1.5 GiB) or an allocation
/// just failed with `E_OUTOFMEMORY`, requiring emergency throttling.
pub(crate) fn critical_commit() -> bool {
    let now = crate::host::coarse_ms();
    now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) || sample_commit(now) < 1536 * MIB
}

/// A soft per-frame admission limit. A single texture can cross it. The
/// queue retains unserved slots so they can be retried on later frames.
pub(crate) fn prefetch_limit(bytes: u64, pressure: bool, critical: bool, limited: bool, staging: u64) -> u64 {
    if critical {
        bytes.min(16 << 20)
    } else if pressure || (limited && staging >= GIB) {
        bytes.min(64 << 20)
    } else {
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bake_and_lookahead_leave_room_for_live_game_allocations() {
        for (commit, bake, lookahead, growth) in [
            (128 * MIB, false, false, false),
            (256 * MIB, true, false, false),
            (512 * MIB, true, true, false),
            (768 * MIB, true, true, false),
            (1024 * MIB, true, true, true),
        ] {
            assert_eq!(has_upload_reserve(commit, true), bake);
            assert_eq!(has_upload_reserve(commit, false), lookahead);
            assert_eq!(has_growth_reserve(commit, false), growth);
        }
    }

    /// An allocation failure starves for 3 s; never failing, never.
    #[test]
    fn starved_for_three_seconds_after_a_failure() {
        assert!(!starved_at(0, 10_000));
        assert!(starved_at(10_000, 10_000));
        assert!(starved_at(10_000, 12_999));
        assert!(!starved_at(10_000, 13_000));
    }

    /// The shared memory's margin: a twelfth of the budget within 512 MiB to
    /// 1,536 MiB, or what is set; 0 sets no guard. Near the ceiling from the
    /// margin on, and back 256 MiB further down (this PC: a budget of
    /// 7,492 MiB, tight past 6,868 MiB, room again at 6,612 MiB).
    #[test]
    fn the_shared_guard_keeps_a_margin_with_hysteresis() {
        assert_eq!(margin_for(None, 7488 * MIB), Some(624 * MIB));
        assert_eq!(margin_for(None, 4 * GIB), Some(512 * MIB));
        assert_eq!(margin_for(None, 64 * GIB), Some(1536 * MIB));
        assert_eq!(margin_for(Some(0), 7492 * MIB), None);
        assert_eq!(margin_for(Some(800), 7492 * MIB), Some(800 * MIB));
        let (budget, margin) = (7492 * MIB, 624 * MIB);
        assert!(!next_shared_tight(false, budget, 6868 * MIB, margin));
        assert!(next_shared_tight(false, budget, 6869 * MIB, margin));
        assert!(next_shared_tight(true, budget, 6613 * MIB, margin));
        assert!(!next_shared_tight(true, budget, 6612 * MIB, margin));
        // No budget known: never tight.
        assert!(!next_shared_tight(false, 0, 6 * GIB, margin));
    }

    #[test]
    fn either_constraint_enters_pressure_and_both_must_recover() {
        assert!(next_pressure(false, 12 * GIB, 4 * GIB));
        assert!(next_pressure(false, 3 * GIB, 16 * GIB));
        assert!(next_pressure(true, 4 * GIB, 7 * GIB));
        assert!(next_pressure(true, 6 * GIB, 5 * GIB));
        assert!(!next_pressure(true, 5 * GIB, 6 * GIB));
        assert!(!next_pressure(false, 4 * GIB, 5 * GIB));
    }

    #[test]
    fn prefetch_respects_existing_budgets_and_resumes_after_recovery() {
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB - 1), 512 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, false, 2 * GIB), 512 << 20);
        assert_eq!(prefetch_limit(0, true, true, false, 0), 0);
        assert_eq!(prefetch_limit(8 << 20, true, true, false, 0), 8 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, false, false, 0), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, true, false, 0), 16 << 20);
        assert_eq!(prefetch_limit(192 << 20, false, false, false, 0), 192 << 20);
    }
}
