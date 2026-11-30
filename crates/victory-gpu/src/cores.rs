//! Which processors our own threads run on, where a processor has two kinds
//! of cores. `cpu_sets` and `keep_on_fast_cores` are fxceless/victory-fork's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this).

/// The system's processor sets of group 0: each one's id and its efficiency
/// class (higher is faster).
fn cpu_sets() -> Vec<(u32, u8)> {
    sets_of_cores().into_iter().map(|(id, _, class)| (id, class)).collect()
}

/// [`cpu_sets`] with the core each set is a processor of: id, the core's
/// index, efficiency class.
fn sets_of_cores() -> Vec<(u32, u8, u8)> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sets = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 {
            sets.push((set.Id, set.CoreIndex, set.EfficiencyClass));
        }
        at += info.Size as usize;
    }
    sets
}

/// The sets of the fastest class, if there are slower ones too.
fn fast_of(sets: &[(u32, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let fast: Vec<u32> = sets.iter().filter(|c| c.1 == best).map(|c| c.0).collect();
    if fast.len() == sets.len() { Vec::new() } else { fast }
}

/// `VICTORY_FAST_CORES`: 0: no thread asks; 1: the threads a frame waits for
/// one by one; 2 (the default): the threads they share their work with too;
/// 3: those that work beside the rest as well (lists translated, descriptors
/// made): more threads by then than the fast cores run at a time, while the
/// slow ones stood idle.
fn stage() -> u32 {
    static STAGE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| std::env::var("VICTORY_FAST_CORES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// Asks the system to run the calling thread, which a frame waits for, on
/// the fast cores only, where the processor has two kinds. That fork's submit
/// thread was found on a slow one in 1,529 looks of 24,021. (A selection of
/// processors is a preference the scheduler keeps unless nothing of it is
/// free.) The title's threads are not asked for.
pub(crate) fn keep_on_fast_cores(what: &str) {
    ask(what, 1);
}

/// [`keep_on_fast_cores`] for one of the threads a submission's preparing or
/// a landing shares its work with.
pub(crate) fn keep_helper_on_fast_cores(what: &str) {
    ask(what, 2);
}

/// [`keep_on_fast_cores`] for one of many threads whose work is ahead of what
/// a frame waits for.
pub(crate) fn keep_many_on_fast_cores(what: &str) {
    ask(what, 3);
}

/// Whether the submitting thread is given a core of its own
/// (`VICTORY_SUBMIT_CORE=1`; off by default): [`keep_own_core`].
fn own_core_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_CORE").is_some_and(|v| v == "1"))
}

/// Of the processor sets `sets` (id, core, class): those of the core given
/// to one thread alone, and all the others. The last core of those with the
/// most sets (two where a core runs two threads at once): the first takes
/// most of the system's interrupts. None on a processor with two kinds of
/// cores (the fast ones are asked for by [`ask`]) or with fewer than four.
fn one_core(sets: &[(u32, u8, u8)]) -> Option<(Vec<u32>, Vec<u32>)> {
    let class = sets.first()?.2;
    if sets.iter().any(|s| s.2 != class) {
        return None;
    }
    let mut cores: Vec<u8> = sets.iter().map(|s| s.1).collect();
    cores.sort_unstable();
    cores.dedup();
    if cores.len() < 4 {
        return None;
    }
    let count = |core: u8| sets.iter().filter(|s| s.1 == core).count();
    let most = cores.iter().map(|&c| count(c)).max()?;
    let core = *cores.iter().rev().find(|&&c| count(c) == most)?;
    let (mine, rest): (Vec<&(u32, u8, u8)>, Vec<&(u32, u8, u8)>) = sets.iter().partition(|s| s.1 == core);
    Some((mine.iter().map(|s| s.0).collect(), rest.iter().map(|s| s.0).collect()))
}

/// Gives the calling thread, the submitting one, a core of its own where
/// [`own_core_on`]: it is asked to run on that core's processors, and every
/// other thread of the process that asks for none of its own (the title's
/// with `VICTORY_TITLE_AFFINITY=0`, those that translate lists, our
/// helpers) to keep off them.
///
/// Why: each of the six cores of a Ryzen 5 5600 runs two threads. At the bar
/// at night (runs v1, n26 of 30/11) our threads kept some six of its twelve
/// processors busy and the title's more, and nothing kept the others off
/// the core of the submitting thread, which every frame waits for: 60-63 ms
/// of work a frame of its own, the card idle behind it 10-15 ms. Two threads
/// on one core each run slower than one alone. (A selection of processors is
/// a preference the scheduler keeps unless nothing of it is free.)
pub(crate) fn keep_own_core(what: &str) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, SetProcessDefaultCpuSets, SetThreadSelectedCpuSets,
    };
    if !own_core_on() {
        return;
    }
    let sets = sets_of_cores();
    let Some((mine, rest)) = one_core(&sets) else {
        tracing::warn!(
            what,
            sets = sets.len(),
            "no core of its own for the thread (VICTORY_SUBMIT_CORE=1): it needs four cores of one kind at least"
        );
        return;
    };
    // SAFETY: our own thread and a list of the system's own set ids.
    if unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), mine.as_ptr(), mine.len() as u32) } == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be given a core of its own (VICTORY_SUBMIT_CORE=1)");
        return;
    }
    // SAFETY: our own process and a list of the system's own set ids.
    let others = unsafe { SetProcessDefaultCpuSets(GetCurrentProcess(), rest.as_ptr(), rest.len() as u32) } != 0;
    if others {
        tracing::info!(
            what,
            sets = ?mine,
            others = rest.len(),
            "the thread has a core of its own, the process's other threads are kept off it (VICTORY_SUBMIT_CORE=1)"
        );
    } else {
        tracing::warn!(
            what,
            error = %std::io::Error::last_os_error(),
            "the thread runs on a core of its own, but the process's other threads could not be kept off it (VICTORY_SUBMIT_CORE=1)"
        );
    }
}

/// The priority our own threads that a frame waits for, and those they share
/// their work with, run at (`VICTORY_HELPER_PRIORITY=<n>`, a thread priority
/// from -2 to 2; not given: as made, normal, the submitting thread above
/// normal). A frame's timeline in the first gameplay area (run timeline,
/// 2026-11-26) had such threads woken and not running yet for 4-11 ms of its
/// chain: the listing threads up to 5.4 ms at a time, while the title's own
/// workers held every processor.
fn helper_priority() -> Option<i32> {
    static PRIORITY: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    *PRIORITY.get_or_init(|| {
        std::env::var("VICTORY_HELPER_PRIORITY").ok().and_then(|v| v.trim().parse::<i32>().ok()).map(|p| p.clamp(-2, 2))
    })
}

fn ask(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, SetThreadSelectedCpuSets};
    if let Some(priority) = helper_priority() {
        // SAFETY: this thread's own priority.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), priority) } != 0;
        tracing::debug!(what, priority, set, "the thread's priority (VICTORY_HELPER_PRIORITY)");
    }
    if stage() < from {
        return;
    }
    static FAST: std::sync::OnceLock<(Vec<u32>, usize)> = std::sync::OnceLock::new();
    let (fast, of) = FAST.get_or_init(|| {
        let sets = cpu_sets();
        (fast_of(&sets), sets.len())
    });
    // All alike (or nothing known): nothing to ask for.
    if fast.is_empty() {
        return;
    }
    // SAFETY: our own thread and a list of the system's own set ids.
    let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), fast.as_ptr(), fast.len() as u32) };
    if ok == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on the fast cores");
    } else {
        tracing::info!(what, fast = fast.len(), of, "the thread is kept on the fast cores (VICTORY_FAST_CORES=0: not)");
    }
}

/// Whether the threads the submitting thread waits for run at its priority
/// (`VICTORY_HELPER_PRIORITY`, on unless `0`; `VICTORY_AB` can flip it while
/// the title runs): above normal, ahead of the title's threads and of the
/// threads that translate lists. They are the threads that spread its work
/// (`shadow::wide`, the pools of `land`), the one that makes the heaps'
/// records and the one that passes over the heap's views beside the lists.
///
/// On a processor with six cores (i5-12400F, 12 threads) the title's threads
/// and eight translating lists kept every core busy, and the submitting
/// thread (above normal since `queue::behind`) stood waiting for helpers at
/// normal priority that were not running. Measured with `VICTORY_AB` in one
/// run (run10, Series S at 540p, medians of 5-second windows in the world,
/// off / on): 8.6 / 9.6 fps, refreshes 23.1 / 17.6 ms a frame, waiting for
/// the heaps' records 6.2 / 2.5 ms, the card idle behind the submitting
/// thread 24.7 / 13.2 ms. Lowering the translating threads below normal as
/// well made each list call about 5 % slower, with no clear gain of its own.
fn helpers_raised() -> bool {
    crate::toggled!("VICTORY_HELPER_PRIORITY")
}

/// A helper's priority ([`helpers_raised`]). [`Self::keep`] is called before
/// each piece of work; it asks the system only when the switch has changed.
pub(crate) struct Priority {
    applied: Option<bool>,
}

impl Priority {
    pub(crate) fn new() -> Self {
        let mut priority = Self { applied: None };
        priority.keep();
        priority
    }

    pub(crate) fn keep(&mut self) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
        };
        let on = helpers_raised();
        if self.applied == Some(on) {
            return;
        }
        let priority = if on { THREAD_PRIORITY_ABOVE_NORMAL } else { THREAD_PRIORITY_NORMAL };
        // SAFETY: our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
        self.applied = Some(on);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_of(&[(256, 1), (257, 1), (258, 0)]), [256, 257]);
        assert!(fast_of(&[(256, 0), (257, 0)]).is_empty());
        assert!(fast_of(&[]).is_empty());
        assert!(!cpu_sets().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
    }

    /// Six cores of two threads each, as a Ryzen 5 5600 shows them.
    fn six_by_two() -> Vec<(u32, u8, u8)> {
        (0..12u32).map(|i| (256 + i, (i - i % 2) as u8, 0)).collect()
    }

    #[test]
    fn the_last_core_is_kept_for_one_thread_and_the_rest_for_the_others() {
        let (mine, rest) = one_core(&six_by_two()).unwrap();
        assert_eq!(mine, [266, 267]);
        assert_eq!(rest, (256..266).collect::<Vec<u32>>());
    }

    #[test]
    fn a_core_with_two_threads_goes_before_one_with_one() {
        let mut sets = six_by_two();
        sets.retain(|s| s.0 != 267);
        let (mine, rest) = one_core(&sets).unwrap();
        assert_eq!(mine, [264, 265]);
        assert_eq!(rest.len(), 9);
    }

    #[test]
    fn none_with_two_kinds_of_cores_or_too_few() {
        let mut sets = six_by_two();
        sets[0].2 = 1;
        assert!(one_core(&sets).is_none());
        assert!(one_core(&six_by_two()[..6]).is_none());
        assert!(one_core(&[]).is_none());
        // Cores of one thread each: one of them.
        let single: Vec<(u32, u8, u8)> = (0..6u32).map(|i| (256 + i, i as u8, 0)).collect();
        assert_eq!(one_core(&single).unwrap().0, [261]);
    }

    #[test]
    fn this_machine_has_its_sets_by_core() {
        let sets = sets_of_cores();
        assert_eq!(sets.len(), cpu_sets().len());
        assert!(!own_core_on() || std::env::var_os("VICTORY_SUBMIT_CORE").is_some());
    }
}
