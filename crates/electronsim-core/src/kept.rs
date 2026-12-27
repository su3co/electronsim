//! What a process keeps from one call to the next, such as an open GPU.

use rayon::{ThreadPool, ThreadPoolBuilder};
use std::sync::{Arc, Mutex};

/// Handles kept for the life of the process that opened them.
///
/// A process forked from it (Python's multiprocessing does that on Linux)
/// inherits the memory but not the right to the handles: a driver's queues
/// are then written by two processes, and releasing a handle in one takes it
/// from the other. The child therefore finds nothing here, and the inherited
/// handles are left as they are, neither used nor released.
pub struct Kept<T>(Mutex<State<T>>);

struct State<T> {
    process: u32,
    kept: Vec<T>,
    inherited: bool,
}

impl<T> Kept<T> {
    pub const fn new() -> Kept<T> {
        Kept(Mutex::new(State { process: 0, kept: Vec::new(), inherited: false }))
    }

    /// Look at, add to or take from what this process keeps.
    pub fn with<R>(&self, f: impl FnOnce(&mut Vec<T>) -> R) -> R {
        self.of(std::process::id(), |state| f(&mut state.kept))
    }

    /// Whether a process that this one was forked from had kept something
    /// here. A driver that it had used is then not asked (see [`forked`]).
    pub fn inherited(&self) -> bool {
        self.of(std::process::id(), |state| state.inherited)
    }

    fn of<R>(&self, process: u32, f: impl FnOnce(&mut State<T>) -> R) -> R {
        let mut state = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if state.process != process {
            let parents = std::mem::take(&mut state.kept);
            state.inherited |= !parents.is_empty();
            std::mem::forget(parents);
            state.process = process;
        }
        f(&mut state)
    }
}

impl<T> Default for Kept<T> {
    fn default() -> Self {
        Kept::new()
    }
}

/// Why a process forked from one that has used a GPU through `interface` is
/// refused it. It has a copy of the memory of the driver, with its locks as
/// they were, and none of its threads: NVIDIA's Vulkan driver waited there
/// for ever, CUDA answers with an error or ends the process, Metal ends it.
pub fn forked(interface: &str) -> String {
    format!("{interface} does not work in a process forked from one that has used it: start the process afresh (Python: multiprocessing.get_context(\"spawn\"))")
}

/// Run `f` with its parallel loops on threads of this process, as many as
/// `RAYON_NUM_THREADS` says or the machine has.
///
/// The pool that rayon makes for a process is inherited by one forked from
/// it, without its threads: a parallel loop there waited for them for ever.
/// The threads used here are [`Kept`] by the process that started them.
pub fn on_own_threads<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    static POOL: Kept<Arc<ThreadPool>> = Kept::new();
    // (inside a parallel loop already: its threads are there)
    if rayon::current_thread_index().is_some() {
        return f();
    }
    let pool = POOL.with(|kept| {
        if kept.is_empty() {
            kept.extend(ThreadPoolBuilder::new().build().ok().map(Arc::new));
        }
        kept.first().cloned()
    });
    match pool {
        Some(pool) => pool.install(f),
        None => f(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_forked_process_finds_nothing_and_releases_nothing() {
        let kept: Kept<Arc<&str>> = Kept::new();
        let handle = Arc::new("a GPU");
        kept.of(100, |s| s.kept.push(handle.clone()));
        assert_eq!(kept.of(100, |s| s.kept.len()), 1);
        assert!(!kept.of(100, |s| s.inherited));
        // the child: an empty list, and the parent's handle is still held
        assert_eq!(kept.of(101, |s| s.kept.len()), 0);
        assert_eq!(Arc::strong_count(&handle), 2);
        assert!(kept.of(101, |s| s.inherited));
        // what the child opens is its own, and is released when it lets go
        let own = Arc::new("the same GPU, opened again");
        kept.of(101, |s| s.kept.push(own.clone()));
        assert_eq!(kept.of(101, |s| std::mem::take(&mut s.kept).len()), 1);
        assert_eq!(Arc::strong_count(&own), 1);
    }
}
