//! What a process keeps from one call to the next, such as an open GPU.

use std::sync::Mutex;

/// Handles kept for the life of the process that opened them.
///
/// A process forked from it (Python's multiprocessing does that on Linux)
/// inherits the memory but not the right to the handles: a driver's queues
/// are then written by two processes, and releasing a handle in one takes it
/// from the other. The child therefore finds nothing here, opens what it
/// needs itself, and the inherited handles are left as they are, neither
/// used nor released.
pub struct Kept<T>(Mutex<(u32, Vec<T>)>);

impl<T> Kept<T> {
    pub const fn new() -> Kept<T> {
        Kept(Mutex::new((0, Vec::new())))
    }

    /// Look at, add to or take from what this process keeps.
    pub fn with<R>(&self, f: impl FnOnce(&mut Vec<T>) -> R) -> R {
        self.of(std::process::id(), f)
    }

    fn of<R>(&self, process: u32, f: impl FnOnce(&mut Vec<T>) -> R) -> R {
        let mut kept = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0 != process {
            std::mem::forget(std::mem::take(&mut kept.1));
            kept.0 = process;
        }
        f(&mut kept.1)
    }
}

impl<T> Default for Kept<T> {
    fn default() -> Self {
        Kept::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn a_forked_process_finds_nothing_and_releases_nothing() {
        let kept: Kept<Arc<&str>> = Kept::new();
        let handle = Arc::new("a GPU");
        kept.of(100, |k| k.push(handle.clone()));
        assert_eq!(kept.of(100, |k| k.len()), 1);
        // the child: an empty list, and the parent's handle is still held
        assert_eq!(kept.of(101, |k| k.len()), 0);
        assert_eq!(Arc::strong_count(&handle), 2);
        // what the child opens is its own, and is released when it lets go
        let own = Arc::new("the same GPU, opened again");
        kept.of(101, |k| k.push(own.clone()));
        assert_eq!(kept.of(101, |k| std::mem::take(k).len()), 1);
        assert_eq!(Arc::strong_count(&own), 1);
    }
}
