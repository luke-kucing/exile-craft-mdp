use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

thread_local! {
    static CURRENT_CANCEL: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

/// RAII guard that binds a cooperative cancellation token to the current thread
/// and restores any previously active token on drop.
pub struct CancelGuard {
    prev: Option<Arc<AtomicBool>>,
}

impl CancelGuard {
    pub fn enter(token: Option<Arc<AtomicBool>>) -> Self {
        let prev = CURRENT_CANCEL.with(|cell| cell.replace(token));
        Self { prev }
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        CURRENT_CANCEL.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

/// Capture the active cancellation token on the current thread so it can be
/// propagated into Rayon parallel worker closures.
#[inline]
pub fn current_token() -> Option<Arc<AtomicBool>> {
    CURRENT_CANCEL.with(|cell| cell.borrow().clone())
}

/// Returns `true` if the active solve on this thread has been cancelled.
#[inline]
pub fn is_cancelled() -> bool {
    CURRENT_CANCEL.with(|cell| {
        cell.borrow()
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    })
}

/// Returns `Err(anyhow!("solve cancelled"))` when the active token is triggered.
#[inline]
pub fn check_cancelled() -> anyhow::Result<()> {
    if is_cancelled() {
        Err(anyhow::anyhow!("solve cancelled"))
    } else {
        Ok(())
    }
}
