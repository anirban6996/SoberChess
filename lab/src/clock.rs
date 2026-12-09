//! `std::time::Instant` panics on wasm32-unknown-unknown, so the search uses this
//! one in the lab: milliseconds from the page's `performance.now()`.

use std::time::Duration;

#[link(wasm_import_module = "env")]
extern "C" {
    fn now_ms() -> f64;
}

#[derive(Debug, Clone, Copy)]
pub struct Instant(f64);

impl Instant {
    pub fn now() -> Instant {
        Instant(unsafe { now_ms() })
    }

    pub fn elapsed(&self) -> Duration {
        Duration::from_secs_f64((Instant::now().0 - self.0).max(0.0) / 1000.0)
    }
}
