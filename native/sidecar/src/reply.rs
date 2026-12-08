//! The single stdout writer shared by the reader and every engine thread.

use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::Value;

use crate::frame::write_frame;

#[derive(Clone)]
pub struct Replier(Arc<Mutex<Box<dyn Write + Send>>>);

impl Replier {
    pub fn new(output: Box<dyn Write + Send>) -> Self {
        Self(Arc::new(Mutex::new(output)))
    }

    /// Sends `body` with `"id"` set; a request without an id gets no reply. A
    /// failed write means the client is gone, which stdin's end reports.
    pub fn reply(&self, id: Option<u64>, mut body: Value) {
        let Some(id) = id else { return };
        if let Value::Object(fields) = &mut body {
            fields.insert("id".into(), id.into());
        }
        let Ok(payload) = serde_json::to_vec(&body) else {
            return;
        };
        let mut output = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = write_frame(&mut *output, &payload);
    }
}

/// Milliseconds since `since`, to a microsecond.
pub fn elapsed_ms(since: Instant) -> f64 {
    (since.elapsed().as_secs_f64() * 1_000_000.0).round() / 1000.0
}
