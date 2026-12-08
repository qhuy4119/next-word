//! C ABI for hosts that load the engine as WebAssembly with no imports.
//!
//! Memory is managed by the host: it allocates input buffers with `glx_alloc`,
//! writes UTF-8 or file bytes into them, passes (pointer, length) pairs, and
//! frees them with `glx_free`. Outputs (a suffix, a serialized state) are
//! written to a per-engine buffer read through `glx_out_ptr` and stay valid
//! until the next call on the same engine. Times are milliseconds since the
//! Unix epoch supplied by the host, because the module has no clock.
//!
//! Return codes: lengths are >= 0; -1 means no result; -2 invalid UTF-8;
//! -3 malformed or unsupported file.

use std::alloc::{Layout, alloc, dealloc};

use crate::engine::{Engine, EngineConfig, Mode};
use crate::format::{decode_model, decode_state, encode_state};

pub struct Instance {
    engine: Engine,
    out: Vec<u8>,
    confidence: f64,
    source: u32,
}

/// # Safety
/// `ptr..ptr+len` must be a live allocation from `glx_alloc` (or empty).
unsafe fn bytes<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

/// # Safety
/// As for [`bytes`].
unsafe fn text<'a>(ptr: *const u8, len: usize) -> Option<&'a str> {
    std::str::from_utf8(unsafe { bytes(ptr, len) }).ok()
}

/// # Safety
/// `h` must come from `glx_new`/`glx_new_default` and not be dropped.
unsafe fn instance<'a>(h: *mut Instance) -> &'a mut Instance {
    unsafe { &mut *h }
}

fn boxed(engine: Engine) -> *mut Instance {
    Box::into_raw(Box::new(Instance {
        engine,
        out: Vec::new(),
        confidence: 0.0,
        source: 0,
    }))
}

/// Allocates `len` bytes for the host to write into; returns null when `len` is 0 or memory is exhausted.
#[unsafe(no_mangle)]
pub extern "C" fn glx_alloc(len: usize) -> *mut u8 {
    match Layout::from_size_align(len, 1) {
        Ok(layout) if len > 0 => unsafe { alloc(layout) },
        _ => std::ptr::null_mut(),
    }
}

/// Frees a buffer from `glx_alloc` with the same length.
///
/// # Safety
/// `ptr` and `len` must match a prior `glx_alloc`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glx_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        unsafe { dealloc(ptr, Layout::from_size_align_unchecked(len, 1)) }
    }
}

/// Creates an engine from a `GLXM` prior model; returns null when the model is malformed.
///
/// # Safety
/// `model` must point to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glx_new(model: *const u8, len: usize) -> *mut Instance {
    match decode_model(unsafe { bytes(model, len) }) {
        Ok(trie) => boxed(Engine::new(trie, EngineConfig::default())),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Creates an engine with the bundled general-English prior.
#[cfg(feature = "embedded-model")]
#[unsafe(no_mangle)]
pub extern "C" fn glx_new_default() -> *mut Instance {
    let trie = decode_model(include_bytes!("../model/common-en.glxm")).expect("bundled model");
    boxed(Engine::new(trie, EngineConfig::default()))
}

/// Destroys an engine.
///
/// # Safety
/// `h` must come from `glx_new`/`glx_new_default` and not be used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glx_drop(h: *mut Instance) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h) });
    }
}

/// Selects the suggestion source: 0 dictionary only, 1 n-gram only, 2 combined.
/// Thresholds are n-gram confidences in [0, 1]; returns -1 for an unknown mode.
///
/// # Safety
/// `h` must be a live engine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glx_configure(
    h: *mut Instance,
    mode: u32,
    ngram_threshold: f64,
    combined_threshold: f64,
) -> i32 {
    let mode = match mode {
        0 => Mode::Dictionary,
        1 => Mode::Ngram,
        2 => Mode::Combined,
        _ => return -1,
    };
    let i = unsafe { instance(h) };
    let config = EngineConfig {
        mode,
        ngram_threshold,
        combined_threshold,
        ..*i.engine.config()
    };
    i.engine.set_config(config);
    0
}

/// Completion of the word `prefix` typed right after `before`. Returns the
/// suffix's byte length (suffix in the output buffer) or -1 for no suggestion.
///
/// # Safety
/// `h` must be a live engine; the pointers must cover their lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glx_lookup(
    h: *mut Instance,
    before: *const u8,
    before_len: usize,
    prefix: *const u8,
    prefix_len: usize,
    now: f64,
) -> i32 {
    let i = unsafe { instance(h) };
    let (Some(before), Some(prefix)) = (unsafe { text(before, before_len) }, unsafe {
        text(prefix, prefix_len)
    }) else {
        return -2;
    };
    match i.engine.lookup(before, prefix, now) {
        None => -1,
        Some(s) => {
            i.out.clear();
            i.out.extend_from_slice(s.suffix.as_bytes());
            i.confidence = s.confidence;
            i.source = s.source as u32;
            i.out.len() as i32
        }
    }
}

/// Confidence of the last suggestion from `glx_lookup`.
///
/// # Safety
/// `h` must be a live engine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glx_confidence(h: *mut Instance) -> f64 {
    unsafe { instance(h) }.confidence
}

/// Source of the last suggestion from `glx_lookup`: 1 dictionary, 2 n-gram.
///
/// # Safety
/// `h` must be a live engine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glx_source(h: *mut Instance) -> u32 {
    unsafe { instance(h) }.source
}

/// Start of the output buffer written by the last call that returned a length.
///
/// # Safety
/// `h` must be a live engine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glx_out_ptr(h: *mut Instance) -> *const u8 {
    unsafe { instance(h) }.out.as_ptr()
}

/// Learns a submitted prompt. Returns 0, or -2 for invalid UTF-8.
///
/// # Safety
/// `h` must be a live engine; `prompt` must cover `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glx_learn(
    h: *mut Instance,
    prompt: *const u8,
    len: usize,
    now: f64,
) -> i32 {
    let i = unsafe { instance(h) };
    let Some(prompt) = (unsafe { text(prompt, len) }) else {
        return -2;
    };
    i.engine.learn(prompt, now);
    0
}

/// Records that `suffix` was accepted after `prefix`. Returns 0, or -2 for invalid UTF-8.
///
/// # Safety
/// `h` must be a live engine; the pointers must cover their lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glx_accept(
    h: *mut Instance,
    prefix: *const u8,
    prefix_len: usize,
    suffix: *const u8,
    suffix_len: usize,
    now: f64,
) -> i32 {
    let i = unsafe { instance(h) };
    let (Some(prefix), Some(suffix)) = (unsafe { text(prefix, prefix_len) }, unsafe {
        text(suffix, suffix_len)
    }) else {
        return -2;
    };
    i.engine.accept(prefix, suffix, now);
    0
}

/// Serializes the learned state (`GLXS`) into the output buffer; returns its length.
///
/// # Safety
/// `h` must be a live engine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glx_save_state(h: *mut Instance, now: f64) -> i32 {
    let i = unsafe { instance(h) };
    i.out = encode_state(&mut i.engine, now);
    i.out.len() as i32
}

/// Replaces the learned state with a `GLXS` file. Returns 0, or -3 when the
/// file is malformed or of another version (the state is then unchanged).
///
/// # Safety
/// `h` must be a live engine; `state` must cover `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glx_load_state(h: *mut Instance, state: *const u8, len: usize) -> i32 {
    let i = unsafe { instance(h) };
    match decode_state(&mut i.engine, unsafe { bytes(state, len) }) {
        Ok(()) => 0,
        Err(_) => -3,
    }
}

/// Forgets everything learned from the person; the prior stays.
///
/// # Safety
/// `h` must be a live engine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glx_reset(h: *mut Instance) {
    unsafe { instance(h) }.engine.reset();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::encode_model;
    use crate::trie::CommonTrie;

    fn put(s: &[u8]) -> (*mut u8, usize) {
        let p = glx_alloc(s.len());
        unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), p, s.len()) };
        (p, s.len())
    }

    #[test]
    fn round_trip_through_the_abi() {
        let model = encode_model(&CommonTrie::new(vec![
            ("the".into(), 0.05),
            ("stable".into(), 1e-5),
            ("start".into(), 1e-5),
        ]));
        let (mp, ml) = put(&model);
        let h = unsafe { glx_new(mp, ml) };
        assert!(!h.is_null());
        unsafe { glx_free(mp, ml) };
        let (pp, pl) = put("please deploy the staging cluster".as_bytes());
        for _ in 0..3 {
            assert_eq!(unsafe { glx_learn(h, pp, pl, 1e12) }, 0);
        }
        let (bp, bl) = put("please deploy the ".as_bytes());
        let (xp, xl) = put("St".as_bytes());
        let n = unsafe { glx_lookup(h, bp, bl, xp, xl, 1e12) };
        assert!(n > 0);
        let suffix = unsafe { std::slice::from_raw_parts(glx_out_ptr(h), n as usize) };
        assert_eq!(suffix, b"aging");
        assert_eq!(unsafe { glx_source(h) }, 2);
        let len = unsafe { glx_save_state(h, 1e12) } as usize;
        let state = unsafe { std::slice::from_raw_parts(glx_out_ptr(h), len) }.to_vec();
        unsafe { glx_reset(h) };
        assert_eq!(unsafe { glx_lookup(h, bp, bl, xp, xl, 1e12) }, -1);
        let (sp, sl) = put(&state);
        assert_eq!(unsafe { glx_load_state(h, sp, sl) }, 0);
        assert_eq!(unsafe { glx_lookup(h, bp, bl, xp, xl, 1e12) }, n);
        assert_eq!(unsafe { glx_load_state(h, pp, pl) }, -3);
        for (p, l) in [(pp, pl), (bp, bl), (xp, xl), (sp, sl)] {
            unsafe { glx_free(p, l) };
        }
        unsafe { glx_drop(h) };
    }
}
