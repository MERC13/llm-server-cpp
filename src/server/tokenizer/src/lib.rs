//! Lets C++ use Hugging Face's tokenizer. Results and error messages go to a callback, which copies
//! them, so no memory has to be freed by the other language.

use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::{ptr, slice, str};

use tokenizers::Tokenizer;

type Receive = extern "C" fn(context: *mut c_void, data: *const c_void, bytes: usize);
type Error = Box<dyn std::error::Error + Send + Sync>;

/// Runs `work` and passes on its error, if any. A panic must not reach C++, so it becomes an error too.
fn attempt<T>(receive: Receive, context: *mut c_void, work: impl FnOnce() -> Result<T, Error>) -> Option<T> {
    let result = catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|_| Err("the tokenizer library failed".into()));
    result
        .map_err(|error| {
            let text = error.to_string();
            receive(context, text.as_ptr().cast(), text.len());
        })
        .ok()
}

/// Reads the contents of a tokenizer.json. Returns null after an error.
///
/// # Safety
/// `json` must point to `size` bytes.
#[no_mangle]
pub unsafe extern "C" fn llm_tokenizer_load(
    json: *const u8,
    size: usize,
    receive: Receive,
    context: *mut c_void,
) -> *mut Tokenizer {
    let json = slice::from_raw_parts(json, size);
    let loaded = attempt(receive, context, || {
        let mut tokenizer = Tokenizer::from_bytes(json)?;
        // Text that looks like a special token stays text, so a message can't pretend to end early.
        tokenizer.set_encode_special_tokens(true);
        Ok(tokenizer)
    });
    loaded.map_or(ptr::null_mut(), |tokenizer| Box::into_raw(Box::new(tokenizer)))
}

/// # Safety
/// `tokenizer` must come from `llm_tokenizer_load` and not be used again.
#[no_mangle]
pub unsafe extern "C" fn llm_tokenizer_free(tokenizer: *mut Tokenizer) {
    drop(Box::from_raw(tokenizer));
}

/// Passes on the text's tokens as 32-bit numbers. Returns false after an error.
///
/// # Safety
/// `tokenizer` must be loaded, and `text` must point to `size` bytes.
#[no_mangle]
pub unsafe extern "C" fn llm_tokenizer_encode(
    tokenizer: *const Tokenizer,
    text: *const u8,
    size: usize,
    receive: Receive,
    context: *mut c_void,
) -> bool {
    let (tokenizer, text) = (&*tokenizer, slice::from_raw_parts(text, size));
    let encoding = attempt(receive, context, || tokenizer.encode_fast(str::from_utf8(text)?, false));
    encoding.is_some_and(|encoding| {
        let ids = encoding.get_ids();
        receive(context, ids.as_ptr().cast(), size_of_val(ids));
        true
    })
}

/// Passes on the text of the tokens, without the special ones. Returns false after an error.
///
/// # Safety
/// `tokenizer` must be loaded, and `ids` must point to `count` numbers.
#[no_mangle]
pub unsafe extern "C" fn llm_tokenizer_decode(
    tokenizer: *const Tokenizer,
    ids: *const u32,
    count: usize,
    receive: Receive,
    context: *mut c_void,
) -> bool {
    let (tokenizer, ids) = (&*tokenizer, slice::from_raw_parts(ids, count));
    attempt(receive, context, || tokenizer.decode(ids, true)).is_some_and(|text| {
        receive(context, text.as_ptr().cast(), text.len());
        true
    })
}

/// Returns the number of a token such as `<|im_end|>`, or -1 if there is none.
///
/// # Safety
/// `tokenizer` must be loaded, and `token` must point to `size` bytes.
#[no_mangle]
pub unsafe extern "C" fn llm_tokenizer_id(tokenizer: *const Tokenizer, token: *const u8, size: usize) -> i64 {
    let (tokenizer, token) = (&*tokenizer, slice::from_raw_parts(token, size));
    str::from_utf8(token).ok().and_then(|token| tokenizer.token_to_id(token)).map_or(-1, i64::from)
}

/// Returns the highest token number plus one.
///
/// # Safety
/// `tokenizer` must be loaded.
#[no_mangle]
pub unsafe extern "C" fn llm_tokenizer_size(tokenizer: *const Tokenizer) -> i64 {
    (*tokenizer).get_vocab(true).into_values().max().map_or(0, |id| i64::from(id) + 1)
}
