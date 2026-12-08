//! The bundled prior model must be exactly what the builder produces from the
//! word list the JavaScript dictionary ships, so both start from the same prior.

use ghost_lexicon::dict::{Dictionary, Policy};
use ghost_lexicon::format::{decode_model, encode_model};

#[test]
fn bundled_model_matches_the_word_list() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../src/dictionary/common-en.json"
    );
    let raw: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let dict = Dictionary::from_common_entries(
        raw.as_array()
            .unwrap()
            .iter()
            .map(|e| (e[0].as_str().unwrap(), e[1].as_f64().unwrap())),
        Policy::default(),
    );
    let bundled = include_bytes!("../model/common-en.glxm");
    assert!(
        encode_model(dict.common()) == bundled,
        "model/common-en.glxm is stale: run lexicon-build-model ../../src/dictionary/common-en.json model/common-en.glxm"
    );
    assert_eq!(decode_model(bundled).unwrap().len(), dict.common().len());
}
