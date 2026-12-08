//! Requests as they arrive on stdin. Every request but `cancel` carries an
//! `id` its response echoes.

use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct Request {
    #[serde(default)]
    pub id: Option<u64>,
    #[serde(flatten)]
    pub op: Op,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "camelCase")]
pub enum Op {
    #[serde(rename_all = "camelCase")]
    Open {
        session: String,
        model_dir: String,
        state_dir: String,
    },
    #[serde(rename_all = "camelCase")]
    Complete {
        session: String,
        r#gen: u64,
        before: String,
        prefix: String,
        #[serde(default)]
        deadline_ms: Option<f64>,
    },
    Cancel {
        session: String,
        r#gen: u64,
    },
    Painted {
        session: String,
        before: String,
        prefix: String,
        suffix: String,
    },
    Feedback {
        session: String,
        before: String,
        prefix: String,
        suffix: String,
        accepted: bool,
    },
    Observe {
        session: String,
        prompt: String,
    },
    Warm {
        session: String,
        before: String,
    },
    Health,
    Close {
        session: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Request {
        serde_json::from_str(text).unwrap()
    }

    #[test]
    fn parses_every_op_of_the_protocol() {
        let open = parse(r#"{"id":1,"op":"open","session":"s","modelDir":"m","stateDir":"d"}"#);
        assert_eq!(open.id, Some(1));
        assert!(matches!(open.op, Op::Open { ref model_dir, .. } if model_dir == "m"));
        let complete = parse(
            r#"{"id":2,"op":"complete","session":"s","gen":17,"before":"b","prefix":"dep","deadlineMs":150}"#,
        );
        assert!(matches!(
            complete.op,
            Op::Complete { r#gen: 17, deadline_ms: Some(ms), .. } if (ms - 150.0).abs() < f64::EPSILON
        ));
        let cancel = parse(r#"{"op":"cancel","session":"s","gen":17}"#);
        assert_eq!(cancel.id, None);
        assert!(matches!(cancel.op, Op::Cancel { r#gen: 17, .. }));
        assert!(matches!(
            parse(
                r#"{"id":3,"op":"painted","session":"s","before":"","prefix":"de","suffix":"p"}"#
            )
            .op,
            Op::Painted { .. }
        ));
        assert!(matches!(
            parse(r#"{"id":4,"op":"feedback","session":"s","before":"","prefix":"de","suffix":"p","accepted":true}"#).op,
            Op::Feedback { accepted: true, .. }
        ));
        assert!(matches!(
            parse(r#"{"id":5,"op":"observe","session":"s","prompt":"p"}"#).op,
            Op::Observe { .. }
        ));
        assert!(matches!(
            parse(r#"{"id":6,"op":"warm","session":"s","before":"b"}"#).op,
            Op::Warm { .. }
        ));
        assert!(matches!(parse(r#"{"id":7,"op":"health"}"#).op, Op::Health));
        assert!(matches!(
            parse(r#"{"id":8,"op":"close","session":"s"}"#).op,
            Op::Close { .. }
        ));
    }

    #[test]
    fn rejects_unknown_ops_and_missing_fields() {
        assert!(serde_json::from_str::<Request>(r#"{"id":1,"op":"explode"}"#).is_err());
        assert!(
            serde_json::from_str::<Request>(r#"{"id":1,"op":"complete","session":"s"}"#).is_err()
        );
    }
}
