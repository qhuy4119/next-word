/// Nearest-rank percentile of `values` (sorted in place).
pub fn percentile(values: &mut [f64], p: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.sort_by(f64::total_cmp);
    let rank = ((p / 100.0) * values.len() as f64).ceil() as usize;
    values[rank.clamp(1, values.len()) - 1]
}

pub fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

/// `p50 / p95 / p99 (mean)` of `values`.
pub fn spread(values: &[f64], digits: usize) -> String {
    let mut v = values.to_vec();
    format!(
        "{:.d$} / {:.d$} / {:.d$} (mean {:.d$})",
        percentile(&mut v, 50.0),
        percentile(&mut v, 95.0),
        percentile(&mut v, 99.0),
        mean(values),
        d = digits
    )
}
