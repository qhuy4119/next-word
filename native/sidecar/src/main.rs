use std::sync::Arc;

fn main() -> std::process::ExitCode {
    let stdin = std::io::stdin().lock();
    let stdout = Box::new(std::io::stdout());
    match next_word_sidecar::serve(
        stdin,
        stdout,
        Arc::new(next_word_sidecar::engine::open_predictor),
    ) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("next-word-sidecar: {error:#}");
            std::process::ExitCode::FAILURE
        }
    }
}
