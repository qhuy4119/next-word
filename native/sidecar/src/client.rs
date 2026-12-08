//! A blocking client for the sidecar's pipes, for tests and benchmarks.

use std::io::BufReader;
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::Context as _;
use serde_json::{Value, json};

use crate::frame::{read_frame, write_frame};

pub struct Client {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl Client {
    /// Starts the sidecar binary at `program`.
    ///
    /// # Errors
    /// Fails when the process cannot start.
    pub fn spawn(program: &Path) -> anyhow::Result<Self> {
        let mut child = Command::new(program)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("start {}", program.display()))?;
        let stdin = child.stdin.take().context("no stdin")?;
        let stdout = BufReader::new(child.stdout.take().context("no stdout")?);
        Ok(Self {
            child,
            stdin: Some(stdin),
            stdout,
            next_id: 1,
        })
    }

    /// Sends `request` without waiting; returns the id it was given, if any.
    ///
    /// # Errors
    /// Fails when the pipe is closed.
    pub fn send(&mut self, mut request: Value, with_id: bool) -> anyhow::Result<Option<u64>> {
        let id = with_id.then(|| {
            let id = self.next_id;
            self.next_id += 1;
            request["id"] = json!(id);
            id
        });
        let stdin = self.stdin.as_mut().context("stdin closed")?;
        write_frame(stdin, &serde_json::to_vec(&request)?)?;
        Ok(id)
    }

    /// # Errors
    /// Fails when the process closed its output or wrote a malformed frame.
    pub fn receive(&mut self) -> anyhow::Result<Value> {
        let payload = read_frame(&mut self.stdout)?.context("sidecar closed its output")?;
        Ok(serde_json::from_slice(&payload)?)
    }

    /// Sends `request` and waits for the reply carrying its id; replies to
    /// earlier requests are dropped.
    ///
    /// # Errors
    /// Fails when the pipes break.
    pub fn call(&mut self, request: Value) -> anyhow::Result<Value> {
        let id = self.send(request, true)?;
        loop {
            let reply = self.receive()?;
            if reply["id"].as_u64() == id {
                return Ok(reply);
            }
        }
    }

    /// Opens `session` and waits until its model has loaded.
    ///
    /// # Errors
    /// Fails when the model fails to load or takes longer than `timeout`.
    pub fn open_ready(
        &mut self,
        session: &str,
        model_dir: &Path,
        state_dir: &Path,
        timeout: Duration,
    ) -> anyhow::Result<()> {
        let opened = self.call(json!({
            "op": "open", "session": session,
            "modelDir": model_dir, "stateDir": state_dir,
        }))?;
        anyhow::ensure!(opened["ok"] == true, "open failed: {opened}");
        let started = Instant::now();
        loop {
            let health = self.call(json!({ "op": "health" }))?;
            let state = health["sessions"][session]
                .as_str()
                .unwrap_or_default()
                .to_owned();
            if state == "ready" {
                return Ok(());
            }
            anyhow::ensure!(!state.starts_with("failed"), "model {state}");
            anyhow::ensure!(started.elapsed() < timeout, "model still {state}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Closes stdin and waits for the process to exit.
    ///
    /// # Errors
    /// Fails when waiting on the process fails.
    pub fn finish(mut self) -> anyhow::Result<std::process::ExitStatus> {
        drop(self.stdin.take());
        Ok(self.child.wait()?)
    }
}
