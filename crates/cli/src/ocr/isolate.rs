//! Optional fault containment. Only the child parses documents or loads native
//! libraries. A lost child fails its current job. Never replay a partial stream.
use super::{emit, validate_id, Job, Options};
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_json::Value;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::time::{Duration, Instant};
use tempfile::TempDir;

#[derive(Default)]
pub(super) struct Slot(Option<Worker>);

#[derive(Deserialize)]
struct Header {
    id: String,
    event: String,
}

struct Worker {
    child: Child,
    input: SyncSender<Vec<u8>>,
    output: Receiver<(Header, Vec<u8>)>,
    // Only the parent publishes completed reports. A timeout drops the
    // staging directory, including any partially written page or evidence.
    staging: Option<TempDir>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Worker {
    fn start(opts: &Options) -> Result<Self> {
        let mut cmd = Command::new(std::env::current_exe()?);
        cmd.args(["ocr", "--stdin", "--jobs", "1"]);
        for (key, value) in [
            ("--threads", (opts.threads / opts.jobs).to_string()),
            ("--dpi", opts.dpi.to_string()),
            ("--page-timeout", opts.page_timeout.to_string()),
            ("--max-pages", opts.max_pages.to_string()),
            ("--max-mib", opts.max_mib.to_string()),
            ("--review-below", opts.review_below.to_string()),
            ("--diffusion-retries", opts.diffusion_retries.to_string()),
        ] {
            cmd.arg(key).arg(value);
        }
        for (key, enabled) in [
            ("--tiny", opts.tiny),
            ("--row-order", opts.row_order),
            ("--stream-lines", opts.stream_lines),
            ("--stream-only", opts.stream_only),
            ("--force-ocr", opts.force_ocr),
            ("--no-formula", opts.no_formula),
            ("--keep-headers", opts.keep_headers),
        ] {
            if enabled {
                cmd.arg(key);
            }
        }
        let staging = if opts.stream_only {
            None
        } else {
            fs::create_dir_all(&opts.output_dir)?;
            let dir = tempfile::Builder::new()
                .prefix(".worker-")
                .tempdir_in(&opts.output_dir)?;
            cmd.arg("--output-dir").arg(dir.path());
            Some(dir)
        };
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
        }
        let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
        let mut stdin = child.stdin.take().context("missing child stdin")?;
        let mut stdout = BufReader::new(child.stdout.take().context("missing child stdout")?);
        let (input, requests) = mpsc::sync_channel::<Vec<u8>>(1);
        let (events, output) = mpsc::sync_channel(1);
        let worker = Self {
            child,
            input,
            output,
            staging,
        };
        // Both pipe directions stay off the watchdog thread, even during
        // model initialization. Bound buffered events when stdout is slow.
        std::thread::Builder::new()
            .name("ocr-pipe".into())
            .spawn(move || {
                for bytes in requests {
                    if stdin.write_all(&bytes).and_then(|_| stdin.flush()).is_err() {
                        return;
                    }
                    loop {
                        let mut line = Vec::new();
                        if stdout
                            .by_ref()
                            .take(16 << 20)
                            .read_until(b'\n', &mut line)
                            .is_err()
                            || !line.ends_with(b"\n")
                        {
                            return;
                        }
                        let Ok(header) = serde_json::from_slice::<Header>(&line) else {
                            return;
                        };
                        let terminal = matches!(header.event.as_str(), "done" | "error");
                        if events.send((header, line)).is_err() {
                            return;
                        }
                        if terminal {
                            break;
                        }
                    }
                }
            })?;
        Ok(worker)
    }

    fn read_job(&mut self, id: &str, request: Vec<u8>, seconds: u32) -> Result<Value> {
        self.input
            .try_send(request)
            .map_err(|_| anyhow::anyhow!("worker unavailable"))?;
        let budget = Duration::from_secs(seconds.into());
        let mut deadline = Instant::now() + budget;
        loop {
            let remaining = deadline.checked_duration_since(Instant::now());
            let (header, line) = match self.output.recv_timeout(remaining.unwrap_or_default()) {
                Ok(event) if remaining.is_some() => event,
                Err(RecvTimeoutError::Disconnected) => {
                    bail!("isolated worker exited or broke its stream before completion")
                }
                _ => bail!("isolated worker exceeded {seconds} s page timeout"),
            };
            ensure!(header.id == id, "isolated worker returned a mismatched id");
            let page = match header.event.as_str() {
                "error" | "done" => return Ok(serde_json::from_slice(&line)?),
                "start" | "line" => false,
                "page" => true,
                _ => bail!("invalid worker event"),
            };
            let before = Instant::now();
            // Relay the complete NDJSON record without reparsing scores or coordinates.
            {
                let mut out = std::io::stdout().lock();
                out.write_all(&line)?;
                out.flush()?;
            }
            // Consumer backpressure should not consume the inference budget.
            if page {
                deadline = Instant::now() + budget;
            } else {
                deadline += before.elapsed();
            }
        }
    }
}

impl Slot {
    pub(super) fn process(&mut self, job: &Job, opts: &Options) -> Result<usize> {
        validate_id(&job.id)?;
        let dest = opts.output_dir.join(&job.id);
        if !opts.stream_only {
            ensure!(!dest.try_exists()?, "output exists: {}", dest.display());
        }
        let mut request = serde_json::to_vec(job)?;
        request.push(b'\n');
        ensure!(request.len() <= 16384, "worker request exceeds 16 KiB");
        if let Some(worker) = &mut self.0 {
            if worker.child.try_wait()?.is_some() {
                self.0 = None;
            }
        }
        let mut worker = match self.0.take() {
            Some(worker) => worker,
            None => Worker::start(opts)?,
        };
        // Any transport failure here drops and reaps the worker immediately.
        let mut event = worker.read_job(&job.id, request, opts.page_timeout)?;
        if event["event"] == "error" {
            self.0 = Some(worker);
            bail!("{}", event["error"].as_str().unwrap_or("worker error"));
        }
        let reviews = event["review_count"]
            .as_u64()
            .context("missing review count")?;
        if let Some(dir) = &worker.staging {
            ensure!(!dest.try_exists()?, "output exists: {}", dest.display());
            fs::rename(dir.path().join(&job.id), &dest)?;
            event["output_dir"] = serde_json::to_value(&dest)?;
        }
        self.0 = Some(worker);
        emit(event)?;
        Ok(reviews as usize)
    }
}
