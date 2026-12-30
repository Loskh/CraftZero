//! One PyTorch process per benchmark, shared across concurrent seed searches.
//! Only dense features and raw heads cross the pipes. States, RNG and masks stay in Rust.
use super::*;
use anyhow::{Context, ensure};
use craftzero_core::NUM_ACTIONS;
use craftzero_nn::{BatchOutput, ModelInfo};
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::Duration;

#[derive(Debug, clap::Args)]
pub(super) struct Options {
    /// Use this Python interpreter to run a persistent CUDA/ROCm worker.
    #[arg(long)]
    gpu_python: Option<PathBuf>,
    #[arg(long, default_value = "scripts/torch_bench_worker.py")]
    gpu_worker: PathBuf,
    /// Replay one CUDA/ROCm graph per power-of-two input size.
    #[arg(long)]
    gpu_graphs: bool,
    /// Approximate MiB per process for exact CPU neural batch reuse (0 disables).
    #[arg(long, default_value_t = 0)]
    nn_cache_mb: usize,
    /// Target rows for coalescing. A single larger leaf batch is never split.
    #[arg(long, default_value_t = 256)]
    gpu_rows: usize,
    /// Extra time to wait for requests. Zero drains only already queued requests.
    #[arg(long, default_value_t = 0)]
    gpu_wait_us: u64,
    /// Also run CPU inference on the first N requests to report head differences.
    #[arg(long, default_value_t = 0)]
    check_requests: u64,
    /// Limit solver parallelism independently from the number of concurrent games.
    #[arg(long)]
    pub solver_threads: Option<usize>,
    /// Size cap in MiB for the solver disk cache (0 means unlimited).
    #[arg(long, default_value_t = 512)]
    pub cache_mb: u64,
    /// Per-process neural statistics, including aggregate time spent by callers.
    #[arg(long)]
    profile: bool,
}

const COLS: usize = NUM_ACTIONS + 3;
const MAX_ROWS: usize = 8192;
struct Request {
    features: Vec<f32>,
    reply: mpsc::SyncSender<BatchOutput>,
}

#[derive(Default)]
struct Stats {
    calls: AtomicU64,
    rows: AtomicU64,
    batches: AtomicU64,
    forward_us: AtomicU64,
    caller_us: AtomicU64,
    cached_rows: AtomicU64,
}

fn output(bytes: &[u8]) -> Result<BatchOutput> {
    ensure!(bytes.len().is_multiple_of(COLS * 4), "malformed output");
    let n = bytes.len() / (COLS * 4);
    let mut out = BatchOutput {
        policy_logits: Vec::with_capacity(n * NUM_ACTIONS),
        p_success: Vec::with_capacity(n),
        rem_steps: Vec::with_capacity(n),
        expected_quality_ratio: Vec::with_capacity(n),
    };
    for row in bytes.chunks_exact(COLS * 4) {
        let values: [f32; COLS] =
            std::array::from_fn(|i| f32::from_le_bytes(row[4 * i..4 * i + 4].try_into().unwrap()));
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite GPU response"
        );
        out.policy_logits.extend_from_slice(&values[..NUM_ACTIONS]);
        out.p_success.push(values[NUM_ACTIONS]);
        out.rem_steps.push(values[NUM_ACTIONS + 1]);
        out.expected_quality_ratio.push(values[NUM_ACTIONS + 2]);
    }
    Ok(out)
}

fn dispatch(
    rx: mpsc::Receiver<Request>,
    cols: usize,
    target: usize,
    wait: Duration,
    mut input: impl Write,
    mut reply: impl Read,
    stats: &Stats,
) -> Result<()> {
    let mut pending = None;
    let mut data = Vec::new();
    let mut wire = Vec::new();
    while let Some(first) = pending.take().or_else(|| rx.recv().ok()) {
        let mut rows = first.features.len() / cols;
        let mut batch = vec![first];
        let deadline = Instant::now() + wait;
        while rows < target {
            let next = if wait.is_zero() {
                rx.try_recv().ok()
            } else {
                rx.recv_timeout(deadline.saturating_duration_since(Instant::now()))
                    .ok()
            };
            let Some(r) = next else { break };
            let n = r.features.len() / cols;
            if rows + n > target {
                pending = Some(r);
                break;
            }
            batch.push(r);
            rows += n;
        }
        ensure!((1..=MAX_ROWS).contains(&rows), "invalid GPU request");
        let start = Instant::now();
        wire.clear();
        wire.extend_from_slice(&(rows as u32).to_le_bytes());
        for r in &batch {
            for v in &r.features {
                wire.extend_from_slice(&v.to_le_bytes());
            }
        }
        input.write_all(&wire)?;
        input.flush()?;
        let mut hdr = [0; 4];
        reply.read_exact(&mut hdr)?;
        ensure!(
            u32::from_le_bytes(hdr) as usize == rows,
            "GPU response length mismatch"
        );
        data.resize(rows * COLS * 4, 0);
        reply.read_exact(&mut data)?;
        stats.batches.fetch_add(1, Ordering::Relaxed);
        stats
            .forward_us
            .fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
        let mut offset = 0;
        for r in batch {
            let end = offset + r.features.len() / cols * COLS * 4;
            let _ = r.reply.send(output(&data[offset..end])?);
            offset = end;
        }
    }
    Ok(())
}

struct Gpu {
    child: std::process::Child,
    sender: Option<mpsc::Sender<Request>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Gpu {
    fn drop(&mut self) {
        drop(self.sender.take());
        if std::thread::panicking() {
            let _ = self.child.kill();
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        let _ = self.child.wait();
    }
}

fn start(
    path: &Path,
    python: &Path,
    info: &ModelInfo,
    cfg: &Options,
    stats: Arc<Stats>,
) -> Result<Gpu> {
    ensure!(
        (1..=MAX_ROWS).contains(&cfg.gpu_rows) && cfg.gpu_wait_us <= 100_000,
        "invalid GPU queue limits"
    );
    let mut process = Command::new(python);
    process
        .args(["-B", "-u"])
        .arg(&cfg.gpu_worker)
        .arg(path)
        .arg(&info.sha256);
    if cfg.gpu_graphs {
        process.arg("--graphs");
    }
    let mut child = process
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .context("starting the GPU worker")?;
    let input = child.stdin.take().unwrap();
    let mut pipe = child.stdout.take().unwrap();
    let mut header = [0; 8];
    if pipe.read_exact(&mut header).is_err() || header != *b"CZGPU01\n" {
        let _ = child.kill();
        let _ = child.wait();
        anyhow::bail!("GPU worker initialization failed. Check PyTorch and ROCm/CUDA.");
    }
    let (sender, rx) = mpsc::channel();
    let cols = info.input_dim;
    let limit = cfg.gpu_rows;
    let wait = Duration::from_micros(cfg.gpu_wait_us);
    let thread = std::thread::spawn(move || {
        if let Err(e) = dispatch(rx, cols, limit, wait, input, pipe, &stats) {
            eprintln!("GPU inference failed: {e}");
        }
    });
    Ok(Gpu {
        child,
        sender: Some(sender),
        thread: Some(thread),
    })
}

// CPU GEMV and GEMM may round differently. Preserve the entire batch, including
// row order and exact float bits. No state, RNG, solver result or move is cached.
struct Entry {
    input: Box<[f32]>,
    result: Arc<OnceLock<BatchOutput>>,
}

struct BatchCache {
    slots: Vec<Mutex<Option<Entry>>>,
}

impl BatchCache {
    const MAX_BATCH: usize = 8;

    fn new(mib: usize, width: usize) -> Self {
        let bytes = (width + COLS) * 4 * Self::MAX_BATCH + 256;
        let count = mib * 1024 * 1024 / bytes;
        Self {
            slots: (0..count).map(|_| Mutex::new(None)).collect(),
        }
    }

    fn get(&self, x: &[f32], compute: impl FnOnce() -> BatchOutput) -> BatchOutput {
        // Slot selection is only a hint. Collisions evict, never substitute.
        let mut key = x.len() as u64;
        for v in x {
            key = (key ^ u64::from(v.to_bits())).wrapping_mul(0x9e3779b97f4a7c15);
        }
        let result = {
            let mut slot = self.slots[((key ^ (key >> 32)) as usize) % self.slots.len()]
                .lock()
                .unwrap();
            let hit = slot.as_ref().is_some_and(|e| {
                e.input.len() == x.len()
                    && e.input
                        .iter()
                        .zip(x)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
            });
            if !hit {
                *slot = Some(Entry {
                    input: x.into(),
                    result: Arc::default(),
                });
            }
            slot.as_ref().unwrap().result.clone()
        };
        // Concurrent seeds may reach the same opening together. Wait without
        // holding the slot lock, so unrelated batches can still run.
        result.get_or_init(compute).clone()
    }
}

struct Backend {
    info: ModelInfo,
    cpu: SafetensorsMlp,
    gpu: Option<Gpu>,
    stats: Arc<Stats>,
    checks: u64,
    cache: Option<BatchCache>,
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f32::max)
}

impl NeuralBackend for Backend {
    fn model_info(&self) -> &ModelInfo {
        &self.info
    }
    fn forward_batch(&self, x: &[f32], n: usize) -> BatchOutput {
        assert_eq!(x.len(), self.info.input_dim * n);
        if n == 0 {
            return output(&[]).unwrap();
        }
        let t = Instant::now();
        let id = self.stats.calls.fetch_add(1, Ordering::Relaxed);
        self.stats.rows.fetch_add(n as u64, Ordering::Relaxed);
        let result = if let Some(gpu) = &self.gpu {
            let (reply, rx) = mpsc::sync_channel(1);
            gpu.sender
                .as_ref()
                .unwrap()
                .send(Request {
                    features: x.to_vec(),
                    reply,
                })
                .expect("GPU worker unavailable");
            let out = rx
                .recv_timeout(Duration::from_secs(120))
                .expect("GPU worker failed or stalled");
            if id < self.checks {
                let cpu = self.cpu.forward_batch(x, n);
                eprintln!(
                    "CZ_CHECK request={id} rows={n} logits={} success={} steps={} quality={}",
                    max_diff(&cpu.policy_logits, &out.policy_logits),
                    max_diff(&cpu.p_success, &out.p_success),
                    max_diff(&cpu.rem_steps, &out.rem_steps),
                    max_diff(&cpu.expected_quality_ratio, &out.expected_quality_ratio)
                );
            }
            out
        } else {
            let compute = || {
                self.stats.batches.fetch_add(1, Ordering::Relaxed);
                self.cpu.forward_batch(x, n)
            };
            if let Some(cache) = &self.cache
                && n <= BatchCache::MAX_BATCH
            {
                let mut hit = true;
                let out = cache.get(x, || {
                    hit = false;
                    compute()
                });
                if hit {
                    self.stats
                        .cached_rows
                        .fetch_add(n as u64, Ordering::Relaxed);
                }
                out
            } else {
                compute()
            }
        };
        self.stats
            .caller_us
            .fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        result
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        let s = &self.stats;
        let get = |a: &AtomicU64| a.load(Ordering::Relaxed);
        eprintln!(
            "CZ_NN backend={} calls={} batches={} rows={} caller_us={} gpu_pipe_us={} cached_rows={}",
            self.info.backend,
            get(&s.calls),
            get(&s.batches),
            get(&s.rows),
            get(&s.caller_us),
            get(&s.forward_us),
            get(&s.cached_rows)
        );
    }
}

pub(super) fn load(path: &Path, cfg: &Options) -> Result<Box<dyn NeuralBackend>> {
    ensure!(cfg.solver_threads != Some(0), "invalid solver limits");
    ensure!(
        cfg.nn_cache_mb <= 4096 && (cfg.nn_cache_mb == 0 || cfg.gpu_python.is_none()),
        "CPU neural cache requires a CPU backend and at most 4096 MiB"
    );
    ensure!(
        !cfg.gpu_graphs || cfg.gpu_python.is_some(),
        "GPU graphs require --gpu-python"
    );
    let cpu = SafetensorsMlp::load(path)?;
    let mut info = cpu.model_info().clone();
    let stats = Arc::new(Stats::default());
    let gpu = if let Some(python) = &cfg.gpu_python {
        let worker = start(path, python, &info, cfg, stats.clone())?;
        info.backend = "torch-gpu-fp32".into();
        Some(worker)
    } else {
        ensure!(
            cfg.check_requests == 0,
            "--check-requests requires --gpu-python"
        );
        if !cfg.profile && cfg.nn_cache_mb == 0 {
            return Ok(Box::new(cpu));
        }
        None
    };
    Ok(Box::new(Backend {
        cache: (cfg.nn_cache_mb > 0).then(|| BatchCache::new(cfg.nn_cache_mb, info.input_dim)),
        info,
        cpu,
        gpu,
        stats,
        checks: cfg.check_requests,
    }))
}

impl Options {
    pub(super) fn timing(
        &self,
        index: usize,
        prep_ms: f64,
        opening_ms: f64,
        games_s: f64,
        hit: bool,
    ) {
        if self.profile {
            println!(
                "CZ_CASE index={index} prep_ms={prep_ms:.3} opening_ms={opening_ms:.3} games_s={games_s:.6} cache_hit={hit}"
            );
            std::io::stdout().flush().expect("benchmark timing output");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_batch_cache_checks_collisions_and_signed_zero() {
        let cache = BatchCache {
            slots: vec![Mutex::new(None)],
        };
        let calls = AtomicU64::new(0);
        for input in [
            &[0., 1.][..],
            &[0., 1.],
            &[-0., 1.],
            &[1., -0.],
            &[1.],
            &[1.],
        ] {
            let out = cache.get(input, || {
                calls.fetch_add(1, Ordering::Relaxed);
                let mut out = output(&[]).unwrap();
                out.policy_logits.extend_from_slice(input);
                out
            });
            assert_eq!(out.policy_logits.len(), input.len());
            for (x, y) in input.iter().zip(out.policy_logits) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
        assert_eq!(calls.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn concurrent_requests_only_compute_once() {
        let cache = BatchCache::new(1, 128);
        let calls = AtomicU64::new(0);
        let barrier = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    barrier.wait();
                    cache.get(&[1.; 128], || {
                        calls.fetch_add(1, Ordering::Relaxed);
                        output(&[]).unwrap()
                    });
                });
            }
        });
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn coalesces_requests_and_preserves_overflow_and_head_order() {
        let (tx, rx) = mpsc::channel();
        let mut receivers = Vec::new();
        for features in [vec![1.], vec![2.], vec![3., 4.]] {
            let (reply, receive) = mpsc::sync_channel(1);
            tx.send(Request { features, reply }).unwrap();
            receivers.push(receive);
        }
        drop(tx);
        let stats = Stats::default();
        let mut responses = Vec::new();
        let mut expected = Vec::new();
        for start in [1, 3] {
            responses.extend(2u32.to_le_bytes());
            expected.extend(2u32.to_le_bytes());
            for id in start..start + 2 {
                expected.extend((id as f32).to_le_bytes());
                for j in 0..COLS {
                    responses.extend(((100 * id + j) as f32).to_le_bytes());
                }
            }
        }
        let mut written = Vec::new();
        dispatch(
            rx,
            1,
            3,
            Duration::ZERO,
            &mut written,
            &responses[..],
            &stats,
        )
        .unwrap();
        assert_eq!(written, expected);
        assert_eq!(stats.batches.load(Ordering::Relaxed), 2);
        assert_eq!(receivers[0].recv().unwrap().policy_logits[0], 100.);
        assert_eq!(receivers[1].recv().unwrap().p_success, vec![238.]);
        let last = receivers[2].recv().unwrap();
        assert_eq!(last.rem_steps, vec![339., 439.]);
        assert_eq!(last.expected_quality_ratio, vec![340., 440.]);
    }

    #[test]
    fn solver_limits_allow_unlimited_cache_but_not_zero_threads() {
        let mut cfg = Options {
            gpu_python: None,
            gpu_worker: PathBuf::new(),
            gpu_graphs: false,
            nn_cache_mb: 0,
            gpu_rows: 256,
            gpu_wait_us: 0,
            check_requests: 0,
            solver_threads: None,
            cache_mb: 0,
            profile: false,
        };
        // The model path is missing, so loading fails only after the limit checks.
        let error = |cfg: &Options| load(Path::new(""), cfg).err().unwrap().to_string();
        assert_ne!(error(&cfg), "invalid solver limits");
        cfg.solver_threads = Some(0);
        assert_eq!(error(&cfg), "invalid solver limits");
    }

    #[test]
    fn rejects_corrupt_responses() {
        assert!(output(&[1]).is_err());
        assert!(output(&f32::NAN.to_le_bytes().repeat(COLS)).is_err());
        let (tx, rx) = mpsc::channel();
        let (reply, _receive) = mpsc::sync_channel(1);
        tx.send(Request {
            features: vec![1.],
            reply,
        })
        .unwrap();
        drop(tx);
        assert!(
            dispatch(
                rx,
                1,
                1,
                Duration::ZERO,
                Vec::new(),
                &2u32.to_le_bytes()[..],
                &Stats::default()
            )
            .is_err()
        );
    }
}
