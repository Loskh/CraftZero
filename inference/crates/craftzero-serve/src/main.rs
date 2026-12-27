mod logger;
mod overlay;
use craftzero_engine::protocol;
mod server;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use clap::Parser;
use craftzero_core::{RULES_VERSION, SolverDiskCache};
use craftzero_data::RaphaelCatalog;
use craftzero_nn::{NeuralBackend, SafetensorsMlp};
use craftzero_search::InferenceEngine;

use crate::logger::JsonlLogger;
use crate::protocol::{HealthModelInfo, HealthServerInfo};
use crate::server::{AppState, build_router};

#[derive(Parser, Debug)]
#[command(name = "craftzero-serve", version, about = "CraftZero Rust Inference Server (v1)")]
struct Args {
    /// Listen host address
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Listen TCP port
    #[arg(long, default_value_t = 8765)]
    port: u16,

    /// Path to model weights (.safetensors). Auto-discovers adjacent to executable or cwd.
    #[arg(long)]
    model: Option<PathBuf>,

    /// Path to external raphael_catalog.json override. Defaults to embedded gzip catalog.
    #[arg(long)]
    catalog: Option<PathBuf>,

    /// Default MCTS simulation budget per turn
    #[arg(long, default_value_t = 512)]
    sims: usize,

    /// Worker threads for Raphael PersistentSolver precomputation (0 = all cores)
    #[arg(long, default_value_t = 0)]
    threads: usize,

    /// Directory for persistent solver precomputation cache (defaults to <exe_dir>/cache/solver)
    #[arg(long)]
    cache_dir: Option<PathBuf>,

    /// Maximum persistent solver cache size in MB (LRU eviction by access time)
    #[arg(long, default_value_t = 2048)]
    cache_max_mb: u64,

    /// Disable persistent solver disk cache completely
    #[arg(long)]
    no_cache: bool,

    /// Directory for daily JSONL advice logs
    #[arg(long, default_value = "logs/serve")]
    log_dir: PathBuf,

    /// Disable JSONL logging completely
    #[arg(long)]
    no_log: bool,

    /// Optional directory override for ACT overlay static files (defaults to embedded assets)
    #[arg(long)]
    overlay_dir: Option<PathBuf>,
}

fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(PathBuf::from))
}

fn resolve_model_path(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if !p.is_file() {
            bail!("model file not found: '{}'", p.display());
        }
        return Ok(p);
    }
    let mut candidates = Vec::new();
    if let Some(dir) = exe_dir() {
        candidates.push(dir.join("exit44_soup.safetensors"));
    }
    candidates.push(PathBuf::from("exit44_soup.safetensors"));
    candidates.push(PathBuf::from("runs/v4/exit44_soup/exit44_soup.safetensors"));
    for c in &candidates {
        if c.is_file() {
            return Ok(c.clone());
        }
    }
    bail!(
        "could not locate exit44_soup.safetensors (checked {:?}); pass --model <path>",
        candidates
    );
}

fn load_catalog(explicit: Option<PathBuf>) -> Result<(RaphaelCatalog, String)> {
    if let Some(p) = explicit {
        let cat = RaphaelCatalog::load_from_path(&p)
            .map_err(|e| anyhow::anyhow!("failed to load catalog '{}': {e}", p.display()))?;
        return Ok((cat, format!("file:{}", p.display())));
    }
    if let Some(dir) = exe_dir() {
        let sidecar = dir.join("raphael_catalog.json");
        if sidecar.is_file() {
            let cat = RaphaelCatalog::load_from_path(&sidecar)
                .map_err(|e| anyhow::anyhow!("failed to load '{}': {e}", sidecar.display()))?;
            return Ok((cat, format!("file:{}", sidecar.display())));
        }
    }
    let cat = RaphaelCatalog::load_embedded()
        .map_err(|e| anyhow::anyhow!("failed to load embedded gzip catalog: {e}"))?;
    Ok((cat, "embedded:gzip".to_string()))
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let model_path = resolve_model_path(args.model)?;
    let (catalog, catalog_source) = load_catalog(args.catalog)?;
    let catalog_recipes = catalog.recipes.len();

    let mlp = SafetensorsMlp::load(&model_path)
        .with_context(|| format!("failed to load model '{}'", model_path.display()))?;
    let mi = mlp.model_info().clone();
    let backend: Arc<dyn NeuralBackend> = Arc::new(mlp);

    let disk_cache = if args.no_cache {
        None
    } else {
        let dir = args.cache_dir.unwrap_or_else(|| {
            exe_dir().map_or_else(|| PathBuf::from("cache/solver"), |d| d.join("cache/solver"))
        });
        Some(Arc::new(
            SolverDiskCache::new(dir, args.cache_max_mb).with_async_write(true),
        ))
    };
    let disk_cache_enabled = disk_cache.is_some();
    let cache_dir_str = disk_cache
        .as_ref()
        .map(|c| c.dir.to_string_lossy().into_owned());

    let engine = InferenceEngine::new_with_cache(
        Arc::clone(&backend),
        args.sims,
        args.threads,
        disk_cache,
    );
    let logger = JsonlLogger::new((!args.no_log).then_some(args.log_dir));

    let health_model = HealthModelInfo {
        name: mi.model_name.clone(),
        epoch: None,
        sha256: mi.sha256.clone(),
        encoder: mi.encoder.clone(),
        input_dim: mi.input_dim,
        num_actions: mi.num_actions,
        value_mode: "decomposed",
        schema_version: mi.schema.clone(),
        backend: mi.backend.clone(),
    };
    let health_server = HealthServerInfo {
        rules_version: RULES_VERSION.to_string(),
        default_sims: args.sims,
        oracle_threads: args.threads,
        target_step_penalty: mi.step_penalty,
        catalog_recipes,
        catalog_source: catalog_source.clone(),
        disk_cache_enabled,
        cache_dir: cache_dir_str.clone(),
    };

    let overlay_dir = overlay::resolve_overlay_dir(args.overlay_dir);
    let overlay_source = overlay_dir
        .as_ref()
        .map_or_else(|| "embedded".to_string(), |d| format!("dir:{}", d.display()));

    let state = Arc::new(AppState {
        engine: Mutex::new(engine),
        backend,
        catalog: Arc::new(catalog),
        logger,
        health_model,
        health_server,
        overlay_dir,
    });

    let addr: SocketAddr = format!("{}:{}", args.host, args.port)
        .parse()
        .context("invalid listen host:port")?;
    println!(
        "CraftZero Inference Server v1 listening on http://{addr}\n  model:   {} ({}, sha256={:.12}...)\n  catalog: {} ({catalog_recipes} recipes)\n  overlay: http://{addr}/overlay/ ({overlay_source})\n  cache:   {}\n  sims:    {} (oracle threads: {})",
        mi.model_name,
        mi.backend,
        mi.sha256,
        catalog_source,
        cache_dir_str.as_deref().unwrap_or("disabled"),
        args.sims,
        args.threads
    );

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed to bind {addr}"))?;
    let app = build_router(state);
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("server error")?;
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}
