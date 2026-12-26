use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use chrono::Local;
use serde_json::Value;

pub struct JsonlLogger {
    dir: Option<PathBuf>,
    lock: Mutex<()>,
}

impl JsonlLogger {
    #[must_use]
    pub fn new(dir: Option<PathBuf>) -> Self {
        Self {
            dir,
            lock: Mutex::new(()),
        }
    }

    #[inline]
    #[must_use]
    pub const fn enabled(&self) -> bool {
        self.dir.is_some()
    }

    pub fn write(&self, record: &Value) {
        let Some(dir) = self.dir.as_deref() else {
            return;
        };
        let now = Local::now();
        let file_path = dir.join(format!("{}.jsonl", now.format("%Y-%m-%d")));
        let Ok(line) = serde_json::to_string(record) else {
            return;
        };
        let _guard = self.lock.lock().unwrap();
        if let Err(err) = append_line(&file_path, &line) {
            eprintln!("WARN: failed to write JSONL log '{}': {err}", file_path.display());
        }
    }
}

fn append_line(path: &Path, line: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(f, "{line}")?;
    Ok(())
}
