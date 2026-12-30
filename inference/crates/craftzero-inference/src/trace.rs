//! Replayable JSON Lines trace of `cz_advise_json` calls, one file per craft.
//!
//! The first line describes the engine:
//! `{"v":1,"client":..,"time":..,"model":..,"sha256":..,"abi":3,"options":{..}}`.
//! Each later line is one call in call order: `{"t":<ms>,"req":{..},"res":{..}}`, or `"err"`
//! instead of `"res"`. `req` and `res` hold only what changed since the previous request or
//! response of the file: objects are compared key by key and recursively, other values are
//! replaced whole, and the first call is written in full. Requests and responses never drop a
//! key, so merging the lines in order rebuilds the exact values. A new `craft_id` resets the
//! handle before its first call, so replaying a file on a new handle rebuilds the same state.

use std::{
    fs::{self, File, OpenOptions},
    io::{ErrorKind, Write},
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use serde_json::{Map, Value, json};

pub const FORMAT: u32 = 1;
pub const DEFAULT_KEEP: usize = 50;
pub const MAX_KEEP: usize = 1000;

pub struct Tracer {
    dir: PathBuf,
    keep: usize,
    client: String,
    file: Option<TraceFile>,
}

struct TraceFile {
    craft: Option<String>,
    out: Option<File>,
    start: Instant,
    request: Option<Value>,
    response: Option<Value>,
}

impl Tracer {
    #[must_use]
    pub fn new(dir: PathBuf, keep: usize, client: String) -> Self {
        Self {
            dir,
            keep: if keep == 0 {
                DEFAULT_KEEP
            } else {
                keep.min(MAX_KEEP)
            },
            client,
            file: None,
        }
    }

    /// Apply new settings. The open file survives only if the folder is unchanged.
    pub fn update(&mut self, next: Self) {
        let file = self.file.take().filter(|_| self.dir == next.dir);
        *self = Self { file, ..next };
    }

    /// True when `request` starts a new craft, so the caller must reset the handle first.
    /// A request that is not a JSON object stays in the current file.
    #[must_use]
    pub fn starts_craft(&self, request: &Value) -> bool {
        self.file
            .as_ref()
            .is_none_or(|f| request.is_object() && f.craft.as_deref() != craft_id(request))
    }

    /// Start the file for the craft of `request`. A folder that cannot be written loses
    /// the trace of this craft, never the advice.
    pub fn open(&mut self, request: &Value, engine: &Value) {
        let recipe = request
            .pointer("/recipe/recipe_id")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let now = SystemTime::now();
        let out = fs::create_dir_all(&self.dir).ok().and_then(|()| {
            prune(&self.dir, self.keep - 1);
            create(&self.dir, &format!("{}-{recipe}", stamp(now, true)))
        });
        let mut file = TraceFile {
            craft: craft_id(request).map(str::to_owned),
            out,
            start: Instant::now(),
            request: None,
            response: None,
        };
        let mut head = json!({ "v": FORMAT, "client": self.client, "time": stamp(now, false) });
        if let (Value::Object(head), Value::Object(engine)) = (&mut head, engine) {
            head.extend(engine.clone());
        }
        file.write(&head);
        self.file = Some(file);
    }

    /// Record one call. `response` is the returned JSON text.
    pub fn record(&mut self, request: Value, result: Result<&str, &str>) {
        let Some(file) = self.file.as_mut() else {
            return;
        };
        let mut line = Map::new();
        let ms = u64::try_from(file.start.elapsed().as_millis()).unwrap_or(u64::MAX);
        line.insert("t".into(), ms.into());
        line.insert("req".into(), changed(file.request.as_ref(), &request));
        file.request = Some(request);
        match result {
            Ok(text) => {
                let response = serde_json::from_str(text).unwrap_or_else(|_| text.into());
                line.insert("res".into(), changed(file.response.as_ref(), &response));
                file.response = Some(response);
            }
            Err(e) => {
                line.insert("err".into(), e.into());
            }
        }
        file.write(&Value::Object(line));
    }
}

impl TraceFile {
    // Each line goes straight to the OS, so a host crash keeps the calls before it.
    fn write(&mut self, line: &Value) {
        if let Some(out) = self.out.as_mut()
            && writeln!(out, "{line}").is_err()
        {
            self.out = None;
        }
    }
}

fn craft_id(request: &Value) -> Option<&str> {
    request.get("craft_id").and_then(Value::as_str)
}

fn changed(prev: Option<&Value>, next: &Value) -> Value {
    diff(prev, next).unwrap_or_else(|| Value::Object(Map::new()))
}

/// The part of `next` to merge into `prev`, or `None` when they are equal.
#[must_use]
pub fn diff(prev: Option<&Value>, next: &Value) -> Option<Value> {
    match (prev, next) {
        (Some(Value::Object(before)), Value::Object(after)) => {
            let out: Map<String, Value> = after
                .iter()
                .filter_map(|(k, v)| match before.get(k) {
                    Some(old) => diff(Some(old), v).map(|d| (k.clone(), d)),
                    None => Some((k.clone(), v.clone())),
                })
                .collect();
            (!out.is_empty()).then_some(Value::Object(out))
        }
        (Some(old), new) if old == new => None,
        (_, new) => Some(new.clone()),
    }
}

fn create(dir: &Path, stem: &str) -> Option<File> {
    for n in 0..10 {
        let name = if n == 0 {
            format!("{stem}.jsonl")
        } else {
            format!("{stem}-{n}.jsonl")
        };
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(dir.join(name))
        {
            Ok(file) => return Some(file),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(_) => return None,
        }
    }
    None
}

// Keep the newest `keep` trace files. Other files in the folder are left alone.
fn prune(dir: &Path, keep: usize) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut names: Vec<_> = entries
        .filter_map(Result::ok)
        .map(|e| e.file_name())
        .filter(|n| Path::new(n).extension().is_some_and(|e| e == "jsonl"))
        .collect();
    names.sort_unstable_by(|a, b| b.cmp(a));
    for name in names.into_iter().skip(keep) {
        let _ = fs::remove_file(dir.join(name));
    }
}

/// UTC time, `20261230-151200-123Z` for file names or `2026-12-30T15:12:00.123Z`.
fn stamp(now: SystemTime, compact: bool) -> String {
    let since = now.duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = i64::try_from(since.as_secs()).unwrap_or(0);
    let (y, m, d) = civil_from_days(secs.div_euclid(86_400));
    let s = secs.rem_euclid(86_400);
    let (hh, mm, ss, ms) = (s / 3600, s / 60 % 60, s % 60, since.subsec_millis());
    if compact {
        format!("{y:04}{m:02}{d:02}-{hh:02}{mm:02}{ss:02}-{ms:03}Z")
    } else {
        format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}.{ms:03}Z")
    }
}

// Howard Hinnant's days-to-civil conversion for the proleptic Gregorian calendar.
const fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (
        if m <= 2 {
            yoe + era * 400 + 1
        } else {
            yoe + era * 400
        },
        m,
        d,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_dates_and_stamps() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(20_819), (2027, 1, 1));
        assert_eq!(civil_from_days(11_016), (2000, 2, 29));
        let t = UNIX_EPOCH + std::time::Duration::from_millis(1_798_643_520_123);
        assert_eq!(stamp(t, true), "20261230-151200-123Z");
        assert_eq!(stamp(t, false), "2026-12-30T15:12:00.123Z");
    }

    #[test]
    fn diff_merges_back_to_the_next_value() {
        let a = json!({"s": {"step": 1, "cp": 500}, "r": {"id": 1}, "c": [1, 2], "h": null});
        let b = json!({"s": {"step": 2, "cp": 500}, "r": {"id": 1}, "c": [1, 2], "h": {"p": 0.5}});
        assert_eq!(
            diff(Some(&a), &b),
            Some(json!({"s": {"step": 2}, "h": {"p": 0.5}}))
        );
        assert_eq!(diff(Some(&b), &b), None);
        assert_eq!(diff(None, &a), Some(a.clone()));
        assert_eq!(
            diff(Some(&b), &a),
            Some(json!({"s": {"step": 1}, "h": null}))
        );
        let c = json!({"c": [1, 3]});
        assert_eq!(diff(Some(&json!({"c": [1, 2]})), &c), Some(c.clone()));
    }
}
