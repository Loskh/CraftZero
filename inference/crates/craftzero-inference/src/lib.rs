//! C ABI for trusted in-process callers. See include/craftzero.h for ownership rules.
mod options;
#[cfg(test)]
mod tests;
mod trace;
mod types;

use std::{
    ffi::{CStr, CString, c_char},
    panic::{AssertUnwindSafe, catch_unwind},
    path::Path,
    ptr,
    sync::{Arc, Mutex},
};

use craftzero_core::{RULES_VERSION, SolverDiskCache, build_resolved_context};
use craftzero_engine::{SERVE_MAX_STEPS, advise, protocol::AdviseRequest, response};
use craftzero_nn::{NeuralBackend, SafetensorsMlp};
use craftzero_search::InferenceEngine;
use options::CreateOptions;
use serde_json::{Value, json};
use types::{CzAdvice, CzRequest};

/// Version 2 adds `cz_create_json` and `cz_info_json`. Version 3 adds `cz_reset` and
/// `cz_trace`. Version 1 structs are unchanged.
pub const ABI_VERSION: u32 = 3;

pub struct Handle {
    engine: Mutex<InferenceEngine>,
    backend: Arc<dyn NeuralBackend>,
    info: Value,
    /// Model, ABI and portable create options, written at the top of each trace file.
    trace_engine: Value,
    trace: Mutex<Option<trace::Tracer>>,
    #[cfg(feature = "catalog")]
    catalog: Option<craftzero_data::RaphaelCatalog>,
}

impl Drop for Handle {
    fn drop(&mut self) {
        self.engine
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .reset();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn cz_abi_version() -> u32 {
    ABI_VERSION
}

// All returned strings are owned by this library, including error messages.
fn owned(text: String) -> *mut c_char {
    CString::new(text.replace('\0', "\\0")).unwrap().into_raw()
}

unsafe fn input<'a>(p: *const c_char) -> Result<&'a str, String> {
    if p.is_null() {
        return Err("null input".into());
    }
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|e| e.to_string())
}

// Null means success. No process-global last-error state, even on model load failure.
fn boundary(f: impl FnOnce() -> Result<(), String>) -> *mut c_char {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => ptr::null_mut(),
        Ok(Err(e)) => owned(e),
        Err(_) => owned("CraftZero worker panicked".into()),
    }
}

unsafe fn optional<'a>(p: *const c_char) -> Result<Option<&'a str>, String> {
    if p.is_null() {
        Ok(None)
    } else {
        unsafe { input(p) }.map(Some)
    }
}

/// # Safety
/// Non-null paths must be valid UTF-8 C strings. out must be a writable handle slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_create(
    model: *const c_char,
    catalog: *const c_char,
    cache_dir: *const c_char,
    threads: u32,
    out: *mut *mut Handle,
) -> *mut c_char {
    boundary(|| {
        let out = unsafe { out.as_mut() }.ok_or("null handle output")?;
        *out = ptr::null_mut();
        let options = CreateOptions {
            catalog: unsafe { optional(catalog)? }.map(str::to_owned),
            cache_dir: unsafe { optional(cache_dir)? }.map(str::to_owned),
            threads,
            ..CreateOptions::new(unsafe { input(model)? }.to_owned())
        };
        *out = Box::into_raw(Box::new(Handle::create(&options)?));
        Ok(())
    })
}

/// # Safety
/// options must be a UTF-8 JSON C string. out must be a writable handle slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_create_json(
    options: *const c_char,
    out: *mut *mut Handle,
) -> *mut c_char {
    boundary(|| {
        let out = unsafe { out.as_mut() }.ok_or("null handle output")?;
        *out = ptr::null_mut();
        let options: CreateOptions =
            serde_json::from_str(unsafe { input(options)? }).map_err(|e| e.to_string())?;
        *out = Box::into_raw(Box::new(Handle::create(&options)?));
        Ok(())
    })
}

/// # Safety
/// handle must be live for the call. out must be a writable pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_info_json(handle: *const Handle, out: *mut *mut c_char) -> *mut c_char {
    boundary(|| {
        let out = unsafe { out.as_mut() }.ok_or("null JSON output")?;
        *out = ptr::null_mut();
        let h = unsafe { handle.as_ref() }.ok_or("null handle")?;
        let mut info = h.info.clone();
        info["status"] = json!(if h.engine.is_poisoned() {
            "recovering"
        } else {
            "ok"
        });
        *out = owned(info.to_string());
        Ok(())
    })
}

impl Handle {
    fn reset(&self) {
        let mut engine = self.engine.lock().unwrap_or_else(|err| {
            self.engine.clear_poison();
            err.into_inner()
        });
        engine.reset();
    }

    fn create(options: &CreateOptions) -> Result<Self, String> {
        let tuning = options.tuning()?;
        let table_free = options.table_free.unwrap_or(tuning.table_free);
        #[cfg(not(feature = "catalog"))]
        if options.catalog.is_some() {
            return Err("library built without catalog support".into());
        }
        #[cfg(feature = "catalog")]
        let catalog = options
            .catalog
            .as_deref()
            .map(|p| craftzero_data::RaphaelCatalog::load_from_path(Path::new(p)))
            .transpose()?;
        let backend: Arc<dyn NeuralBackend> =
            Arc::new(SafetensorsMlp::load(&options.model).map_err(|e| format!("{e:#}"))?);
        // Table-free mode builds no Raphael DP tables, so it has nothing to cache.
        let cache = options
            .cache_dir
            .as_deref()
            .filter(|_| !table_free)
            .map(|dir| {
                Arc::new(
                    SolverDiskCache::new(Path::new(dir).to_owned(), options.cache_max_mb)
                        .with_async_write(true),
                )
            });
        let info = json!({
            "abi_version": ABI_VERSION,
            "rules_version": RULES_VERSION,
            "max_steps": SERVE_MAX_STEPS,
            "model": backend.model_info(),
            "options": {
                "sims": options.sims,
                "threads": options.threads,
                "table_free": table_free,
                "table_free_nodes": options.table_free_nodes,
                "cache_dir": cache.as_ref().map(|c| c.dir.to_string_lossy().into_owned()),
                "catalog": options.catalog,
                "tuning": tuning,
            },
        });
        // Paths are machine-specific and a replay adds its own model path back. Unset options
        // and the disk cache size, which only applies with a cache folder, keep their defaults.
        let mut portable = serde_json::to_value(options).map_err(|e| e.to_string())?;
        if let Some(map) = portable.as_object_mut() {
            map.retain(|k, v| {
                !v.is_null()
                    && !["model", "catalog", "cache_dir", "cache_max_mb"].contains(&k.as_str())
            });
        }
        let trace_engine = json!({
            "model": Path::new(&options.model).file_name().map(|n| n.to_string_lossy()),
            "sha256": backend.model_info().sha256,
            "abi": ABI_VERSION,
            "options": portable,
        });
        let engine = InferenceEngine::new_with_cache(
            backend.clone(),
            options.sims,
            options.threads as usize,
            cache,
        )
        .with_table_free(table_free, options.table_free_nodes)
        .with_search_tuning(tuning);
        Ok(Self {
            engine: Mutex::new(engine),
            backend,
            info,
            trace_engine,
            trace: Mutex::new(None),
            #[cfg(feature = "catalog")]
            catalog,
        })
    }

    fn run(
        &self,
        req: &AdviseRequest,
    ) -> Result<craftzero_engine::protocol::AdviseResponse, String> {
        req.validate()?;
        let recipe = req.recipe.to_input();
        let info = recipe
            .provided_identity()
            .ok_or("recipe.rlvl and recipe.is_cosmic are required")?;
        // Bound native precomputation and arithmetic before entering the host process's solver.
        if req.stats.cp > 2048
            || recipe.durability > 255
            || !(0..=65535).contains(&recipe.quality)
            || recipe.progress > 65535
            || !(0..=65535).contains(&req.stats.craftsmanship)
            || !(0..=65535).contains(&req.stats.control)
            || !(0..=65535).contains(&req.state.progress)
            || !(0..=65535).contains(&req.state.quality)
            || req.state.cp > 2048
            || !(-255..=255).contains(&req.state.durability)
            || req.state.step < 0
            || recipe.job_level == 0
        {
            return Err("unsupported recipe, stats or state range".into());
        }
        let mut ctx = build_resolved_context(
            &info,
            &recipe,
            (&req.stats).into(),
            req.starting_quality,
            req.target_quality,
        );
        ctx.max_steps = craftzero_engine::SERVE_MAX_STEPS;
        let out = advise(&self.engine, &ctx, req)?;
        Ok(response(
            &ctx,
            &info,
            &out,
            self.backend.model_info(),
            req.state.material_miracle_available,
        ))
    }
}

/// # Safety
/// handle must be live for the call. request and out must be distinct, valid ABI v1 buffers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_advise(
    handle: *const Handle,
    request: *const CzRequest,
    out: *mut CzAdvice,
) -> *mut c_char {
    boundary(|| {
        let h = unsafe { handle.as_ref() }.ok_or("null handle")?;
        let req = unsafe { request.as_ref() }.ok_or("null request")?;
        if out.is_null() {
            return Err("null advice output".into());
        }
        let result = CzAdvice::from(h.run(&req.to_request()?)?);
        unsafe {
            out.write(result);
        }
        Ok(())
    })
}

/// # Safety
/// handle must be live for the call. request must be a UTF-8 C string and out a writable pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_advise_json(
    handle: *const Handle,
    request: *const c_char,
    out: *mut *mut c_char,
) -> *mut c_char {
    boundary(|| {
        let out = unsafe { out.as_mut() }.ok_or("null JSON output")?;
        *out = ptr::null_mut();
        let h = unsafe { handle.as_ref() }.ok_or("null handle")?;
        let text = unsafe { input(request)? };
        let advise = || -> Result<String, String> {
            let req = serde_json::from_str(text).map_err(|e| e.to_string())?;
            serde_json::to_string(&h.run(&req)?).map_err(|e| e.to_string())
        };
        let mut tracer = h
            .trace
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let result = match tracer.as_mut() {
            None => advise(),
            Some(t) => {
                let value = serde_json::from_str(text).unwrap_or_else(|_| Value::from(text));
                if t.starts_craft(&value) {
                    h.reset();
                    t.open(&value, &h.trace_engine);
                }
                let result = advise();
                t.record(value, result.as_deref().map_err(String::as_str));
                result
            }
        };
        *out = owned(result?);
        Ok(())
    })
}

/// # Safety
/// handle must be live for the call. dir and client must be null or UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_trace(
    handle: *const Handle,
    dir: *const c_char,
    keep: u32,
    client: *const c_char,
) -> *mut c_char {
    boundary(|| {
        let h = unsafe { handle.as_ref() }.ok_or("null handle")?;
        let dir = unsafe { optional(dir)? };
        let client = unsafe { optional(client)? }.unwrap_or_default().to_owned();
        let mut tracer = h
            .trace
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match (dir, tracer.as_mut()) {
            (None, _) => *tracer = None,
            (Some(dir), current) => {
                let keep = usize::try_from(keep).unwrap_or(trace::MAX_KEEP);
                let next = trace::Tracer::new(dir.into(), keep, client);
                match current {
                    Some(t) => t.update(next),
                    None => *tracer = Some(next),
                }
            }
        }
        Ok(())
    })
}

/// # Safety
/// handle must be live for the call. query must be a UTF-8 C string and out a writable pointer slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_lookup_json(
    handle: *const Handle,
    query: *const c_char,
    out: *mut *mut c_char,
) -> *mut c_char {
    boundary(|| {
        let out = unsafe { out.as_mut() }.ok_or("null JSON output")?;
        *out = ptr::null_mut();
        let h = unsafe { handle.as_ref() }.ok_or("null handle")?;
        let query = unsafe { input(query)? };
        #[cfg(feature = "catalog")]
        {
            let catalog = h.catalog.as_ref().ok_or("no catalog loaded")?;
            let query = serde_json::from_str(query).map_err(|e| e.to_string())?;
            let result = craftzero_data::lookup_recipes(catalog, &query)?;
            *out = owned(serde_json::to_string(&result).map_err(|e| e.to_string())?);
            Ok(())
        }
        #[cfg(not(feature = "catalog"))]
        {
            let _ = (h, query);
            Err("library built without catalog support".into())
        }
    })
}

/// Drop every search tree, prepared scenario and background probe, and reseed the RNG.
/// The handle then answers exactly like a newly created one, without reloading the model.
///
/// # Safety
/// handle must be live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_reset(handle: *const Handle) -> *mut c_char {
    boundary(|| {
        unsafe { handle.as_ref() }.ok_or("null handle")?.reset();
        Ok(())
    })
}

/// # Safety
/// Pass null or a live handle exactly once, after all outstanding calls complete.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_destroy(handle: *mut Handle) {
    if !handle.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(handle) })));
    }
}

/// # Safety
/// Pass null or a string returned by this library exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_string_free(text: *mut c_char) {
    if !text.is_null() {
        drop(unsafe { CString::from_raw(text) });
    }
}
