//! C ABI for trusted in-process callers. See include/craftzero.h for ownership rules.
mod types;

use std::{
    ffi::{CStr, CString, c_char},
    panic::{AssertUnwindSafe, catch_unwind},
    path::Path,
    ptr,
    sync::{Arc, Mutex},
};

use craftzero_core::{SolverDiskCache, build_resolved_context};
use craftzero_engine::{advise, protocol::AdviseRequest, response};
use craftzero_nn::{NeuralBackend, SafetensorsMlp};
use craftzero_search::InferenceEngine;
use types::{CzAdvice, CzRequest};

pub struct Handle {
    engine: Mutex<InferenceEngine>,
    backend: Arc<dyn NeuralBackend>,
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
    1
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
        if threads > 256 {
            return Err("threads must be in 0..=256".into());
        }
        #[cfg(not(feature = "catalog"))]
        if !catalog.is_null() {
            return Err("library built without catalog support".into());
        }
        #[cfg(feature = "catalog")]
        let catalog = if catalog.is_null() {
            None
        } else {
            Some(craftzero_data::RaphaelCatalog::load_from_path(Path::new(
                unsafe { input(catalog)? },
            ))?)
        };
        let backend: Arc<dyn NeuralBackend> =
            Arc::new(SafetensorsMlp::load(unsafe { input(model)? }).map_err(|e| format!("{e:#}"))?);
        let cache = if cache_dir.is_null() {
            None
        } else {
            let dir = Path::new(unsafe { input(cache_dir)? });
            Some(Arc::new(
                SolverDiskCache::new(dir.to_owned(), 2048).with_async_write(true),
            ))
        };
        let engine = InferenceEngine::new_with_cache(backend.clone(), 512, threads as usize, cache);
        *out = Box::into_raw(Box::new(Handle {
            engine: Mutex::new(engine),
            backend,
            #[cfg(feature = "catalog")]
            catalog,
        }));
        Ok(())
    })
}

impl Handle {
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
        let req = serde_json::from_str(unsafe { input(request)? }).map_err(|e| e.to_string())?;
        *out = owned(serde_json::to_string(&h.run(&req)?).map_err(|e| e.to_string())?);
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
