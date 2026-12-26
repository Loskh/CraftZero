use std::path::{Path, PathBuf};

use axum::{
    extract::State,
    http::{StatusCode, Uri, header},
    response::{IntoResponse, Redirect, Response},
};

use crate::server::AppState;
use std::sync::Arc;

const INDEX_HTML: &str = include_str!("../../../../overlay/index.html");
const STYLE_CSS: &str = include_str!("../../../../overlay/style.css");
const ACTIONS_JS: &str = include_str!("../../../../overlay/actions.js");
const BRIDGE_JS: &str = include_str!("../../../../overlay/overlay_bridge.js");
const APP_JS: &str = include_str!("../../../../overlay/app.js");

fn asset_spec(name: &str) -> Option<(&'static str, &'static str)> {
    match name {
        "index.html" => Some(("text/html; charset=utf-8", INDEX_HTML)),
        "style.css" => Some(("text/css; charset=utf-8", STYLE_CSS)),
        "actions.js" => Some(("application/javascript; charset=utf-8", ACTIONS_JS)),
        "overlay_bridge.js" => Some(("application/javascript; charset=utf-8", BRIDGE_JS)),
        "app.js" => Some(("application/javascript; charset=utf-8", APP_JS)),
        _ => None,
    }
}

fn read_disk_override(dir: &Path, name: &str) -> Option<String> {
    if name.contains("..") || name.contains('/') || name.contains('\\') {
        return None;
    }
    let path = dir.join(name);
    if !path.is_file() {
        return None;
    }
    std::fs::read_to_string(path).ok()
}

pub fn resolve_overlay_dir(explicit: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return p.is_dir().then_some(p);
    }
    if let Some(exe_dir) = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(PathBuf::from))
    {
        let adjacent = exe_dir.join("overlay");
        if adjacent.is_dir() {
            return Some(adjacent);
        }
    }
    let cwd_dir = PathBuf::from("overlay");
    cwd_dir.is_dir().then_some(cwd_dir)
}

fn serve_asset(state: &AppState, name: &str) -> Response {
    let Some((content_type, embedded)) = asset_spec(name) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let body = state
        .overlay_dir
        .as_deref()
        .and_then(|dir| read_disk_override(dir, name))
        .unwrap_or_else(|| embedded.to_string());
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, content_type)],
        body,
    )
        .into_response()
}

pub async fn redirect_to_slash(uri: Uri) -> Response {
    let target = match uri.query() {
        Some(q) if !q.is_empty() => format!("/overlay/?{q}"),
        _ => "/overlay/".to_string(),
    };
    Redirect::temporary(&target).into_response()
}

pub async fn index_handler(State(state): State<Arc<AppState>>) -> Response {
    serve_asset(&state, "index.html")
}

pub async fn style_handler(State(state): State<Arc<AppState>>) -> Response {
    serve_asset(&state, "style.css")
}

pub async fn actions_handler(State(state): State<Arc<AppState>>) -> Response {
    serve_asset(&state, "actions.js")
}

pub async fn bridge_handler(State(state): State<Arc<AppState>>) -> Response {
    serve_asset(&state, "overlay_bridge.js")
}

pub async fn app_handler(State(state): State<Arc<AppState>>) -> Response {
    serve_asset(&state, "app.js")
}
