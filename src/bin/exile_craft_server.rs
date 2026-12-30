use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use serde::{Deserialize, Serialize};
use tower_http::cors::{Any, CorsLayer};
use tower_http::services::ServeDir;

use exile_craft_mdp::data::spec::CraftSpec;
use exile_craft_mdp::service::{
    CompileGoalRequest, CraftService, EmulateAutoRunRequest, EmulateInitRequest,
    EmulateStepRequest, InspectClipboardRequest, NextRequest, ProfitScanRequest, SolveRequest,
    SyncPricesRequest, TradeSearchRequest,
};

#[derive(Parser, Debug)]
#[command(
    name = "exile-craft-server",
    about = "Local HTTP/API + static web server for ExileCraft Studio"
)]
struct Args {
    /// Host address to bind
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Port to listen on
    #[arg(long, default_value_t = 8787)]
    port: u16,

    /// Optional explicit workspace root (containing `data/` and `examples/`)
    #[arg(long)]
    root_dir: Option<PathBuf>,
}

#[derive(Clone)]
struct AppState {
    svc: Arc<CraftService>,
}

#[derive(Serialize)]
struct ApiError {
    error: String,
}

fn err_resp(err: anyhow::Error) -> (StatusCode, Json<ApiError>) {
    (
        StatusCode::BAD_REQUEST,
        Json(ApiError {
            error: format!("{err:#}"),
        }),
    )
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    root_dir: String,
    mode: &'static str,
}

async fn health(State(st): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        root_dir: st.svc.root_dir().display().to_string(),
        mode: "web",
    })
}

#[derive(Deserialize)]
struct WasmBundleQuery {
    repoe_dir: Option<String>,
}

async fn get_wasm_dataset_bundle(
    State(st): State<AppState>,
    Query(q): Query<WasmBundleQuery>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ApiError>)> {
    let svc = Arc::clone(&st.svc);
    let res = tokio::task::spawn_blocking(move || svc.wasm_dataset_bundle(q.repoe_dir.as_deref()))
        .await
        .map_err(|e| err_resp(anyhow::anyhow!(e)))?
        .map_err(err_resp)?;
    Ok(Json(serde_json::to_value(res).unwrap()))
}

async fn get_presets(
    State(st): State<AppState>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ApiError>)> {
    let svc = Arc::clone(&st.svc);
    let res = tokio::task::spawn_blocking(move || svc.list_presets())
        .await
        .map_err(|e| err_resp(anyhow::anyhow!(e)))?
        .map_err(err_resp)?;
    Ok(Json(serde_json::to_value(res).unwrap()))
}

async fn get_bases(
    State(st): State<AppState>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ApiError>)> {
    let svc = Arc::clone(&st.svc);
    let res = tokio::task::spawn_blocking(move || svc.list_bases())
        .await
        .map_err(|e| err_resp(anyhow::anyhow!(e)))?
        .map_err(err_resp)?;
    Ok(Json(serde_json::to_value(res).unwrap()))
}

#[derive(Deserialize)]
struct BaseModsReq {
    base_item: String,
    ilvl: u32,
    repoe_dir: Option<String>,
}

async fn post_base_mods(
    State(st): State<AppState>,
    Json(req): Json<BaseModsReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ApiError>)> {
    let svc = Arc::clone(&st.svc);
    let res = tokio::task::spawn_blocking(move || {
        svc.inspect_base_mods(&req.base_item, req.ilvl, req.repoe_dir.as_deref())
    })
    .await
    .map_err(|e| err_resp(anyhow::anyhow!(e)))?
    .map_err(err_resp)?;
    Ok(Json(serde_json::to_value(res).unwrap()))
}

async fn get_prices(State(st): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::to_value(st.svc.get_prices()).unwrap())
}

#[derive(Deserialize)]
struct UpdatePriceReq {
    key: String,
    value: f64,
}

async fn post_update_price(
    State(st): State<AppState>,
    Json(req): Json<UpdatePriceReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ApiError>)> {
    let res = st.svc.update_price(&req.key, req.value).map_err(err_resp)?;
    Ok(Json(serde_json::to_value(res).unwrap()))
}

async fn post_sync_prices(
    State(st): State<AppState>,
    Json(req): Json<SyncPricesRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ApiError>)> {
    let svc = Arc::clone(&st.svc);
    let res = tokio::task::spawn_blocking(move || svc.sync_live_prices(&req))
        .await
        .map_err(|e| err_resp(anyhow::anyhow!(e)))?
        .map_err(err_resp)?;
    Ok(Json(serde_json::to_value(res).unwrap()))
}

struct DropCancel(Arc<AtomicBool>);

impl Drop for DropCancel {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

async fn post_solve(
    State(st): State<AppState>,
    Json(req): Json<SolveRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ApiError>)> {
    let svc = Arc::clone(&st.svc);
    let cancel = Arc::new(AtomicBool::new(false));
    let _drop_cancel = DropCancel(Arc::clone(&cancel));
    let res = tokio::task::spawn_blocking(move || {
        let _guard = exile_craft_mdp::solver::cancel::CancelGuard::enter(Some(cancel));
        svc.solve(&req)
    })
    .await
    .map_err(|e| err_resp(anyhow::anyhow!(e)))?
    .map_err(err_resp)?;
    Ok(Json(serde_json::to_value(res).unwrap()))
}

async fn post_inspect_clipboard(
    State(st): State<AppState>,
    Json(req): Json<InspectClipboardRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ApiError>)> {
    let svc = Arc::clone(&st.svc);
    let res = tokio::task::spawn_blocking(move || svc.inspect_clipboard_item(&req.item_text))
        .await
        .map_err(|e| err_resp(anyhow::anyhow!(e)))?
        .map_err(err_resp)?;
    Ok(Json(serde_json::to_value(res).unwrap()))
}

async fn post_next(
    State(st): State<AppState>,
    Json(req): Json<NextRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ApiError>)> {
    let svc = Arc::clone(&st.svc);
    let res = tokio::task::spawn_blocking(move || svc.advise_next(&req))
        .await
        .map_err(|e| err_resp(anyhow::anyhow!(e)))?
        .map_err(err_resp)?;
    Ok(Json(serde_json::to_value(res).unwrap()))
}

async fn post_emulate_init(
    State(st): State<AppState>,
    Json(req): Json<EmulateInitRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ApiError>)> {
    let svc = Arc::clone(&st.svc);
    let res = tokio::task::spawn_blocking(move || svc.emulate_init(&req))
        .await
        .map_err(|e| err_resp(anyhow::anyhow!(e)))?
        .map_err(err_resp)?;
    Ok(Json(serde_json::to_value(res).unwrap()))
}

async fn post_emulate_step(
    State(st): State<AppState>,
    Json(req): Json<EmulateStepRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ApiError>)> {
    let svc = Arc::clone(&st.svc);
    let res = tokio::task::spawn_blocking(move || svc.emulate_step(&req))
        .await
        .map_err(|e| err_resp(anyhow::anyhow!(e)))?
        .map_err(err_resp)?;
    Ok(Json(serde_json::to_value(res).unwrap()))
}

async fn post_emulate_auto_run(
    State(st): State<AppState>,
    Json(req): Json<EmulateAutoRunRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ApiError>)> {
    let svc = Arc::clone(&st.svc);
    let res = tokio::task::spawn_blocking(move || svc.emulate_auto_run(&req))
        .await
        .map_err(|e| err_resp(anyhow::anyhow!(e)))?
        .map_err(err_resp)?;
    Ok(Json(serde_json::to_value(res).unwrap()))
}

async fn post_compile_goal(
    State(st): State<AppState>,
    Json(req): Json<CompileGoalRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ApiError>)> {
    let svc = Arc::clone(&st.svc);
    let res = tokio::task::spawn_blocking(move || svc.compile_natural_goal(&req))
        .await
        .map_err(|e| err_resp(anyhow::anyhow!(e)))?
        .map_err(err_resp)?;
    Ok(Json(serde_json::to_value(res).unwrap()))
}

async fn post_trade_search_link(
    State(st): State<AppState>,
    Json(req): Json<TradeSearchRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ApiError>)> {
    let svc = Arc::clone(&st.svc);
    let res = tokio::task::spawn_blocking(move || svc.create_trade_search_link(&req))
        .await
        .map_err(|e| err_resp(anyhow::anyhow!(e)))?
        .map_err(err_resp)?;
    Ok(Json(serde_json::to_value(res).unwrap()))
}

async fn post_profit_scan(
    State(st): State<AppState>,
    Json(req): Json<ProfitScanRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ApiError>)> {
    let svc = Arc::clone(&st.svc);
    let cancel = Arc::new(AtomicBool::new(false));
    let _drop_cancel = DropCancel(Arc::clone(&cancel));
    let res = tokio::task::spawn_blocking(move || {
        let _guard = exile_craft_mdp::solver::cancel::CancelGuard::enter(Some(cancel));
        svc.profit_scan(&req)
    })
    .await
    .map_err(|e| err_resp(anyhow::anyhow!(e)))?
    .map_err(err_resp)?;
    Ok(Json(serde_json::to_value(res).unwrap()))
}

#[derive(Deserialize)]
struct SpecTomlReq {
    toml: String,
}

#[derive(Serialize)]
struct SpecTomlResp {
    toml: String,
}

async fn post_spec_to_toml(
    State(st): State<AppState>,
    Json(spec): Json<CraftSpec>,
) -> Result<Json<SpecTomlResp>, (StatusCode, Json<ApiError>)> {
    let toml = st.svc.spec_to_toml(&spec).map_err(err_resp)?;
    Ok(Json(SpecTomlResp { toml }))
}

async fn post_spec_from_toml(
    State(st): State<AppState>,
    Json(req): Json<SpecTomlReq>,
) -> Result<Json<CraftSpec>, (StatusCode, Json<ApiError>)> {
    let spec = st.svc.spec_from_toml(&req.toml).map_err(err_resp)?;
    Ok(Json(spec))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let root_dir = args.root_dir.unwrap_or_else(CraftService::discover_root);
    let svc = Arc::new(CraftService::new(root_dir.clone())?);
    let dist_dir = root_dir.join("app/dist");

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let api = Router::new()
        .route("/api/health", get(health))
        .route("/api/wasm/dataset-bundle", get(get_wasm_dataset_bundle))
        .route("/api/presets", get(get_presets))
        .route("/api/bases", get(get_bases))
        .route("/api/base-mods", post(post_base_mods))
        .route("/api/prices", get(get_prices))
        .route("/api/prices/update", post(post_update_price))
        .route("/api/prices/sync", post(post_sync_prices))
        .route("/api/solve", post(post_solve))
        .route("/api/clipboard/inspect", post(post_inspect_clipboard))
        .route("/api/next", post(post_next))
        .route("/api/emulate/init", post(post_emulate_init))
        .route("/api/emulate/step", post(post_emulate_step))
        .route("/api/emulate/auto-run", post(post_emulate_auto_run))
        .route("/api/goal/compile", post(post_compile_goal))
        .route("/api/trade/search-link", post(post_trade_search_link))
        .route("/api/profit-scan", post(post_profit_scan))
        .route("/api/spec/to-toml", post(post_spec_to_toml))
        .route("/api/spec/from-toml", post(post_spec_from_toml))
        .with_state(AppState { svc });

    let app = if dist_dir.is_dir() {
        api.fallback_service(ServeDir::new(&dist_dir).append_index_html_on_directories(true))
            .layer(cors)
    } else {
        api.layer(cors)
    };

    let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    println!("ExileCraft Studio server listening on http://{addr}");
    println!("Workspace root: {}", root_dir.display());
    if dist_dir.is_dir() {
        println!("Serving frontend bundle from {}", dist_dir.display());
    } else {
        println!("Frontend dist not built yet; run Vite dev server in app/ or `npm run build`.");
    }

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
